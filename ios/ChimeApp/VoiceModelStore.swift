import Compression
import CryptoKit
import Foundation
import Observation

/// Remote manifest metadata fetched from `https://tyrchen.github.io/chime/releases-manifest.json`.
public struct ChimeReleaseManifest: Decodable, Sendable {
    public let version: String
    public let voiceModelVersion: String?
    public let voicePackURL: String?
    public let voicePackSHA256: String?
    public let voicePackBytes: Int64?

    enum CodingKeys: String, CodingKey {
        case version
        case voiceModelVersion = "voice_model_version"
        case voicePackURL = "voice_pack_url"
        case voicePackSHA256 = "voice_pack_sha256"
        case voicePackBytes = "voice_pack_bytes"
    }
}

/// Manages optional on-demand downloading, streaming SHA-256 verification, pure-Swift ZIP
/// extraction, and 1-click 0-byte deletion of `chime-voice-qwen3-asr-0.6b-a4e8d4-g64.zip` inside
/// App Group `voice-models/` (`DES-359 §5`).
@MainActor
@Observable
final class VoiceModelStore: NSObject {
    static let manifestURL = URL(string: "https://tyrchen.github.io/chime/releases-manifest.json")!

    enum State: Equatable {
        case notInstalled
        case checkingManifest
        case downloading(progress: Double, downloadedBytes: Int64, totalBytes: Int64)
        case verifyingSHA256
        case extracting
        case installed(version: String, diskBytes: Int64)
        case failed(String)
    }

    private(set) var state: State = .notInstalled
    private(set) var manifest: ChimeReleaseManifest?
    private(set) var installedDiskBytes: Int64 = 0
    private(set) var verifiedSHA256: String = ""

    private var downloadSession: URLSession?
    private var downloadTask: URLSessionDownloadTask?
    private var expectedSHA256: String = ""
    private var expectedVersion: String = ""

    override init() {
        super.init()
        refreshInstalledState()
    }

    var isModelReady: Bool {
        if case .installed = state { return true }
        return false
    }

    func refreshInstalledState() {
        guard let modelsDir = ChimeAppGroup.voiceModelsDirectory() else {
            installedDiskBytes = 0
            state = .notInstalled
            return
        }
        let diskBytes = Self.directoryDiskUsage(at: modelsDir)
        installedDiskBytes = diskBytes

        if let packDir = ChimeAppGroup.activeVoicePackDirectory(),
           Self.isPackComplete(at: packDir)
        {
            let version = Self.readInstalledVersion(at: packDir) ?? (manifest?.voiceModelVersion ?? "0.28.0")
            state = .installed(version: version, diskBytes: diskBytes)
        } else {
            state = .notInstalled
        }
    }

    func fetchManifest() async {
        if case .downloading = state { return }
        if case .verifyingSHA256 = state { return }
        if case .extracting = state { return }

        let previousState = state
        if case .notInstalled = state {
            state = .checkingManifest
        }
        do {
            var req = URLRequest(url: Self.manifestURL)
            req.cachePolicy = .reloadIgnoringLocalCacheData
            req.httpShouldHandleCookies = false
            let (data, response) = try await URLSession.shared.data(for: req)
            guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
                state = previousState
                return
            }
            let decoded = try JSONDecoder().decode(ChimeReleaseManifest.self, from: data)
            manifest = decoded
            refreshInstalledState()
        } catch {
            if case .installed = previousState {
                state = previousState
            } else {
                state = .failed("无法获取模型清单：\(error.localizedDescription)")
            }
        }
    }

    func startDownload() async {
        if manifest == nil {
            await fetchManifest()
        }
        guard let manifest,
              let urlStr = manifest.voicePackURL,
              let url = URL(string: urlStr),
              let sha = manifest.voicePackSHA256,
              !sha.isEmpty
        else {
            state = .failed("模型清单缺少语音包下载地址或 SHA-256 校验值。")
            return
        }

        expectedSHA256 = sha.lowercased()
        expectedVersion = manifest.voiceModelVersion ?? manifest.version
        let expectedBytes = manifest.voicePackBytes ?? 0
        state = .downloading(progress: 0, downloadedBytes: 0, totalBytes: expectedBytes)

        let config = URLSessionConfiguration.ephemeral
        config.httpCookieAcceptPolicy = .never
        config.httpShouldSetCookies = false
        let session = URLSession(configuration: config, delegate: self, delegateQueue: nil)
        downloadSession = session
        let task = session.downloadTask(with: url)
        downloadTask = task
        task.resume()
    }

    func cancelDownload() {
        downloadTask?.cancel()
        downloadTask = nil
        downloadSession?.invalidateAndCancel()
        downloadSession = nil
        refreshInstalledState()
    }

    /// 1-click purge: deletes 100% of downloaded voice weights & temp archives (`0 bytes`).
    func deleteAllVoiceWeights() {
        cancelDownload()
        if let modelsDir = ChimeAppGroup.voiceModelsDirectory() {
            let fm = FileManager.default
            if let items = try? fm.contentsOfDirectory(at: modelsDir, includingPropertiesForKeys: nil) {
                for item in items {
                    try? fm.removeItem(at: item)
                }
            }
        }
        verifiedSHA256 = ""
        installedDiskBytes = 0
        state = .notInstalled
    }

    private func handleDownloadedArchive(tempLocation: URL) {
        guard let modelsDir = ChimeAppGroup.voiceModelsDirectory() else {
            state = .failed("无法访问 App Group 共享目录。")
            return
        }
        let stagedZip = modelsDir.appendingPathComponent("voice-pack-download.zip")
        do {
            try? FileManager.default.removeItem(at: stagedZip)
            try FileManager.default.moveItem(at: tempLocation, to: stagedZip)
        } catch {
            state = .failed("暂存下载文件失败：\(error.localizedDescription)")
            return
        }

        let targetSHA = expectedSHA256
        let targetVersion = expectedVersion
        state = .verifyingSHA256

        Task.detached(priority: .userInitiated) { [weak self] in
            do {
                let actualSHA = try Self.streamingSHA256(fileURL: stagedZip)
                guard actualSHA == targetSHA else {
                    try? FileManager.default.removeItem(at: stagedZip)
                    await MainActor.run {
                        self?.state = .failed("SHA-256 校验失败，已自动清除损坏文件。")
                    }
                    return
                }
                await MainActor.run {
                    self?.verifiedSHA256 = actualSHA
                    self?.state = .extracting
                }

                let stageExtract = modelsDir.appendingPathComponent(".extract-\(UUID().uuidString)", isDirectory: true)
                try FileManager.default.createDirectory(at: stageExtract, withIntermediateDirectories: true)
                try PureSwiftZipExtractor.extract(zipURL: stagedZip, to: stageExtract)
                try? FileManager.default.removeItem(at: stagedZip)

                guard let finalPackDir = ChimeAppGroup.activeVoicePackDirectory() else {
                    try? FileManager.default.removeItem(at: stageExtract)
                    await MainActor.run {
                        self?.state = .failed("无法定位目标语音模型目录。")
                    }
                    return
                }

                let extractedRoot = Self.locateExtractedPackRoot(in: stageExtract) ?? stageExtract
                try? FileManager.default.removeItem(at: finalPackDir)
                try FileManager.default.moveItem(at: extractedRoot, to: finalPackDir)
                if extractedRoot != stageExtract {
                    try? FileManager.default.removeItem(at: stageExtract)
                }

                let marker = finalPackDir.appendingPathComponent(".installed_version")
                try? Data(targetVersion.utf8).write(to: marker, options: .atomic)

                await MainActor.run {
                    self?.refreshInstalledState()
                }
            } catch {
                try? FileManager.default.removeItem(at: stagedZip)
                await MainActor.run {
                    self?.state = .failed("校验或解压语音包失败：\(error.localizedDescription)")
                }
            }
        }
    }

    private nonisolated static func streamingSHA256(fileURL: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: fileURL)
        defer { try? handle.close() }
        var hasher = SHA256()
        while true {
            let chunk = try handle.read(upToCount: 256 * 1024) ?? Data()
            if chunk.isEmpty { break }
            hasher.update(data: chunk)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private nonisolated static func locateExtractedPackRoot(in root: URL) -> URL? {
        if isPackComplete(at: root) {
            return root
        }
        guard let children = try? FileManager.default.contentsOfDirectory(
            at: root,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) else {
            return nil
        }
        for child in children where isPackComplete(at: child) {
            return child
        }
        return nil
    }

    private nonisolated static func isPackComplete(at dir: URL) -> Bool {
        let fm = FileManager.default
        return ["model.safetensors", "voice_config.json", "vocab.json", "merges.txt"].allSatisfy {
            fm.fileExists(atPath: dir.appendingPathComponent($0).path)
        }
    }

    private nonisolated static func readInstalledVersion(at dir: URL) -> String? {
        let marker = dir.appendingPathComponent(".installed_version")
        guard let str = try? String(contentsOf: marker, encoding: .utf8) else { return nil }
        let trimmed = str.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    private nonisolated static func directoryDiskUsage(at url: URL) -> Int64 {
        let fm = FileManager.default
        guard let enumerator = fm.enumerator(
            at: url,
            includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey]
        ) else {
            return 0
        }
        var total: Int64 = 0
        for case let fileURL as URL in enumerator {
            if let values = try? fileURL.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey]),
               values.isRegularFile == true,
               let size = values.fileSize
            {
                total += Int64(size)
            }
        }
        return total
    }
}

extension VoiceModelStore: URLSessionDownloadDelegate {
    nonisolated func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didWriteData bytesWritten: Int64,
        totalBytesWritten: Int64,
        totalBytesExpectedToWrite: Int64
    ) {
        let expected = totalBytesExpectedToWrite > 0 ? totalBytesExpectedToWrite : 550_000_000
        let progress = min(1.0, max(0.0, Double(totalBytesWritten) / Double(expected)))
        Task { @MainActor [weak self] in
            self?.state = .downloading(
                progress: progress,
                downloadedBytes: totalBytesWritten,
                totalBytes: expected
            )
        }
    }

    nonisolated func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didFinishDownloadingTo location: URL
    ) {
        // Move synchronously before delegate returns (URLSession deletes `location` immediately after).
        let tempCopy = FileManager.default.temporaryDirectory
            .appendingPathComponent("chime-voice-\(UUID().uuidString).zip")
        do {
            try FileManager.default.moveItem(at: location, to: tempCopy)
            Task { @MainActor [weak self] in
                self?.downloadTask = nil
                self?.downloadSession?.finishTasksAndInvalidate()
                self?.downloadSession = nil
                self?.handleDownloadedArchive(tempLocation: tempCopy)
            }
        } catch {
            Task { @MainActor [weak self] in
                self?.state = .failed("移动下载临时文件失败：\(error.localizedDescription)")
            }
        }
    }

    nonisolated func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        didCompleteWithError error: Error?
    ) {
        guard let error else { return }
        let nsErr = error as NSError
        if nsErr.domain == NSURLErrorDomain && nsErr.code == NSURLErrorCancelled {
            return
        }
        Task { @MainActor [weak self] in
            self?.downloadTask = nil
            self?.downloadSession?.invalidateAndCancel()
            self?.downloadSession = nil
            self?.state = .failed("下载失败：\(error.localizedDescription)")
        }
    }
}

/// Zero-dependency pure-Swift streaming ZIP extractor using Apple's `Compression` framework
/// (supports STORED and DEFLATE entries; strictly rejects path traversal).
private enum PureSwiftZipExtractor {
    enum ZipError: LocalizedError {
        case invalidArchive(String)
        case unsupportedCompression(UInt16)
        case pathTraversal(String)
        case decompressionFailed

        var errorDescription: String? {
            switch self {
            case .invalidArchive(let msg): return "无效的 ZIP 归档：\(msg)"
            case .unsupportedCompression(let m): return "不支持的压缩方式：\(m)"
            case .pathTraversal(let p): return "拒绝非法路径：\(p)"
            case .decompressionFailed: return "DEFLATE 解压失败"
            }
        }
    }

    static func extract(zipURL: URL, to destDir: URL) throws {
        let handle = try FileHandle(forReadingFrom: zipURL)
        defer { try? handle.close() }

        let fileSize = try handle.seekToEnd()
        guard fileSize >= 22 else { throw ZipError.invalidArchive("文件过小") }

        // Locate End of Central Directory record (0x06054b50) in last <= 65 KB.
        let tailLen = min(fileSize, 65_557)
        try handle.seek(toOffset: fileSize - tailLen)
        let tail = try handle.readToEnd() ?? Data()
        guard let eocdOffset = findEOCD(in: tail) else {
            throw ZipError.invalidArchive("未找到 EOCD 记录")
        }

        let cdCount = Int(readU16(tail, at: eocdOffset + 10))
        let cdSize = UInt64(readU32(tail, at: eocdOffset + 12))
        let cdOffset = UInt64(readU32(tail, at: eocdOffset + 16))
        guard cdOffset + cdSize <= fileSize else {
            throw ZipError.invalidArchive("中央目录越界")
        }

        try handle.seek(toOffset: cdOffset)
        let cdData = try handle.read(upToCount: Int(cdSize)) ?? Data()
        let fm = FileManager.default
        // Resolve the existing staging directory once so `/var/...` and `/private/var/...` never
        // diverge between the existing parent directory and not-yet-created child entries on iOS.
        let resolvedDest = destDir.resolvingSymlinksInPath().standardizedFileURL
        let basePath = resolvedDest.path.hasSuffix("/") ? resolvedDest.path : (resolvedDest.path + "/")

        var cursor = 0
        for _ in 0..<cdCount {
            guard cursor + 46 <= cdData.count,
                  readU32(cdData, at: cursor) == 0x0201_4b50
            else {
                throw ZipError.invalidArchive("中央目录项损坏")
            }
            let method = readU16(cdData, at: cursor + 10)
            let compSize = UInt64(readU32(cdData, at: cursor + 20))
            let uncompSize = UInt64(readU32(cdData, at: cursor + 24))
            let nameLen = Int(readU16(cdData, at: cursor + 28))
            let extraLen = Int(readU16(cdData, at: cursor + 30))
            let commentLen = Int(readU16(cdData, at: cursor + 32))
            let localHeaderOffset = UInt64(readU32(cdData, at: cursor + 42))

            let nameStart = cursor + 46
            guard nameStart + nameLen <= cdData.count else {
                throw ZipError.invalidArchive("文件名越界")
            }
            let nameData = cdData[nameStart..<(nameStart + nameLen)]
            let entryName = String(data: nameData, encoding: .utf8) ?? ""
            cursor = nameStart + nameLen + extraLen + commentLen

            if entryName.isEmpty || entryName.hasPrefix("__MACOSX/") {
                continue
            }
            if entryName.hasPrefix("/") || entryName.contains("\\") || entryName.contains("\0") {
                throw ZipError.pathTraversal(entryName)
            }
            let rawComponents = entryName.split(separator: "/", omittingEmptySubsequences: true)
            var safeComponents: [Substring] = []
            safeComponents.reserveCapacity(rawComponents.count)
            for comp in rawComponents {
                if comp == ".." {
                    throw ZipError.pathTraversal(entryName)
                }
                if comp == "." {
                    continue
                }
                safeComponents.append(comp)
            }
            if safeComponents.isEmpty {
                continue
            }

            let isDirectoryEntry = entryName.hasSuffix("/")
            var outURL = resolvedDest
            for (idx, comp) in safeComponents.enumerated() {
                let isDir = isDirectoryEntry || (idx < safeComponents.count - 1)
                outURL.appendPathComponent(String(comp), isDirectory: isDir)
            }
            let outPath = outURL.path
            guard outPath.hasPrefix(basePath) else {
                throw ZipError.pathTraversal(entryName)
            }

            if isDirectoryEntry {
                try fm.createDirectory(at: outURL, withIntermediateDirectories: true)
                continue
            }

            try fm.createDirectory(at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true)

            // Read Local File Header to locate exact compressed payload offset.
            try handle.seek(toOffset: localHeaderOffset)
            let lfh = try handle.read(upToCount: 30) ?? Data()
            guard lfh.count == 30, readU32(lfh, at: 0) == 0x0403_4b50 else {
                throw ZipError.invalidArchive("本地文件头损坏")
            }
            let lfhNameLen = UInt64(readU16(lfh, at: 26))
            let lfhExtraLen = UInt64(readU16(lfh, at: 28))
            let payloadOffset = localHeaderOffset + 30 + lfhNameLen + lfhExtraLen
            try handle.seek(toOffset: payloadOffset)

            fm.createFile(atPath: outURL.path, contents: nil)
            let outHandle = try FileHandle(forWritingTo: outURL)
            defer { try? outHandle.close() }

            let writtenBytes: UInt64
            switch method {
            case 0: // STORED
                writtenBytes = try copyExact(from: handle, to: outHandle, byteCount: compSize)
            case 8: // DEFLATE (raw)
                writtenBytes = try inflateStream(from: handle, to: outHandle, compressedBytes: compSize)
            default:
                throw ZipError.unsupportedCompression(method)
            }
            guard writtenBytes == uncompSize else {
                throw ZipError.invalidArchive("解压长度校验失败（\(entryName)：\(writtenBytes) != \(uncompSize)）")
            }
        }
    }

    private static func copyExact(from src: FileHandle, to dst: FileHandle, byteCount: UInt64) throws -> UInt64 {
        var remaining = byteCount
        var totalWritten: UInt64 = 0
        while remaining > 0 {
            let copied: UInt64 = try autoreleasepool {
                let chunkLen = Int(min(remaining, 256 * 1024))
                let chunk = try src.read(upToCount: chunkLen) ?? Data()
                if chunk.isEmpty { return 0 }
                try dst.write(contentsOf: chunk)
                return UInt64(chunk.count)
            }
            if copied == 0 { break }
            remaining -= copied
            totalWritten += copied
        }
        return totalWritten
    }

    private static func inflateStream(from src: FileHandle, to dst: FileHandle, compressedBytes: UInt64) throws -> UInt64 {
        var stream = compression_stream(
            dst_ptr: UnsafeMutablePointer<UInt8>(bitPattern: 1)!,
            dst_size: 0,
            src_ptr: UnsafePointer<UInt8>(bitPattern: 1)!,
            src_size: 0,
            state: nil
        )
        guard compression_stream_init(&stream, COMPRESSION_STREAM_DECODE, COMPRESSION_ZLIB) == COMPRESSION_STATUS_OK else {
            throw ZipError.decompressionFailed
        }
        defer { compression_stream_destroy(&stream) }

        let dstBufSize = 256 * 1024
        let dstBuf = UnsafeMutablePointer<UInt8>.allocate(capacity: dstBufSize)
        defer { dstBuf.deallocate() }

        var remaining = compressedBytes
        var totalWritten: UInt64 = 0
        while true {
            let done: Bool = try autoreleasepool {
                let inChunk: Data
                if remaining > 0 {
                    let toRead = Int(min(remaining, 128 * 1024))
                    inChunk = try src.read(upToCount: toRead) ?? Data()
                    remaining -= UInt64(inChunk.count)
                } else {
                    inChunk = Data()
                }
                let isFinalizing = (remaining == 0)
                let flags = Int32(isFinalizing ? COMPRESSION_STREAM_FINALIZE.rawValue : 0)

                let status: compression_status = try inChunk.withUnsafeBytes { rawIn in
                    stream.src_ptr = rawIn.bindMemory(to: UInt8.self).baseAddress
                        ?? UnsafePointer<UInt8>(bitPattern: 1)!
                    stream.src_size = rawIn.count

                    while true {
                        stream.dst_ptr = dstBuf
                        stream.dst_size = dstBufSize
                        let st = compression_stream_process(&stream, flags)
                        let produced = dstBufSize - stream.dst_size
                        if produced > 0 {
                            try dst.write(contentsOf: Data(bytesNoCopy: dstBuf, count: produced, deallocator: .none))
                            totalWritten += UInt64(produced)
                        }
                        if st == COMPRESSION_STATUS_END {
                            return st
                        }
                        if st == COMPRESSION_STATUS_ERROR {
                            throw ZipError.decompressionFailed
                        }
                        if isFinalizing {
                            // Keep draining until `COMPRESSION_STATUS_END` (or no further progress).
                            if produced == 0 && stream.src_size == 0 {
                                return st
                            }
                        } else if stream.src_size == 0 && stream.dst_size > 0 {
                            return st
                        }
                    }
                }
                return status == COMPRESSION_STATUS_END || (isFinalizing && inChunk.isEmpty)
            }
            if done {
                break
            }
        }
        return totalWritten
    }

    private static func findEOCD(in data: Data) -> Int? {
        guard data.count >= 22 else { return nil }
        for i in stride(from: data.count - 22, through: 0, by: -1) {
            if readU32(data, at: i) == 0x0605_4b50 {
                return i
            }
        }
        return nil
    }

    private static func readU16(_ data: Data, at offset: Int) -> UInt16 {
        let base = data.startIndex + offset
        return UInt16(data[base]) | (UInt16(data[base + 1]) << 8)
    }

    private static func readU32(_ data: Data, at offset: Int) -> UInt32 {
        let base = data.startIndex + offset
        return UInt32(data[base])
            | (UInt32(data[base + 1]) << 8)
            | (UInt32(data[base + 2]) << 16)
            | (UInt32(data[base + 3]) << 24)
    }
}
