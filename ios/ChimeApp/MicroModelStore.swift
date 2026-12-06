import Combine
import Compression
import CryptoKit
import Foundation

/// Remote manifest metadata for the optional iOS ANE micro-SNLM pack (`Chime-iOS-4L-Q4`, `DES-370 §1.3`).
public struct ChimeMicroModelManifest: Decodable, Equatable, Sendable {
    public let version: String
    public let microModelVersion: String?
    public let microPackURL: String?
    public let microPackSHA256: String?
    public let microPackBytes: Int64?

    enum CodingKeys: String, CodingKey {
        case version
        case microModelVersion = "micro_model_version"
        case microPackURL = "micro_pack_url"
        case microPackSHA256 = "micro_pack_sha256"
        case microPackBytes = "micro_pack_bytes"
    }
}

/// Manages optional on-demand downloading, streaming SHA-256 verification, atomic pure-Swift ZIP
/// extraction into `group.app.tyrchen.chime/models/micro_snlm/`, disk size reporting (`~9 MB`),
/// and 1-click deletion of `Chime-iOS-4L-Q4` (`DES-370 §1.3`).
///
/// Posts Darwin notification `group.app.tyrchen.chime.microModelChanged` whenever the model is
/// installed or deleted so `ChimeKeyboard.appex` reloads or unloads cleanly without restarting.
@MainActor
public final class MicroModelStore: NSObject, ObservableObject {
    public nonisolated static let manifestURL = URL(string: "https://tyrchen.github.io/chime/releases-manifest.json")!
    public nonisolated static let modelChangedNotificationName = "group.app.tyrchen.chime.microModelChanged"
    public nonisolated static let compiledModelFilename = "ChimeIOS4L.mlmodelc"
    public nonisolated static let vocabFilename = "vocab.json"
    public nonisolated static let defaultEstimatedPackBytes: Int64 = 6_200_000
    private nonisolated static let optOutDefaultsKey = "chime.ios.microModelUserOptedOut.v1"

    public enum State: Equatable, Sendable {
        case notInstalled
        case checkingManifest
        case downloading(progress: Double, downloadedBytes: Int64, totalBytes: Int64)
        case verifyingSHA256
        case extracting
        case installed(version: String, diskBytes: Int64)
        case failed(String)
    }

    @Published public private(set) var state: State = .notInstalled
    @Published public private(set) var manifest: ChimeMicroModelManifest?
    @Published public private(set) var installedDiskBytes: Int64 = 0
    @Published public private(set) var verifiedSHA256: String = ""

    private var downloadSession: URLSession?
    private var downloadTask: URLSessionDownloadTask?
    private var expectedSHA256: String = ""
    private var expectedVersion: String = ""
    private var lastAutoCheckAt: Date?

    /// Remember when the user explicitly tapped "移除超轻神经模型" so launch-time auto-download
    /// respects their choice until they manually re-enable it.
    public var userOptedOut: Bool {
        get { ChimeAppGroup.sharedDefaults.bool(forKey: Self.optOutDefaultsKey) }
        set {
            let defaults = ChimeAppGroup.sharedDefaults
            defaults.set(newValue, forKey: Self.optOutDefaultsKey)
            defaults.synchronize()
        }
    }

    public override init() {
        super.init()
        refreshInstalledState()
    }

    /// CoreML `MLState` stateful KV cache requires iOS 18.0+.
    public var isSupportedOnCurrentOS: Bool {
        if #available(iOS 18.0, *) {
            return true
        }
        return false
    }

    public var isModelInstalled: Bool {
        if case .installed = state { return true }
        return false
    }

    /// Expected download size in bytes from manifest (defaults to `~9.5 MB`).
    public var expectedDownloadBytes: Int64 {
        if let bytes = manifest?.microPackBytes, bytes > 0 {
            return bytes
        }
        return Self.defaultEstimatedPackBytes
    }

    /// Human-readable disk usage string (`0 字节` when uninstalled, e.g. `9.1 MB` when installed).
    public var formattedDiskUsage: String {
        guard installedDiskBytes > 0 else { return "0 字节" }
        return ByteCountFormatter.string(fromByteCount: installedDiskBytes, countStyle: .file)
    }

    /// Shared parent directory `group.app.tyrchen.chime/models/`.
    public nonisolated static func modelsRootDirectory() -> URL? {
        guard let root = ChimeAppGroup.containerURL else { return nil }
        let dir = root.appendingPathComponent("models", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    /// Target extraction directory `group.app.tyrchen.chime/models/micro_snlm/`.
    public nonisolated static func microModelDirectory() -> URL? {
        modelsRootDirectory()?.appendingPathComponent("micro_snlm", isDirectory: true)
    }

    public func refreshInstalledState() {
        guard let targetDir = Self.microModelDirectory() else {
            installedDiskBytes = 0
            state = .notInstalled
            return
        }
        let diskBytes = Self.directoryDiskUsage(at: targetDir)
        installedDiskBytes = diskBytes

        if Self.isPackComplete(at: targetDir) {
            let version = Self.readInstalledVersion(at: targetDir)
                ?? (manifest?.microModelVersion ?? manifest?.version ?? "0.28.0")
            state = .installed(version: version, diskBytes: diskBytes)
        } else {
            state = .notInstalled
        }
    }

    public func fetchManifest() async {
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
            let decoded = try JSONDecoder().decode(ChimeMicroModelManifest.self, from: data)
            manifest = decoded
            refreshInstalledState()
        } catch {
            if case .installed = previousState {
                state = previousState
            } else {
                state = .failed("无法获取端侧重排模型清单：\(error.localizedDescription)")
            }
        }
    }

    /// Automatically checks `releases-manifest.json` on app launch / foreground and downloads
    /// (or silently upgrades) the lightweight `~6 MB` ANE micro-SNLM pack unless the user
    /// explicitly removed it.
    public func autoCheckAndInstallIfNeeded(force: Bool = false) async {
        guard isSupportedOnCurrentOS else { return }
        guard !userOptedOut else { return }
        switch state {
        case .checkingManifest, .downloading, .verifyingSHA256, .extracting:
            return
        default:
            break
        }
        if !force,
           let lastCheck = lastAutoCheckAt,
           Date().timeIntervalSince(lastCheck) < 1800,
           isModelInstalled
        {
            return
        }

        await fetchManifest()
        guard let manifest,
              let urlStr = manifest.microPackURL,
              let url = URL(string: urlStr),
              let sha = manifest.microPackSHA256,
              !sha.isEmpty
        else {
            return
        }
        lastAutoCheckAt = Date()

        let remoteVersion = manifest.microModelVersion ?? manifest.version
        let needsInstallOrUpdate: Bool
        switch state {
        case .installed(let installedVersion, _):
            needsInstallOrUpdate = installedVersion != remoteVersion
        case .notInstalled, .failed:
            needsInstallOrUpdate = true
        default:
            needsInstallOrUpdate = false
        }

        guard needsInstallOrUpdate else { return }
        startDownload(
            from: url,
            expectedSHA256: sha,
            version: remoteVersion,
            expectedBytes: manifest.microPackBytes ?? Self.defaultEstimatedPackBytes
        )
    }

    public func startDownload() async {
        guard isSupportedOnCurrentOS else {
            state = .failed("端侧 CoreML ANE 重排需要 iOS 18 或更高版本。")
            return
        }
        userOptedOut = false
        if manifest == nil {
            await fetchManifest()
        }
        guard let manifest,
              let urlStr = manifest.microPackURL,
              let url = URL(string: urlStr),
              let sha = manifest.microPackSHA256,
              !sha.isEmpty
        else {
            state = .failed("模型清单缺少微重排模型下载地址或 SHA-256 校验值。")
            return
        }

        startDownload(
            from: url,
            expectedSHA256: sha,
            version: manifest.microModelVersion ?? manifest.version,
            expectedBytes: manifest.microPackBytes ?? Self.defaultEstimatedPackBytes
        )
    }

    public func startDownload(
        from url: URL,
        expectedSHA256 sha256: String,
        version: String,
        expectedBytes: Int64 = defaultEstimatedPackBytes
    ) {
        guard isSupportedOnCurrentOS else {
            state = .failed("端侧 CoreML ANE 重排需要 iOS 18 或更高版本。")
            return
        }

        cancelDownload()
        self.expectedSHA256 = sha256.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        self.expectedVersion = version
        self.state = .downloading(progress: 0, downloadedBytes: 0, totalBytes: expectedBytes)

        let config = URLSessionConfiguration.ephemeral
        config.httpCookieAcceptPolicy = .never
        config.httpShouldSetCookies = false
        let session = URLSession(configuration: config, delegate: self, delegateQueue: nil)
        downloadSession = session
        let task = session.downloadTask(with: url)
        downloadTask = task
        task.resume()
    }

    public func cancelDownload() {
        downloadTask?.cancel()
        downloadTask = nil
        downloadSession?.invalidateAndCancel()
        downloadSession = nil
        if case .downloading = state {
            refreshInstalledState()
        }
    }

    /// 1-click deletion: removes `group.app.tyrchen.chime/models/micro_snlm/` completely (`0 bytes`)
    /// and notifies `ChimeKeyboard.appex` via Darwin notification to release resident references.
    /// Marks `userOptedOut = true` so launch-time auto-download does not re-download behind the user's back.
    public func deleteInstalledModel() {
        userOptedOut = true
        cancelDownload()
        let fm = FileManager.default
        if let targetDir = Self.microModelDirectory() {
            try? fm.removeItem(at: targetDir)
        }
        if let rootDir = Self.modelsRootDirectory(),
           let items = try? fm.contentsOfDirectory(at: rootDir, includingPropertiesForKeys: nil)
        {
            for item in items where item.lastPathComponent.hasPrefix(".micro-extract-")
                || item.lastPathComponent == "micro-snlm-download.zip"
            {
                try? fm.removeItem(at: item)
            }
        }
        verifiedSHA256 = ""
        installedDiskBytes = 0
        state = .notInstalled
        ChimeDarwinNotifier.post(Self.modelChangedNotificationName)
    }

    private func handleDownloadedArchive(tempLocation: URL) {
        guard let modelsRoot = Self.modelsRootDirectory() else {
            try? FileManager.default.removeItem(at: tempLocation)
            state = .failed("无法访问 App Group 共享目录。")
            return
        }
        let stagedZip = modelsRoot.appendingPathComponent("micro-snlm-download.zip")
        do {
            try? FileManager.default.removeItem(at: stagedZip)
            try FileManager.default.moveItem(at: tempLocation, to: stagedZip)
        } catch {
            try? FileManager.default.removeItem(at: tempLocation)
            state = .failed("暂存模型包失败：\(error.localizedDescription)")
            return
        }

        let targetSHA = expectedSHA256
        let targetVersion = expectedVersion
        state = .verifyingSHA256

        Task.detached(priority: .userInitiated) { [weak self] in
            let fm = FileManager.default
            var stageExtract: URL?
            do {
                let actualSHA = try Self.streamingSHA256(fileURL: stagedZip)
                guard actualSHA == targetSHA else {
                    try? fm.removeItem(at: stagedZip)
                    await MainActor.run {
                        self?.state = .failed("SHA-256 校验失败，已自动清除损坏文件。")
                    }
                    return
                }
                await MainActor.run {
                    self?.verifiedSHA256 = actualSHA
                    self?.state = .extracting
                }

                let extractDir = modelsRoot.appendingPathComponent(
                    ".micro-extract-\(UUID().uuidString)",
                    isDirectory: true
                )
                stageExtract = extractDir
                try fm.createDirectory(at: extractDir, withIntermediateDirectories: true)
                try MicroZipExtractor.extract(zipURL: stagedZip, to: extractDir)
                try? fm.removeItem(at: stagedZip)

                guard let finalDir = Self.microModelDirectory() else {
                    try? fm.removeItem(at: extractDir)
                    await MainActor.run {
                        self?.state = .failed("无法定位目标微模型目录。")
                    }
                    return
                }

                guard let extractedRoot = Self.locateExtractedPackRoot(in: extractDir) else {
                    try? fm.removeItem(at: extractDir)
                    await MainActor.run {
                        self?.state = .failed("模型包缺少 ChimeIOS4L.mlmodelc 或 vocab.json。")
                    }
                    return
                }

                let marker = extractedRoot.appendingPathComponent(".installed_version")
                try Data(targetVersion.utf8).write(to: marker, options: .atomic)

                // Atomic swap into `group.app.tyrchen.chime/models/micro_snlm/`
                if fm.fileExists(atPath: finalDir.path) {
                    let backupDir = modelsRoot.appendingPathComponent(
                        ".micro-old-\(UUID().uuidString)",
                        isDirectory: true
                    )
                    try fm.moveItem(at: finalDir, to: backupDir)
                    do {
                        try fm.moveItem(at: extractedRoot, to: finalDir)
                        try? fm.removeItem(at: backupDir)
                    } catch {
                        // Roll back previous installation if move fails.
                        try? fm.moveItem(at: backupDir, to: finalDir)
                        throw error
                    }
                } else {
                    try fm.moveItem(at: extractedRoot, to: finalDir)
                }

                if extractedRoot != extractDir {
                    try? fm.removeItem(at: extractDir)
                }

                ChimeDarwinNotifier.post(Self.modelChangedNotificationName)
                await MainActor.run {
                    self?.refreshInstalledState()
                }
            } catch {
                try? fm.removeItem(at: stagedZip)
                if let stageExtract {
                    try? fm.removeItem(at: stageExtract)
                }
                await MainActor.run {
                    self?.state = .failed("校验或解压模型包失败：\(error.localizedDescription)")
                }
            }
        }
    }

    // MARK: - File & Integrity Helpers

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
        var isCompiledDir: ObjCBool = false
        let modelPath = dir.appendingPathComponent(compiledModelFilename).path
        let vocabPath = dir.appendingPathComponent(vocabFilename).path
        guard fm.fileExists(atPath: modelPath, isDirectory: &isCompiledDir),
              isCompiledDir.boolValue,
              fm.fileExists(atPath: vocabPath)
        else {
            return false
        }
        let compiledContents = (try? fm.contentsOfDirectory(atPath: modelPath)) ?? []
        return !compiledContents.isEmpty
    }

    private nonisolated static func readInstalledVersion(at dir: URL) -> String? {
        let marker = dir.appendingPathComponent(".installed_version")
        guard let str = try? String(contentsOf: marker, encoding: .utf8) else { return nil }
        let trimmed = str.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    private nonisolated static func directoryDiskUsage(at url: URL) -> Int64 {
        let fm = FileManager.default
        guard fm.fileExists(atPath: url.path),
              let enumerator = fm.enumerator(
                  at: url,
                  includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey]
              )
        else {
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

// MARK: - URLSessionDownloadDelegate

extension MicroModelStore: URLSessionDownloadDelegate {
    public nonisolated func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didWriteData bytesWritten: Int64,
        totalBytesWritten: Int64,
        totalBytesExpectedToWrite: Int64
    ) {
        let expected = totalBytesExpectedToWrite > 0
            ? totalBytesExpectedToWrite
            : Self.defaultEstimatedPackBytes
        let progress = min(1.0, max(0.0, Double(totalBytesWritten) / Double(expected)))
        Task { @MainActor [weak self] in
            self?.state = .downloading(
                progress: progress,
                downloadedBytes: totalBytesWritten,
                totalBytes: expected
            )
        }
    }

    public nonisolated func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didFinishDownloadingTo location: URL
    ) {
        let tempCopy = FileManager.default.temporaryDirectory
            .appendingPathComponent("chime-micro-\(UUID().uuidString).zip")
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

    public nonisolated func urlSession(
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

// MARK: - Pure-Swift Streaming ZIP Extractor

/// Zero-dependency streaming ZIP extractor using Apple's `Compression` framework
/// (STORED + DEFLATE entries, preserves nested `.mlmodelc/` bundle directories, rejects traversal).
private enum MicroZipExtractor {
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
            let entryName = String(data: cdData[nameStart..<(nameStart + nameLen)], encoding: .utf8) ?? ""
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
                if comp == "." { continue }
                safeComponents.append(comp)
            }
            if safeComponents.isEmpty { continue }

            let isDirectoryEntry = entryName.hasSuffix("/")
            var outURL = resolvedDest
            for (idx, comp) in safeComponents.enumerated() {
                let isDir = isDirectoryEntry || (idx < safeComponents.count - 1)
                outURL.appendPathComponent(String(comp), isDirectory: isDir)
            }
            guard outURL.path.hasPrefix(basePath) else {
                throw ZipError.pathTraversal(entryName)
            }

            if isDirectoryEntry {
                try fm.createDirectory(at: outURL, withIntermediateDirectories: true)
                continue
            }

            try fm.createDirectory(at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            try handle.seek(toOffset: localHeaderOffset)
            let lfh = try handle.read(upToCount: 30) ?? Data()
            guard lfh.count == 30, readU32(lfh, at: 0) == 0x0403_4b50 else {
                throw ZipError.invalidArchive("本地文件头损坏")
            }
            let lfhNameLen = UInt64(readU16(lfh, at: 26))
            let lfhExtraLen = UInt64(readU16(lfh, at: 28))
            try handle.seek(toOffset: localHeaderOffset + 30 + lfhNameLen + lfhExtraLen)

            fm.createFile(atPath: outURL.path, contents: nil)
            let outHandle = try FileHandle(forWritingTo: outURL)
            defer { try? outHandle.close() }

            let writtenBytes: UInt64
            switch method {
            case 0:
                writtenBytes = try copyExact(from: handle, to: outHandle, byteCount: compSize)
            case 8:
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
            if done { break }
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
