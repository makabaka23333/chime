import Foundation


/// Reusable zero-telemetry downloader backed by `URLSessionDownloadDelegate` that streams live
/// byte-level progress (`0.0...1.0`) and supports immediate Swift `Task` cancellation.
final class ChimeProgressDownloader: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
    private let lock = NSLock()
    private let destinationURL: URL
    private let fallbackTotalBytes: Int64
    private let onProgress: @Sendable (Int64, Int64) -> Void
    private var continuation: CheckedContinuation<URLResponse, Error>?
    private var lastReportTime: CFAbsoluteTime = 0
    private var activeTask: URLSessionDownloadTask?

    private init(
        destinationURL: URL,
        fallbackTotalBytes: Int64,
        onProgress: @escaping @Sendable (Int64, Int64) -> Void
    ) {
        self.destinationURL = destinationURL
        self.fallbackTotalBytes = fallbackTotalBytes
        self.onProgress = onProgress
    }

    static func download(
        from url: URL,
        to destinationURL: URL,
        fallbackTotalBytes: UInt64? = nil,
        timeoutSeconds: TimeInterval = 1800,
        onProgress: @escaping @Sendable (Int64, Int64) -> Void
    ) async throws -> URLResponse {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.httpShouldSetCookies = false
        cfg.httpCookieAcceptPolicy = .never
        cfg.urlCredentialStorage = nil
        cfg.urlCache = nil
        cfg.requestCachePolicy = .reloadIgnoringLocalCacheData
        cfg.timeoutIntervalForRequest = 30
        cfg.timeoutIntervalForResource = timeoutSeconds
        ChimeNetworkProxy.apply(to: cfg)

        let expected = fallbackTotalBytes.map { Int64(min($0, UInt64(Int64.max))) } ?? 0
        let delegate = ChimeProgressDownloader(
            destinationURL: destinationURL,
            fallbackTotalBytes: expected,
            onProgress: onProgress
        )
        let session = URLSession(configuration: cfg, delegate: delegate, delegateQueue: nil)
        defer { session.invalidateAndCancel() }

        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { cont in
                delegate.lock.lock()
                if Task.isCancelled {
                    delegate.lock.unlock()
                    cont.resume(throwing: CancellationError())
                    return
                }
                delegate.continuation = cont
                let task = session.downloadTask(with: url)
                delegate.activeTask = task
                delegate.lock.unlock()
                task.resume()
            }
        } onCancel: {
            delegate.lock.lock()
            let task = delegate.activeTask
            delegate.lock.unlock()
            task?.cancel()
        }
    }

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didWriteData bytesWritten: Int64,
        totalBytesWritten: Int64,
        totalBytesExpectedToWrite: Int64
    ) {
        let now = CFAbsoluteTimeGetCurrent()
        lock.lock()
        let shouldReport = (now - lastReportTime) >= 0.08
            || (totalBytesExpectedToWrite > 0 && totalBytesWritten >= totalBytesExpectedToWrite)
        if shouldReport {
            lastReportTime = now
        }
        lock.unlock()
        guard shouldReport else { return }
        let total = totalBytesExpectedToWrite > 0 ? totalBytesExpectedToWrite : fallbackTotalBytes
        onProgress(totalBytesWritten, total)
    }

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didFinishDownloadingTo location: URL
    ) {
        let fm = FileManager.default
        do {
            try? fm.removeItem(at: destinationURL)
            try fm.moveItem(at: location, to: destinationURL)
            let response = downloadTask.response ?? URLResponse(
                url: downloadTask.originalRequest?.url ?? destinationURL,
                mimeType: nil,
                expectedContentLength: -1,
                textEncodingName: nil
            )
            resumeOnce(.success(response))
        } catch {
            resumeOnce(.failure(error))
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        if let error {
            resumeOnce(.failure(error))
        } else {
            resumeOnce(.failure(URLError(.unknown)))
        }
    }

    private func resumeOnce(_ result: Result<URLResponse, Error>) {
        lock.lock()
        let cont = continuation
        continuation = nil
        activeTask = nil
        lock.unlock()
        cont?.resume(with: result)
    }
}
