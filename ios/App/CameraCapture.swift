import AVFoundation
import Combine
import CoreGraphics
import CoreMedia
import CoreVideo
import Foundation

final class CameraCapture: NSObject, ObservableObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    struct Frame {
        let image: CGImage
        let detection: Detection?
        let fps: Double?
        let promptRevision: Int
    }

    @Published private(set) var frame: Frame?
    @Published private(set) var status = "正在准备相机…"
    @Published private(set) var isReady = false
    @Published private(set) var isUpdatingPrompt = false
    @Published private(set) var activePrompt: String?
    @Published private(set) var promptError: String?

    private var wantsCamera = false     // Main thread only.
    private var promptRevision = 0     // Main thread only.
    private let queue = DispatchQueue(label: "ref-yolo.camera", qos: .userInitiated,
                                      autoreleaseFrequency: .workItem)
    private let session = AVCaptureSession()
    private var engine: RefDetector?    // Capture queue only from here on.
    private var configured = false
    private var failed = false
    private var appliedPromptRevision = 0
    private var lastFrameTime: TimeInterval?
    private var smoothedFPS: Double?

    func start() {
        guard !wantsCamera else { return }
        wantsCamera = true
        status = "正在准备相机…"
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            startAuthorized()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                DispatchQueue.main.async { [weak self] in
                    guard let self, self.wantsCamera else { return }
                    if granted { self.startAuthorized() } else { self.permissionDenied() }
                }
            }
        default:
            permissionDenied()
        }
    }

    func stop() {
        guard wantsCamera else { return }
        wantsCamera = false
        isReady = false
        frame = nil
        queue.async { [weak self] in
            guard let self, self.session.isRunning else { return }
            self.session.stopRunning()
        }
    }

    func submitPrompt(_ text: String) {
        let prompt = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard isReady, !isUpdatingPrompt, !prompt.isEmpty, prompt != activePrompt else { return }
        promptRevision += 1
        let revision = promptRevision
        isUpdatingPrompt = true
        activePrompt = nil
        promptError = nil
        // Serialize the prompt update with prediction: a frame never uses partial text features.
        queue.async { [weak self] in
            guard let self else { return }
            let errorMessage: String?
            do {
                guard let engine = self.engine else { throw CameraError.setup("检测器尚未就绪。") }
                try engine.setPrompt(prompt)
                errorMessage = nil
            } catch {
                errorMessage = error.localizedDescription
            }
            self.appliedPromptRevision = revision
            self.lastFrameTime = nil
            self.smoothedFPS = nil
            DispatchQueue.main.async { [weak self] in
                guard let self, self.promptRevision == revision else { return }
                self.activePrompt = errorMessage == nil ? prompt : nil
                self.promptError = errorMessage
                self.isUpdatingPrompt = false
            }
        }
    }

    var currentFrame: Frame? {
        guard let frame, frame.promptRevision == promptRevision else { return nil }
        return frame
    }

    private func permissionDenied() {
        wantsCamera = false
        status = "没有相机权限。请到「设置 → 隐私与安全性 → 相机」允许 Ref YOLO Camera。"
    }

    private func startAuthorized() {
        status = "正在加载 Core ML 模型，首次启动可能稍慢…"
        queue.async { [weak self] in
            guard let self else { return }
            do {
                if self.engine == nil { self.engine = try RefDetector() }
                if !self.configured { try self.configureSession() }
                self.failed = false
                self.lastFrameTime = nil
                self.smoothedFPS = nil
                if !self.session.isRunning { self.session.startRunning() }
                guard self.session.isRunning else { throw CameraError.setup("相机启动失败。") }
                DispatchQueue.main.async { [weak self] in
                    guard let self, self.wantsCamera else { return }
                    self.status = "请输入要检测的物体描述。"
                    self.isReady = true
                }
            } catch {
                self.setStatus(error.localizedDescription)
            }
        }
    }

    private func configureSession() throws {
        guard let camera = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) else {
            throw CameraError.setup("未找到后置相机，请在 iPhone 真机上运行。")
        }
        let input = try AVCaptureDeviceInput(device: camera)
        let output = AVCaptureVideoDataOutput()
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: queue)

        session.beginConfiguration()
        defer { session.commitConfiguration() }
        if session.canSetSessionPreset(.hd1280x720) { session.sessionPreset = .hd1280x720 }
        guard session.canAddInput(input) else { throw CameraError.setup("无法连接后置相机。") }
        session.addInput(input)
        guard session.canAddOutput(output) else {
            session.removeInput(input)
            throw CameraError.setup("无法连接相机视频输出。")
        }
        session.addOutput(output)
        if let connection = output.connection(with: .video), connection.isVideoRotationAngleSupported(90) {
            connection.videoRotationAngle = 90
        }
        configured = true
    }

    private func setStatus(_ message: String) {
        DispatchQueue.main.async { [weak self] in
            guard let self, self.wantsCamera else { return }
            self.status = message
        }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        guard !failed, let engine, let buffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        do {
            let (image, detection) = try engine.predict(buffer)
            let now = ProcessInfo.processInfo.systemUptime
            if let previous = lastFrameTime, now > previous {
                let instantFPS = 1 / (now - previous)
                smoothedFPS = (smoothedFPS ?? instantFPS) * 0.8 + instantFPS * 0.2
            }
            lastFrameTime = now
            let next = Frame(image: image, detection: detection, fps: smoothedFPS,
                             promptRevision: appliedPromptRevision)
            DispatchQueue.main.async { [weak self] in
                guard let self, self.wantsCamera, self.promptRevision == next.promptRevision else { return }
                self.frame = next
            }
        } catch {
            failed = true
            setStatus("推理失败：\(error.localizedDescription)")
            DispatchQueue.main.async { [weak self] in
                self?.isReady = false
                self?.frame = nil
            }
            queue.async { [weak self] in self?.session.stopRunning() }
        }
    }
}
