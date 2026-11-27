import SwiftUI

@main
struct RefYOLOCameraApp: App {
    var body: some Scene {
        WindowGroup { CameraView() }
    }
}

private struct CameraView: View {
    @Environment(\.scenePhase) private var scenePhase
    @StateObject private var camera = CameraCapture()

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("Ref YOLO Camera")
                .font(.title.bold())
            Text("固定目标：白色杯子（\(RefDetector.prompt)）")
            preview
            if let frame = camera.frame {
                HStack {
                    if let fps = frame.fps {
                        Text("\(fps, specifier: "%.1f") FPS")
                    } else {
                        Text("正在测量帧率…")
                    }
                    Spacer()
                    if let score = frame.detection?.score {
                        Text("置信度 \(score, format: .percent.precision(.fractionLength(0)))")
                    } else {
                        Text("未找到匹配物体")
                    }
                }
                .monospacedDigit()
            } else {
                Text(camera.status)
            }
            Text("本机推理 · 不保存或上传画面")
                .font(.footnote)
                .foregroundStyle(.secondary)
            Spacer(minLength: 0)
        }
        .padding()
        .onAppear { camera.start() }
        .onDisappear { camera.stop() }
        .onChange(of: scenePhase) { _, phase in
            if phase == .background { camera.stop() }
            if phase == .active { camera.start() }
        }
    }

    private var preview: some View {
        Color.black
            .aspectRatio(1, contentMode: .fit)
            .overlay {
                if let frame = camera.frame {
                    Image(decorative: frame.image, scale: 1, orientation: .up)
                        .resizable()
                    if let box = frame.detection?.box {
                        GeometryReader { geometry in
                            let size = geometry.size
                            Rectangle()
                                .strokeBorder(.green, lineWidth: 3)
                                .frame(width: box.width * size.width, height: box.height * size.height)
                                .position(x: box.midX * size.width, y: box.midY * size.height)
                        }
                    }
                }
            }
            .clipped()
            .accessibilityLabel("后置相机预览")
    }
}
