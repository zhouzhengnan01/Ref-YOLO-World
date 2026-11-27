import Foundation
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
    @State private var prompt = ""
    @FocusState private var promptFocused: Bool

    private var canSubmit: Bool {
        let text = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        return camera.isReady && !camera.isUpdatingPrompt && !text.isEmpty && text != camera.activePrompt
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                Text("Ref YOLO Camera")
                    .font(.title.bold())
                HStack {
                    TextField("例如：a red mug", text: $prompt)
                        .textFieldStyle(.roundedBorder)
                        .accessibilityLabel("要检测的物体描述")
                        .textInputAutocapitalization(.never)
                        .submitLabel(.search)
                        .focused($promptFocused)
                        .onSubmit(submit)
                    Button("检测", action: submit)
                        .buttonStyle(.borderedProminent)
                        .disabled(!canSubmit)
                }
                Text("建议用英文，例如 a person in a red shirt。")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                preview
                if !camera.isReady {
                    Text(camera.status)
                } else if camera.isUpdatingPrompt {
                    ProgressView("正在编码描述…")
                } else if let error = camera.promptError {
                    Text("无法使用这条描述：\(error)")
                } else if let activePrompt = camera.activePrompt {
                    Text("正在检测：\(activePrompt)")
                        .lineLimit(2)
                    if let frame = camera.currentFrame {
                        HStack {
                            if let fps = frame.fps {
                                Text("\(fps, specifier: "%.1f") FPS")
                            }
                            Spacer()
                            if let score = frame.detection?.score {
                                Text("置信度 \(score, format: .percent.precision(.fractionLength(0)))")
                            } else {
                                Text("未找到匹配物体")
                            }
                        }
                        .monospacedDigit()
                    }
                } else {
                    Text("输入描述后，点「检测」。")
                }
                Text("本机推理 · 不保存或上传画面")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
            .padding()
        }
        .scrollDismissesKeyboard(.interactively)
        .onAppear { camera.start() }
        .onDisappear { camera.stop() }
        .onChange(of: scenePhase) { _, phase in
            if phase == .background { camera.stop() }
            if phase == .active { camera.start() }
        }
    }

    private func submit() {
        guard canSubmit else { return }
        promptFocused = false
        camera.submitPrompt(prompt)
    }

    private var preview: some View {
        Color.black
            .aspectRatio(1, contentMode: .fit)
            .overlay {
                if let frame = camera.frame {
                    Image(decorative: frame.image, scale: 1, orientation: .up)
                        .resizable()
                    if let box = camera.currentFrame?.detection?.box {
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
