import CoreGraphics
import CoreImage
import CoreML
import CoreVideo
import Foundation

enum CameraError: LocalizedError {
    case setup(String)

    var errorDescription: String? {
        switch self {
        case .setup(let message): return message
        }
    }
}

struct Detection {
    let box: CGRect   // Normalized top-left coordinates in the square preview.
    let score: Double
}

final class RefDetector {
    static let prompt = "the white cup"
    private static let size = 640
    private static let tokenCount = 77
    // Verified against openai/clip-vit-base-patch32; includes BOS and EOS.
    private static let promptIDs: [Int32] = [49406, 518, 1579, 1937, 49407]

    private let model: MLModel
    private let imageTensor: MLMultiArray
    private let modelInput: MLDictionaryFeatureProvider
    private let context = CIContext(options: [.cacheIntermediates: false])
    private let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
    private let paddedBuffer: CVPixelBuffer

    init() throws {
        let config = MLModelConfiguration()
        config.computeUnits = .all
        let text = try Self.encodePrompt(config: config)
        let model = try Self.loadModel("ref_yolo_world_x_multidataset_fp16", config: config)
        let imageTensor = try MLMultiArray(shape: [1, 3, 640, 640], dataType: .float32)
        var features = text
        features["images"] = MLFeatureValue(multiArray: imageTensor)

        var buffer: CVPixelBuffer?
        let attributes = [kCVPixelBufferIOSurfacePropertiesKey as String: [:] as [String: Any]] as CFDictionary
        let status = CVPixelBufferCreate(kCFAllocatorDefault, Self.size, Self.size,
                                         kCVPixelFormatType_32BGRA, attributes, &buffer)
        guard let buffer, status == kCVReturnSuccess else {
            throw CameraError.setup("无法创建图像缓冲区（\(status)）。")
        }

        self.model = model
        self.imageTensor = imageTensor
        self.modelInput = try MLDictionaryFeatureProvider(dictionary: features)
        self.paddedBuffer = buffer
    }

    /// Called only on the serial capture queue, so all buffers can be reused.
    func predict(_ buffer: CVPixelBuffer) throws -> (CGImage, Detection?) {
        let size = CGFloat(Self.size)
        let bounds = CGRect(x: 0, y: 0, width: size, height: size)
        let image = CIImage(cvPixelBuffer: buffer)
        let inputWidth = image.extent.width
        let inputHeight = image.extent.height
        let scale = min(size / inputWidth, size / inputHeight)
        let width = (inputWidth * scale).rounded()
        let height = (inputHeight * scale).rounded()
        let left = floor((size - width) / 2)
        let top = floor((size - height) / 2)
        let bottom = size - height - top // Core Image has a bottom-left origin.
        let imageRect = CGRect(x: left, y: top, width: width, height: height)
        let resized = image.transformed(by: CGAffineTransform(scaleX: width / inputWidth,
                                                               y: height / inputHeight))
            .transformed(by: CGAffineTransform(translationX: left, y: bottom))
        let gray = CGFloat(114) / 255
        let padding = CIImage(color: CIColor(red: gray, green: gray, blue: gray)).cropped(to: bounds)
        let letterboxed = resized.composited(over: padding)

        context.render(letterboxed, to: paddedBuffer, bounds: bounds, colorSpace: colorSpace)
        try fillImageTensor()
        let output = try model.prediction(from: modelInput)
        let detection = try Self.decodeTop1(output, content: imageRect)
        // Display the same square seen by the model so the box and frame stay aligned.
        guard let preview = context.createCGImage(letterboxed, from: bounds,
                                                  format: .RGBA8, colorSpace: colorSpace) else {
            throw CameraError.setup("无法生成相机预览。")
        }
        return (preview, detection)
    }

    private func fillImageTensor() throws {
        let status = CVPixelBufferLockBaseAddress(paddedBuffer, .readOnly)
        guard status == kCVReturnSuccess else { throw CameraError.setup("无法读取图像缓冲区。") }
        defer { CVPixelBufferUnlockBaseAddress(paddedBuffer, .readOnly) }
        guard let bytes = CVPixelBufferGetBaseAddress(paddedBuffer)?.assumingMemoryBound(to: UInt8.self) else {
            throw CameraError.setup("图像缓冲区为空。")
        }
        let bytesPerRow = CVPixelBufferGetBytesPerRow(paddedBuffer)
        let normalizer: Float32 = 1 / 255
        imageTensor.withUnsafeMutableBufferPointer(ofType: Float32.self) { data, strides in
            for y in 0..<Self.size {
                let start = y * bytesPerRow
                let row = y * strides[2]
                for x in 0..<Self.size {
                    let pixel = start + 4 * x
                    let index = row + x * strides[3]
                    data[index] = Float32(bytes[pixel + 2]) * normalizer
                    data[index + strides[1]] = Float32(bytes[pixel + 1]) * normalizer
                    data[index + 2 * strides[1]] = Float32(bytes[pixel]) * normalizer
                }
            }
        }
    }

    private static func loadModel(_ name: String, config: MLModelConfiguration) throws -> MLModel {
        guard let url = Bundle.main.url(forResource: name, withExtension: "mlmodelc") else {
            throw CameraError.setup("安装包内找不到模型：\(name)。")
        }
        return try MLModel(contentsOf: url, configuration: config)
    }

    private static func encodePrompt(config: MLModelConfiguration) throws -> [String: MLFeatureValue] {
        let encoder = try loadModel("ref_yolo_world_x_multidataset_text_encoder_fp16", config: config)
        let ids = try MLMultiArray(shape: [1, 77], dataType: .int32)
        let mask = try MLMultiArray(shape: [1, 77], dataType: .int32)
        let tokenMask = try MLMultiArray(shape: [1, 1, 77], dataType: .float32)
        let textMask = try MLMultiArray(shape: [1, 1], dataType: .float32)
        for i in 0..<tokenCount {
            let valid = i < promptIDs.count
            ids[i] = NSNumber(value: valid ? promptIDs[i] : 49407)
            mask[i] = NSNumber(value: valid ? 1 : 0)
            tokenMask[i] = NSNumber(value: valid ? 1 : 0)
        }
        textMask[0] = 1

        let input = try MLDictionaryFeatureProvider(dictionary: [
            "input_ids": MLFeatureValue(multiArray: ids),
            "attention_mask": MLFeatureValue(multiArray: mask),
        ])
        let output = try encoder.prediction(from: input)
        let pooled = try outputArray(output, name: "pooled_text_features", shape: [1, 512], type: .float16)
        let tokens = try outputArray(output, name: "token_features", shape: [1, 77, 512], type: .float16)
        let pooled32 = try MLMultiArray(shape: [1, 1, 512], dataType: .float32)
        let tokens32 = try MLMultiArray(shape: [1, 1, 77, 512], dataType: .float32)

        let pooledStride = pooled.strides[1].intValue
        pooled.withUnsafeBufferPointer(ofType: Float16.self) { source in
            pooled32.withUnsafeMutableBufferPointer(ofType: Float32.self) { dest, strides in
                for col in 0..<512 {
                    dest[col * strides[2]] = Float32(source[col * pooledStride])
                }
            }
        }
        let tokenStrides = tokens.strides.map(\.intValue)
        tokens.withUnsafeBufferPointer(ofType: Float16.self) { source in
            tokens32.withUnsafeMutableBufferPointer(ofType: Float32.self) { dest, strides in
                for row in 0..<tokenCount {
                    for col in 0..<512 {
                        dest[row * strides[2] + col * strides[3]] =
                            Float32(source[row * tokenStrides[1] + col * tokenStrides[2]])
                    }
                }
            }
        }
        return ["pooled_text_features": pooled32, "token_features": tokens32,
                "token_attention_mask": tokenMask, "text_mask": textMask]
            .mapValues { MLFeatureValue(multiArray: $0) }
    }

    private static func outputArray(_ features: MLFeatureProvider, name: String,
                                    shape: [Int], type: MLMultiArrayDataType) throws -> MLMultiArray {
        guard let array = features.featureValue(for: name)?.multiArrayValue,
              array.shape.map(\.intValue) == shape, array.dataType == type else {
            throw CameraError.setup("模型输出 \(name) 的形状或类型不匹配。")
        }
        return array
    }

    private static func decodeTop1(_ output: MLFeatureProvider, content: CGRect) throws -> Detection? {
        var best: (logit: Float, level: Int, y: Int, x: Int)?
        let levelStrides = [8, 16, 32]
        for (level, stride) in levelStrides.enumerated() {
            let n = size / stride
            let scores = try outputArray(output, name: "cls_score_s\(level)", shape: [1, 1, n, n], type: .float32)
            let strides = scores.strides.map(\.intValue)
            scores.withUnsafeBufferPointer(ofType: Float32.self) { data in
                for y in 0..<n {
                    for x in 0..<n {
                        let value = data[y * strides[2] + x * strides[3]]
                        guard value.isFinite, value > (best?.logit ?? -.infinity) else { continue }
                        best = (value, level, y, x)
                    }
                }
            }
        }

        guard let best else { return nil }
        let score = 1 / (1 + exp(-Double(best.logit)))
        guard score >= 0.10 else { return nil }
        let stride = CGFloat(levelStrides[best.level])
        let n = size / levelStrides[best.level]
        let boxes = try outputArray(output, name: "bbox_pred_s\(best.level)", shape: [1, 4, n, n], type: .float32)
        let strides = boxes.strides.map(\.intValue)
        let index = best.y * strides[2] + best.x * strides[3]
        let distances = boxes.withUnsafeBufferPointer(ofType: Float32.self) { data in
            (0..<4).map { CGFloat(data[$0 * strides[1] + index]) * stride }
        }
        guard distances.allSatisfy({ $0.isFinite && $0 >= 0 }) else { return nil }
        let centerX = (CGFloat(best.x) + 0.5) * stride
        let centerY = (CGFloat(best.y) + 0.5) * stride
        let clipped = CGRect(x: centerX - distances[0], y: centerY - distances[1],
                             width: distances[0] + distances[2], height: distances[1] + distances[3])
            .intersection(content)
        guard !clipped.isNull, !clipped.isEmpty else { return nil }
        let canvasSize = CGFloat(size)
        return Detection(box: CGRect(x: clipped.minX / canvasSize, y: clipped.minY / canvasSize,
                                      width: clipped.width / canvasSize, height: clipped.height / canvasSize),
                         score: score)
    }
}
