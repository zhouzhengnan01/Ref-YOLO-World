import Foundation

/// Byte-level BPE for the CLIP ViT-B/32 tokenizer bundled with the app.
struct CLIPTokenizer {
    static let sequenceLength = 77

    struct Encoding {
        let ids: [Int32]
        let attentionMask: [Int32]
    }

    enum TokenizerError: LocalizedError {
        case invalidVocabulary, emptyPrompt, promptTooLong

        var errorDescription: String? {
            switch self {
            case .invalidVocabulary: return "无法读取 CLIP 词表。"
            case .emptyPrompt: return "请输入要检测的物体描述。"
            case .promptTooLong: return "描述太长，请缩短后重试。"
            }
        }
    }

    private struct Pair: Hashable {
        let first: String
        let second: String
    }

    private struct TokenizerFile: Decodable {
        struct Model: Decodable {
            let vocab: [String: Int32]
            let merges: [String]
        }

        let model: Model
    }

    // The same split pattern as the pinned Hugging Face CLIP tokenizer.
    private static let pieces = try! NSRegularExpression(
        pattern: #"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+"#
    )
    private static let byteSymbols: [String] = {
        let verbatim = Set(Array(33...126) + Array(161...172) + Array(174...255))
        var next = 256
        return (0..<256).map { byte in
            if verbatim.contains(byte) { return String(UnicodeScalar(byte)!) }
            defer { next += 1 }
            return String(UnicodeScalar(next)!)
        }
    }()

    private let vocab: [String: Int32]
    private let ranks: [Pair: Int]
    private let start: Int32
    private let end: Int32

    init(contentsOf url: URL) throws {
        let data = try Data(contentsOf: url)
        let model = try JSONDecoder().decode(TokenizerFile.self, from: data).model
        guard let start = model.vocab["<|startoftext|>"], let end = model.vocab["<|endoftext|>"] else {
            throw TokenizerError.invalidVocabulary
        }
        var ranks: [Pair: Int] = [:]
        ranks.reserveCapacity(model.merges.count)
        for (rank, merge) in model.merges.enumerated() {
            let symbols = merge.split(separator: " ", maxSplits: 1)
            guard symbols.count == 2 else { throw TokenizerError.invalidVocabulary }
            ranks[Pair(first: String(symbols[0]), second: String(symbols[1]))] = rank
        }
        self.vocab = model.vocab
        self.ranks = ranks
        self.start = start
        self.end = end
    }

    func encode(_ prompt: String) throws -> Encoding {
        guard prompt.utf8.count <= 4096 else { throw TokenizerError.promptTooLong }
        let text = prompt.precomposedStringWithCanonicalMapping.lowercased() as NSString
        let matches = Self.pieces.matches(in: text as String, range: NSRange(location: 0, length: text.length))
        guard !matches.isEmpty else { throw TokenizerError.emptyPrompt }

        var ids = [start]
        for match in matches {
            let piece = text.substring(with: match.range)
            let remaining = Self.sequenceLength - 1 - ids.count // Reserve one slot for EOS.
            if remaining == 0 { break }
            if piece == "<|startoftext|>" || piece == "<|endoftext|>" {
                ids.append(piece == "<|startoftext|>" ? start : end)
            } else {
                ids.append(contentsOf: tokens(for: piece).prefix(remaining))
            }
        }
        ids.append(end)
        let validCount = ids.count
        let padding = Self.sequenceLength - validCount
        ids += Array(repeating: end, count: padding) // CLIP uses EOS as the padding ID.
        return Encoding(ids: ids, attentionMask: Array(repeating: 1, count: validCount)
            + Array(repeating: 0, count: padding))
    }

    private func tokens(for piece: String) -> [Int32] {
        var symbols = piece.utf8.map { Self.byteSymbols[Int($0)] }
        guard !symbols.isEmpty else { return [] }
        symbols[symbols.count - 1] += "</w>"
        while symbols.count > 1 {
            var best: Pair?
            var bestRank = Int.max
            for i in 0..<(symbols.count - 1) {
                let pair = Pair(first: symbols[i], second: symbols[i + 1])
                if let rank = ranks[pair], rank < bestRank {
                    best = pair
                    bestRank = rank
                }
            }
            guard let best else { break }
            var merged: [String] = []
            var i = 0
            while i < symbols.count {
                if i + 1 < symbols.count, symbols[i] == best.first, symbols[i + 1] == best.second {
                    merged.append(best.first + best.second)
                    i += 2
                } else {
                    merged.append(symbols[i])
                    i += 1
                }
            }
            symbols = merged
        }
        return symbols.map { vocab[$0] ?? end }
    }
}
