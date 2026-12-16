import Foundation

/// One of the four `act` values in the router output schema
/// (`projects/example/schema/output.schema.json`).
enum RouterAct: String, Codable, CaseIterable, Equatable {
    case question
    case refusal
    case chat
    case command

    var displayName: String { rawValue.capitalized }
}

/// The structured routing decision the gateway model must return.
/// `act` and `intent` are required; `title`, `target`, and `reply` are
/// optional per the schema.
struct RouterDecision: Codable, Equatable {
    let act: RouterAct
    let intent: String
    var title: String?
    var target: String?
    var reply: String?

    var summary: String {
        let parts = [
            "Act: \(act.displayName)",
            "Intent: \(intent)",
            title.map { "Title: \($0)" },
            target.map { "Target: \($0)" },
            reply.map { "Reply: \($0)" },
        ].compactMap { $0 }
        return parts.joined(separator: "\n")
    }
}

enum RouterParsingError: Error, LocalizedError {
    case notJSON
    case notAnObject
    case missingField(String)
    case unknownAct(String)

    var errorDescription: String? {
        switch self {
        case .notJSON:
            return "The gateway response was not valid JSON."
        case .notAnObject:
            return "The gateway response JSON was not an object."
        case .missingField(let field):
            return "The gateway response is missing the required field \"\(field)\"."
        case .unknownAct(let value):
            return "The gateway response used an unknown act \"\(value)\"."
        }
    }
}

/// Parses and validates the model's routing decision. The model is instructed
/// to return only one JSON object, but small models sometimes wrap it in code
/// fences or surrounding prose, so extraction is deliberately lenient while
/// validation stays strict.
enum RouterDecisionParser {
    static func parse(_ rawText: String) throws -> RouterDecision {
        let candidate = extractJSONObject(from: rawText)
        guard let data = candidate.data(using: .utf8) else {
            throw RouterParsingError.notJSON
        }
        guard
            let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else {
            throw RouterParsingError.notAnObject
        }
        guard let actRaw = object["act"] as? String else {
            throw RouterParsingError.missingField("act")
        }
        guard let act = RouterAct(rawValue: actRaw.lowercased()) else {
            throw RouterParsingError.unknownAct(actRaw)
        }
        guard let intent = object["intent"] as? String, !intent.isEmpty else {
            throw RouterParsingError.missingField("intent")
        }
        return RouterDecision(
            act: act,
            intent: intent,
            title: object["title"] as? String,
            target: object["target"] as? String,
            reply: object["reply"] as? String
        )
    }

    /// Finds the first balanced `{...}` object in the text so fenced or
    /// prose-wrapped JSON still parses.
    static func extractJSONObject(from text: String) -> String {
        guard let start = text.firstIndex(of: "{") else { return text }
        var depth = 0
        var inString = false
        var escaped = false
        var index = start
        while index < text.endIndex {
            let character = text[index]
            if escaped {
                escaped = false
                continue
            }
            if character == "\\" && inString {
                escaped = true
                continue
            }
            if character == "\"" {
                inString.toggle()
                continue
            }
            guard !inString else { continue }
            if character == "{" {
                depth += 1
            } else if character == "}" {
                depth -= 1
                if depth == 0 {
                    return String(text[start...index])
                }
            }
            index = text.index(after: index)
        }
        // Unbalanced braces: hand the raw text back and let JSON decoding fail.
        return text
    }
}