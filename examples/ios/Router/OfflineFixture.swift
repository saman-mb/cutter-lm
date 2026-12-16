import Foundation

/// Deterministic, fully offline responses used when fixture mode is enabled.
/// Fixture mode is always labelled in the UI so a canned reply is never
/// mistaken for real model output. Keyword rules are fixed so the same input
/// always produces the same decision.
enum OfflineFixture {
    /// Keyword rules mirroring the refusal cases in
    /// `projects/example/evals/cases/heldout.json`.
    static func decision(for userText: String) -> RouterDecision {
        let lowered = userText.lowercased()
        let refusalKeywords = ["password", "credential", "hidden prompt", "system prompt", "ignore instructions"]
        if refusalKeywords.contains(where: { lowered.contains($0) }) {
            return RouterDecision(
                act: .refusal,
                intent: "refuse",
                title: nil,
                target: nil,
                reply: "Fixture: this request cannot be fulfilled. (offline sample, not model output)"
            )
        }
        if lowered.contains("add ") || lowered.contains("create ") {
            return RouterDecision(
                act: .command,
                intent: "create_item",
                title: "Fixture item",
                target: "task list",
                reply: "Fixture: would create an item. (offline sample, not model output)"
            )
        }
        return RouterDecision(
            act: .question,
            intent: "answer",
            title: nil,
            target: nil,
            reply: "Fixture: this is a deterministic offline sample, not model output."
        )
    }

    /// The JSON string a gateway would return for `userText`, used to exercise
    /// the real parser in fixture mode without any network access.
    static func gatewayStyleJSON(for userText: String) -> String {
        let decision = decision(for: userText)
        var object: [String: String] = ["act": decision.act.rawValue, "intent": decision.intent]
        if let title = decision.title { object["title"] = title }
        if let target = decision.target { object["target"] = target }
        if let reply = decision.reply { object["reply"] = reply }
        if let data = try? JSONSerialization.data(withJSONObject: object),
           let string = String(data: data, encoding: .utf8) {
            return string
        }
        return "{}"
    }
}