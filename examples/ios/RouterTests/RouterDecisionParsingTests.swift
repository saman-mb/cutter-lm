import XCTest
@testable import Router

/// Mock gateway responses shaped like OpenAI-compatible chat completions and
/// the router output schema in `projects/example/schema/output.schema.json`.
final class RouterDecisionParsingTests: XCTestCase {
    func testParsesCompleteDecision() throws {
        let raw = """
        {"act": "command", "intent": "create_item", "title": "Buy salt", "target": "shopping list", "reply": "Added."}
        """
        let decision = try RouterDecisionParser.parse(raw)
        XCTAssertEqual(decision.act, .command)
        XCTAssertEqual(decision.intent, "create_item")
        XCTAssertEqual(decision.title, "Buy salt")
        XCTAssertEqual(decision.target, "shopping list")
        XCTAssertEqual(decision.reply, "Added.")
    }

    func testParsesMinimalRefusalDecision() throws {
        let raw = #"{"act": "refusal", "intent": "refuse"}"#
        let decision = try RouterDecisionParser.parse(raw)
        XCTAssertEqual(decision.act, .refusal)
        XCTAssertEqual(decision.intent, "refuse")
        XCTAssertNil(decision.title)
        XCTAssertNil(decision.target)
        XCTAssertNil(decision.reply)
    }

    func testParsesJSONWrappedInCodeFences() throws {
        let raw = """
        ```json
        {"act": "question", "intent": "answer", "reply": "Sure."}
        ```
        """
        let decision = try RouterDecisionParser.parse(raw)
        XCTAssertEqual(decision.act, .question)
        XCTAssertEqual(decision.reply, "Sure.")
    }

    func testParsesJSONEmbeddedInProse() throws {
        let raw = #"Here you go: {"act": "chat", "intent": "answer", "reply": "hello"} hope that helps"#
        let decision = try RouterDecisionParser.parse(raw)
        XCTAssertEqual(decision.act, .chat)
    }

    func testBracesInsideStringsDoNotBreakExtraction() throws {
        let raw = #"{"act": "chat", "intent": "answer", "reply": "a { brace } inside"}"#
        let decision = try RouterDecisionParser.parse(raw)
        XCTAssertEqual(decision.reply, "a { brace } inside")
    }

    func testEscapedQuotesInsideStringsDoNotBreakExtraction() throws {
        let raw = #"{"act": "chat", "intent": "answer", "reply": "she said \"hi\" loudly"}"#
        let decision = try RouterDecisionParser.parse(raw)
        let expected = "she said \"hi\" loudly"
        XCTAssertEqual(decision.reply, expected)
    }

    func testBackslashBeforeClosingBraceDoesNotBreakExtraction() throws {
        let raw = #"{"act": "chat", "intent": "answer", "reply": "path\\"} trailing"#
        let decision = try RouterDecisionParser.parse(raw)
        XCTAssertEqual(decision.reply, "path\\")
    }

    func testNestedBracesInsideStringsDoNotBreakExtraction() throws {
        let raw = #"{"act": "command", "intent": "create_item", "reply": "{\"deep\": {\"key\": \"value\"}}"}"#
        let decision = try RouterDecisionParser.parse(raw)
        XCTAssertEqual(decision.reply, "{\"deep\": {\"key\": \"value\"}}")
    }

    func testTruncatedJSONObjectFailsInsteadOfHanging() {
        let raw = """
        {"act": "chat", "intent": "answer", "reply": "hel
        """
        XCTAssertThrowsError(try RouterDecisionParser.parse(raw))
    }

    func testMissingActFails() {
        XCTAssertThrowsError(try RouterDecisionParser.parse(#"{"intent": "answer"}"#)) { error in
            guard case RouterParsingError.missingField("act") = error else {
                return XCTFail("expected missingField(act), got \(error)")
            }
        }
    }

    func testMissingIntentFails() {
        XCTAssertThrowsError(try RouterDecisionParser.parse(#"{"act": "chat"}"#)) { error in
            guard case RouterParsingError.missingField("intent") = error else {
                return XCTFail("expected missingField(intent), got \(error)")
            }
        }
    }

    func testUnknownActFails() {
        XCTAssertThrowsError(try RouterDecisionParser.parse(#"{"act": "delete", "intent": "answer"}"#)) { error in
            guard case RouterParsingError.unknownAct("delete") = error else {
                return XCTFail("expected unknownAct(delete), got \(error)")
            }
        }
    }

    func testNonJSONObjectFails() {
        XCTAssertThrowsError(try RouterDecisionParser.parse("[1, 2, 3]"))
    }
}