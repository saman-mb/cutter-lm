import XCTest
@testable import Router

/// Verifies the wire format sent to an OpenAI-compatible gateway without
/// performing any network I/O.
final class GatewayClientTests: XCTestCase {
    private func makeClient() -> GatewayClient {
        GatewayClient(baseURL: URL(string: "http://127.0.0.1:1235/v1")!, modelAlias: "qwen3-0.6b-gguf")
    }

    func testRequestTargetsChatCompletionsEndpoint() throws {
        let request = try makeClient().makeRequest(userText: "add buy salt")
        XCTAssertEqual(request.url?.absoluteString, "http://127.0.0.1:1235/v1/chat/completions")
        XCTAssertEqual(request.httpMethod, "POST")
        XCTAssertEqual(request.value(forHTTPHeaderField: "Content-Type"), "application/json")
    }

    func testRequestBodyCarriesSystemPromptAndUserMessage() throws {
        let client = makeClient()
        let request = try client.makeRequest(userText: "reset my password")
        let body = try XCTUnwrap(request.httpBody)
        let object = try JSONSerialization.jsonObject(with: body) as? [String: Any]
        let messages = try XCTUnwrap(object?["messages"] as? [[String: String]])
        XCTAssertEqual(object?["model"] as? String, "qwen3-0.6b-gguf")
        XCTAssertEqual(messages.count, 2)
        XCTAssertEqual(messages.first?["role"], "system")
        XCTAssertEqual(messages.first?["content"], SystemPrompt.taskRouter)
        XCTAssertEqual(messages.last?["role"], "user")
        XCTAssertEqual(messages.last?["content"], "reset my password")
    }

    func testSystemPromptMirrorMatchesStudentPromptContract() {
        // The mirror must keep the schema vocabulary the GGUF model expects.
        XCTAssertTrue(SystemPrompt.taskRouter.contains("deterministic task router"))
        XCTAssertTrue(SystemPrompt.taskRouter.contains("question, refusal, chat, or command"))
        XCTAssertTrue(SystemPrompt.taskRouter.contains("answer, create_item, revise_item, or refuse"))
    }
}