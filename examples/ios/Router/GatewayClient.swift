import Foundation

/// Errors surfaced to the UI when a gateway round trip fails.
enum GatewayError: Error, LocalizedError {
    case invalidURL(String)
    case httpStatus(Int)
    case emptyResponse

    var errorDescription: String? {
        switch self {
        case .invalidURL(let value):
            return "Gateway URL is not valid: \(value)"
        case .httpStatus(let code):
            return "Gateway returned HTTP \(code)."
        case .emptyResponse:
            return "Gateway returned an empty response body."
        }
    }
}

/// Thin client for an OpenAI-compatible `/chat/completions` endpoint serving
/// the exported GGUF router model. All requests are plain URLSession calls;
/// no secrets are embedded and the URL/model come from user settings.
struct GatewayClient {
    var baseURL: URL
    var modelAlias: String
    var urlSession: URLSession = .shared

    /// Builds the chat-completions request without performing I/O so tests can
    /// verify the wire format.
    func makeRequest(userText: String) throws -> URLRequest {
        let endpoint = baseURL.appendingPathComponent("chat/completions")
        var request = URLRequest(url: endpoint)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")

        let body: [String: Any] = [
            "model": modelAlias,
            "temperature": 0,
            "messages": [
                ["role": "system", "content": SystemPrompt.taskRouter],
                ["role": "user", "content": userText],
            ],
        ]
        request.httpBody = try JSONSerialization.data(withJSONObject: body)
        return request
    }

    /// Sends the task text and returns the raw assistant message content.
    /// The caller measures latency around this call.
    func complete(userText: String) async throws -> String {
        let request = try makeRequest(userText: userText)
        let (data, response) = try await urlSession.data(for: request)
        if let http = response as? HTTPURLResponse, http.statusCode != 200 {
            throw GatewayError.httpStatus(http.statusCode)
        }
        guard !data.isEmpty else { throw GatewayError.emptyResponse }
        let object = try JSONSerialization.jsonObject(with: data)
        guard
            let envelope = object as? [String: Any],
            let choices = envelope["choices"] as? [[String: Any]],
            let message = choices.first?["message"] as? [String: Any],
            let content = message["content"] as? String
        else {
            throw GatewayError.emptyResponse
        }
        return content
    }
}