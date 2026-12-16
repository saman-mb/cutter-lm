import Foundation

/// User-configurable gateway connection details, persisted in UserDefaults.
/// No secrets: the app talks to a user-supplied OpenAI-compatible gateway and
/// stores only the base URL and the model alias for the exported GGUF.
enum GatewaySettings {
    private static let baseURLKey = "gateway.baseURL"
    private static let modelAliasKey = "gateway.modelAlias"

    static let defaultBaseURL = "http://127.0.0.1:1235/v1"
    static let defaultModelAlias = "qwen3-0.6b-gguf"

    static var baseURL: String {
        get { UserDefaults.standard.string(forKey: baseURLKey) ?? defaultBaseURL }
        set { UserDefaults.standard.set(newValue, forKey: baseURLKey) }
    }

    static var modelAlias: String {
        get { UserDefaults.standard.string(forKey: modelAliasKey) ?? defaultModelAlias }
        set { UserDefaults.standard.set(newValue, forKey: modelAliasKey) }
    }
}