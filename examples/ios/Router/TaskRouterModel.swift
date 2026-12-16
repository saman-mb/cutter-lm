import Combine
import Foundation

/// Where the displayed decision came from. The UI always shows this badge so
/// fixture output is never mistaken for real model output.
enum DecisionSource: Equatable {
    case gateway
    case offlineFixture
}

struct RoutedTask {
    let decision: RouterDecision
    let source: DecisionSource
    let latencyMilliseconds: Double
    let isFixture: Bool
}

/// Drives one task-routing round trip: build request, measure latency, parse
/// the structured decision, and surface errors. The model never executes
/// anything — results are displayed only.
@MainActor
final class TaskRouterModel: ObservableObject {
    @Published var taskInput: String = ""
    @Published var gatewayBaseURL: String = GatewaySettings.baseURL {
        didSet { GatewaySettings.baseURL = gatewayBaseURL }
    }
    @Published var modelAlias: String = GatewaySettings.modelAlias {
        didSet { GatewaySettings.modelAlias = modelAlias }
    }
    @Published var fixtureModeEnabled: Bool = false
    @Published var isRouting: Bool = false
    @Published var routedTask: RoutedTask?
    @Published var errorMessage: String?

    var isBusy: Bool { isRouting }

    func routeTask() async {
        let text = taskInput.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else {
            errorMessage = "Enter a task first."
            return
        }
        errorMessage = nil
        routedTask = nil
        isRouting = true
        defer { isRouting = false }

        let started = ContinuousClock.now
        do {
            let rawContent: String
            if fixtureModeEnabled {
                // Deterministic offline path: no URLSession call happens here.
                rawContent = OfflineFixture.gatewayStyleJSON(for: text)
            } else {
                let client = GatewayClient(
                    baseURL: try Self.resolvedURL(from: gatewayBaseURL),
                    modelAlias: modelAlias
                )
                rawContent = try await client.complete(userText: text)
            }
            let elapsed = started.duration(to: .now)
            let milliseconds = Double(elapsed.components.seconds) * 1000
                + Double(elapsed.components.attoseconds) / 1e15
            let decision = try RouterDecisionParser.parse(rawContent)
            routedTask = RoutedTask(
                decision: decision,
                source: fixtureModeEnabled ? .offlineFixture : .gateway,
                latencyMilliseconds: milliseconds,
                isFixture: fixtureModeEnabled
            )
        } catch {
            errorMessage = (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
        }
    }

    static func resolvedURL(from string: String) throws -> URL {
        guard let url = URL(string: string.trimmingCharacters(in: .whitespacesAndNewlines)),
              let scheme = url.scheme, scheme == "http" || scheme == "https" else {
            throw GatewayError.invalidURL(string)
        }
        return url
    }
}