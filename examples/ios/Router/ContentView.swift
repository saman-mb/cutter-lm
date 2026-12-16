import SwiftUI

struct ContentView: View {
    @EnvironmentObject private var model: TaskRouterModel
    @FocusState private var taskInputFocused: Bool

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    taskInputSection
                    gatewaySettingsSection
                    fixtureSection
                    routeButton
                    if let errorMessage = model.errorMessage {
                        errorSection(errorMessage)
                    }
                    if let routedTask = model.routedTask {
                        resultSection(routedTask)
                    }
                    disclaimerSection
                }
                .padding(16)
            }
            .background(NauticalTheme.deepNavy.ignoresSafeArea())
            .navigationTitle("Task Router")
            .toolbarBackground(NauticalTheme.deepNavy, for: .navigationBar)
            .toolbarColorScheme(.dark, for: .navigationBar)
            .tint(NauticalTheme.seaGlass)
        }
    }

    private var taskInputSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Task")
                .font(.headline)
                .foregroundStyle(NauticalTheme.foam)
            TextField("e.g. add buy salt to the shopping list", text: $model.taskInput, axis: .vertical)
                .lineLimit(2...5)
                .focused($taskInputFocused)
                .padding(12)
                .background(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .fill(NauticalTheme.hullNavy)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .stroke(NauticalTheme.seaGlass.opacity(0.4), lineWidth: 1)
                )
                .accessibilityLabel("Task input")
                .accessibilityHint("Describe the task for the router model")
        }
    }

    private var gatewaySettingsSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Gateway")
                .font(.headline)
                .foregroundStyle(NauticalTheme.foam)
            LabeledContent("Gateway URL") {
                TextField("http://127.0.0.1:1235/v1", text: $model.gatewayBaseURL)
                    .textInputAutocapitalization(.never)
                    .keyboardType(.URL)
                    .autocorrectionDisabled()
                    .foregroundStyle(NauticalTheme.foam)
                    .accessibilityLabel("Gateway base URL")
            }
            LabeledContent("Model alias") {
                TextField("qwen3-0.6b-gguf", text: $model.modelAlias)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .foregroundStyle(NauticalTheme.foam)
                    .accessibilityLabel("Model alias for the exported GGUF")
            }
        }
        .padding(14)
        .background(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .fill(NauticalTheme.hullNavy)
        )
    }

    private var fixtureSection: some View {
        Toggle(isOn: $model.fixtureModeEnabled) {
            VStack(alignment: .leading, spacing: 2) {
                Text("Offline fixture mode")
                    .font(.body)
                    .foregroundStyle(NauticalTheme.foam)
                Text("Deterministic sample replies. No network, not model output.")
                    .font(.caption)
                    .foregroundStyle(NauticalTheme.lantern)
            }
        }
        .tint(NauticalTheme.seaGlass)
        .accessibilityHint("When on, replies come from fixed offline fixtures")
    }

    private var routeButton: some View {
        Button {
            Task { await model.routeTask() }
        } label: {
            Group {
                if model.isBusy {
                    ProgressView()
                        .progressViewStyle(.circular)
                        .tint(NauticalTheme.deepNavy)
                        .frame(maxWidth: .infinity)
                } else {
                    Text("Route task")
                        .font(.headline)
                        .frame(maxWidth: .infinity)
                }
            }
            .padding(.vertical, 6)
        }
        .buttonStyle(.borderedProminent)
        .tint(NauticalTheme.seaGlass)
        .foregroundStyle(NauticalTheme.deepNavy)
        .disabled(model.isBusy)
        .accessibilityLabel("Route task")
        .accessibilityHint("Sends the task to the configured gateway and shows the decision")
    }

    private func errorSection(_ message: String) -> some View {
        SeaGlassCard(tint: NauticalTheme.lantern) {
            Label {
                Text(message)
                    .font(.callout)
                    .foregroundStyle(NauticalTheme.foam)
            } icon: {
                Image(systemName: "exclamationmark.triangle.fill")
                    .foregroundStyle(NauticalTheme.lantern)
            }
        }
        .accessibilityElement(children: .combine)
        .accessibilityLabel("Error: \(message)")
    }

    private func resultSection(_ routedTask: RoutedTask) -> some View {
        SeaGlassCard {
            if routedTask.isFixture {
                Label("OFFLINE FIXTURE — deterministic sample, not model output", systemImage: "flag.2.crossed.fill")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(NauticalTheme.lantern)
            }
            decisionRow("Act", value: routedTask.decision.act.displayName)
            decisionRow("Intent", value: routedTask.decision.intent)
            if let title = routedTask.decision.title {
                decisionRow("Title", value: title)
            }
            if let target = routedTask.decision.target {
                decisionRow("Target", value: target)
            }
            if let reply = routedTask.decision.reply {
                decisionRow("Reply", value: reply)
            }
            Text(String(format: "Latency: %.0f ms", routedTask.latencyMilliseconds))
                .font(.caption)
                .foregroundStyle(NauticalTheme.seaGlass)
                .accessibilityLabel(String(format: "Measured latency %.0f milliseconds", routedTask.latencyMilliseconds))
        }
        .accessibilityElement(children: .combine)
    }

    private func decisionRow(_ label: String, value: String) -> some View {
        HStack(alignment: .top) {
            Text(label)
                .font(.subheadline.weight(.semibold))
                .foregroundStyle(NauticalTheme.seaGlass)
                .frame(width: 56, alignment: .leading)
            Text(value)
                .font(.body)
                .foregroundStyle(NauticalTheme.foam)
        }
    }

    private var disclaimerSection: some View {
        Text("The router only classifies and displays decisions. This app never executes actions on your device.")
            .font(.footnote)
            .foregroundStyle(NauticalTheme.foam.opacity(0.75))
    }
}

#Preview {
    ContentView()
        .environmentObject(TaskRouterModel())
}