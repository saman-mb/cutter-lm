# iOS Task Router (gateway-served GGUF model)

A SwiftUI example app that sends a task string to an OpenAI-compatible
gateway serving the exported GGUF router model, and displays the structured
routing decision (`act` / `intent` / `title` / `target` / `reply`) with the
measured request latency.

The system prompt is a Swift mirror of
`projects/example/prompts/student_system.txt`, and the decision shape matches
`projects/example/schema/output.schema.json`.

## What it does

- SwiftUI task input plus configurable **gateway base URL** and **model
  alias** for the exported GGUF (persisted in UserDefaults, no embedded
  secrets).
- Requests go through `URLSession` to an OpenAI-compatible
  `POST {baseURL}/chat/completions` endpoint only.
- The assistant's message content is parsed into a `RouterDecision`
  (`act`, `intent`, required; `title`, `target`, `reply`, optional). Fenced
  or prose-wrapped JSON is tolerated; invalid or unknown values surface as
  visible errors.
- Every round trip shows the **measured latency** in milliseconds.
- **Offline fixture mode** (a toggle, clearly labelled in the UI with an
  "OFFLINE FIXTURE" badge) returns deterministic canned decisions through the
  same parser, with zero network access.
- Nautical navy / sea glass styling with VoiceOver labels, accessibility
  hints, and high-contrast text.

## What it never does

- It **never executes actions**. Decisions are displayed only.
- No embedded secrets, no analytics, no push, no delegation.
- No on-device inference — see limits below.

## Simulator setup

1. Open `Router.xcodeproj` in Xcode (16 or newer).
2. Select the **Router** scheme (shared) and an iOS Simulator destination,
   e.g. *iPhone 17*.
3. Run. The app starts in normal gateway mode with default settings:
   - Gateway URL: `http://127.0.0.1:1235/v1`
   - Model alias: `qwen3-0.6b-gguf`
4. Without a gateway, flip **Offline fixture mode** on to explore the UI with
   deterministic sample decisions.
5. To talk to a real gateway from the simulator, point the Gateway URL at
   your server. `http://127.0.0.1:1235/v1` from inside the simulator reaches
   a server running on the same Mac (the simulator shares the host loopback
   interface).

### Building and testing from the command line

```sh
# Build (no code signing needed for the simulator)
xcodebuild -project examples/ios/Router.xcodeproj \
  -scheme Router \
  -destination 'generic/platform=iOS Simulator' \
  -derivedDataPath /tmp/ios-build \
  CODE_SIGNING_ALLOWED=NO build

# Unit tests (mock response parsing, request shape, fixture determinism)
xcodebuild -project examples/ios/Router.xcodeproj \
  -scheme Router \
  -destination 'platform=iOS Simulator,name=iPhone 17' \
  -derivedDataPath /tmp/ios-build \
  CODE_SIGNING_ALLOWED=NO test
```

## Limits

- **Not on-device inference.** The GGUF model runs behind the gateway; the app
  is only a client. There is no bundled model, tokenizer, or runtime.
- The gateway must expose an OpenAI-compatible `/chat/completions` API.
- Latency shown includes network time to the gateway, not model load time.
- Fixture mode is for UI exploration and offline demos only; its replies are
  labelled everywhere and are never model output.
- Plain `http://` gateway URLs are allowed for local development; use
  `https://` for anything beyond localhost.