import SwiftUI

/// Nautical navy / sea glass palette. Backgrounds stay dark enough that the
/// foam-white foreground text keeps a high contrast ratio for readability
/// and VoiceOver users.
enum NauticalTheme {
    static let deepNavy = Color(red: 0.043, green: 0.106, blue: 0.196) // #0B1B32
    static let hullNavy = Color(red: 0.078, green: 0.176, blue: 0.310) // #142D4F
    static let seaGlass = Color(red: 0.498, green: 0.820, blue: 0.784) // #7FD1C8
    static let foam = Color(red: 0.949, green: 0.965, blue: 0.973) // #F2F6F8
    static let lantern = Color(red: 0.973, green: 0.749, blue: 0.408) // #F8BF68
}

/// Sea-glass card chrome shared by result and error panels.
struct SeaGlassCard<Content: View>: View {
    var tint: Color = NauticalTheme.seaGlass
    @ViewBuilder var content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            content
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .fill(NauticalTheme.hullNavy)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .stroke(tint.opacity(0.55), lineWidth: 1)
        )
    }
}