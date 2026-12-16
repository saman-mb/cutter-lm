import SwiftUI

@main
struct RouterApp: App {
    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(TaskRouterModel())
        }
    }
}