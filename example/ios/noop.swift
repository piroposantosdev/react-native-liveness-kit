// Intentionally empty. Forces Xcode to link the Swift runtime libraries into
// the app target so symbols from Swift static pods (e.g. VisionCamera, which
// references __swift_FORCE_LOAD_$_swiftCompatibility56) resolve at link time.
import Foundation
