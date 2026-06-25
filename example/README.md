# react-native-liveness-kit — Example (bare React Native CLI)

A **pure React Native 0.74 CLI** app (no Expo at all) that exercises the three
components. It uses `react-native-vision-camera`, `onnxruntime-react-native`,
React Navigation, and the community packages the library depends on:
`react-native-fs`, `@react-native-community/image-editor` and
`react-native-image-picker`.

## Prerequisites

- Node ≥ 18, a configured **Android SDK** (and/or **Xcode + CocoaPods** for iOS)
- A physical device is recommended (the camera does not work on simulators)

## One-time setup

From the **repository root** first — build the library and make sure the six
ONNX models are present:

```bash
npm install
node scripts/download-models.js   # downloads real models + generates liveness stubs
npm run build
```

Then set up the example:

```bash
cd example
npm install

# iOS only:
cd ios && pod install && cd ..
```

## Run

```bash
# Android (device or emulator connected)
npm run android

# iOS (device or simulator)
npm run ios
```

Metro is configured (`metro.config.js`) to:
- add `onnx` to `resolver.assetExts` so the bundled models load, and
- resolve `react-native-liveness-kit` from the parent folder during local dev.

## Native config already applied

- **Android** (`android/app/src/main/AndroidManifest.xml`): `CAMERA` +
  media-read permissions; `minSdkVersion = 26` (`android/build.gradle`) for
  Vision Camera v4.
- **iOS** (`ios/LivenessKitExample/Info.plist`): `NSCameraUsageDescription`,
  `NSPhotoLibraryUsageDescription`, `NSMicrophoneUsageDescription`.

## Screens

| Screen   | Component             | Notes                                            |
| -------- | --------------------- | ------------------------------------------------ |
| Home     | —                     | Dark menu (`#0A0A0A` / `#6C63FF`).               |
| Liveness | `<LivenessCheck/>`    | ⚠ Uses **stub** liveness models — see note below. |
| Gesture  | `<GestureVerification/>` | Enroll a reference photo, then perform gestures. |
| Age      | `<AgeEstimation/>`    | Camera or gallery; real InsightFace genderage.   |

> **Liveness models are stubs.** `liveness_1.onnx` / `liveness_2.onnx` are
> valid but untrained graphs (so the app builds and runs). The liveness screen
> will return a result, but it is **not** real anti-spoofing until you replace
> them with converted MiniFASNet models — see `scripts/download-models.js` and
> the project README. Face detection, landmarks, age and identity embedding all
> use real models.

## Troubleshooting

- **"Unable to resolve …onnx"** — make sure `metro.config.js` adds `'onnx'` to
  `assetExts` and that the model files exist in `../models/`.
- **`Cannot read property 'NativeModule' of undefined` (or a missing native
  module) at startup** — a native package was not linked. Re-run `pod install`
  (iOS) / rebuild (Android) after `npm install`, then do a clean build.
- **`CocoaPods could not find compatible versions for onnxruntime-react-native`
  / `… required a higher minimum deployment target`** — `onnxruntime-react-native`
  requires **iOS 15.1**. This is already set in `ios/Podfile`
  (`platform :ios, '15.1'` + a `post_install` that forces every pod to 15.1) and
  in the app target (`IPHONEOS_DEPLOYMENT_TARGET = 15.1`). If you regenerate the
  iOS project, re-apply those.
- **`VisionCamera.modulemap … not found`** — this means an earlier `pod install`
  failed and Pods were incomplete. Reinstall cleanly and clear stale build
  output:
  ```bash
  cd ios && rm -rf Pods Podfile.lock && pod install && cd ..
  rm -rf ~/Library/Developer/Xcode/DerivedData/LivenessKitExample-*
  # in Xcode: Product → Clean Build Folder (⇧⌘K), then build again
  ```
- **`pod install` crashes with a Ruby/ActiveSupport error** — don't run it under
  a broken rbenv/rvm Ruby. Use the system CocoaPods (`pod install`) or
  `bundle exec pod install` with the project `Gemfile`.
- **`Undefined symbol __swift_FORCE_LOAD_$_swiftCompatibility56` (referenced from
  `libVisionCamera.a`)** — the app target is Objective-C only, so Xcode doesn't
  link the Swift runtime needed by the Swift pods. Fixed here by including an
  empty `ios/noop.swift` in the app target with `SWIFT_VERSION = 5.0`.
  **Do not add a bridging header** — an empty bridging header makes
  `PrecompileSwiftBridgingHeader` depend on the pod module maps before they are
  built, which breaks the **device** build with `VisionCamera.modulemap not
  found`. The dummy `.swift` file alone is enough to link the Swift runtime.
- **`VisionCamera.modulemap not found`** — you are building the `.xcodeproj`
  instead of the `.xcworkspace`. Always open / build
  **`ios/LivenessKitExample.xcworkspace`** (CocoaPods integration lives there).
- **Dozens of `Clang dependency scanner failure: fatal error: module map file …
  not found`** (Xcode 16/26) — caused by **Explicitly Built Modules**: the
  dependency scanner runs before CocoaPods generates pod module maps. This is
  disabled here (`CLANG_ENABLE_EXPLICIT_MODULES = NO` /
  `SWIFT_ENABLE_EXPLICIT_MODULES = NO`) on the app target and on every pod via
  `Podfile` `post_install`. If they come back, confirm those settings are `NO`,
  then **Product → Clean Build Folder (⇧⌘K)** and rebuild.
- **Camera permission denied** — grant it in system settings and relaunch.
