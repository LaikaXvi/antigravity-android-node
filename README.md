# Antigravity Android Node (`.apk`)

Repurpose locked-bootloader ARM64 Android phones into standalone **Google Antigravity (AI Ultra)** server nodes — no root, no Termux, no glibc wrapper, no Python required.

Bundles Google's official **Android ARM64 Bionic `agy`** binary (`jniLibs/arm64-v8a/libagy.so`) inside a native Kotlin `ForegroundService` exposing the exact same HTTP/SSE bridge (`/health`, `/models`, `/chat`, `/reset`, `/reload`) used by **Antigravity Slide-Out**.

## Features

- **Native Bionic execution:** Runs Google's official `android_arm64` `agy` binary directly from `nativeLibraryDir/libagy.so` (`extractNativeLibs="true"`).
- **Always-on Foreground Service:** Holds `PARTIAL_WAKE_LOCK` + `WifiLock` and auto-starts on reboot (`BOOT_COMPLETED`).
- **Zero-dependency Kotlin HTTP/SSE bridge:** Streams live `Thinking…` / `Working…` / tool-call statuses and response tokens directly to `antigravity-slideout` over port `8766` with Bearer Token auth.
- **Automated CI APK builds:** `.github/workflows/build-apk.yml` fetches and SHA-512 verifies the latest `android_arm64` `agy` binary, builds `antigravity-android-node.apk`, and publishes it to GitHub Releases.

## Setup on an Android Phone

1. Download `antigravity-android-node.apk` from **Releases** and sideload it onto your ARM64 Android device.
2. Disable Android battery optimization for **Antigravity Node** (Settings → Apps → Antigravity Node → Battery → Unrestricted).
3. Tap **Sign in to Google AI Ultra (agy)** to link your Google account once.
4. Tap **Start Node**, copy the displayed Endpoint + Bearer Token, and paste them into **Antigravity Slide-Out** (over LAN or Tailscale).
