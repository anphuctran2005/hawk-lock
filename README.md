# HawkLock (MVP Phase 1)

Offline Android camera-scanner app powered by a Rust core (`ort` / ONNX Runtime) and Kotlin Jetpack Compose + CameraX. Enter a text description of a target object or animal, scan your surroundings, and HawkLock highlights matches and smoothly auto-zooms onto the strongest locked target.

## Architecture

- **`rust_core/`**: Rust `cdylib` + `rlib` crate owning image preprocessing (letterbox resize, normalization), ONNX inference (YOLO-World I/O structure), NMS/filtering, deterministic mock fallback, and a PC CLI tester (`src/bin/test_cli.rs`).
- **`android_app/`**: Kotlin + Jetpack Compose + Material 3 + CameraX (`Preview` + `ImageAnalysis`), coordinate rotation mapping, `Canvas` overlay, and `AutoZoomController`.
- **`models/`**: Local `.onnx` model directory (ignored by Git).
- **`docs/SPEC.md`**: MVP technical specification.
- **`AGENTS.md`**: Architecture guardrails, NDK build rules, and delivery workflow.

## Prerequisites

- **PC (Steps 1–2):** Rust (`rustc`, `cargo`)
- **Android Cross-Compile (Step 3):**
  - `rustup target add aarch64-linux-android`
  - `cargo install cargo-ndk`
  - Android NDK (e.g., `27.1.12297006` under `%LOCALAPPDATA%\Android\Sdk\ndk\`)
- **Android APK Build (Step 4):**
  - Android SDK (`compileSdk = 35`) and Android Studio / Gradle with JDK 17–21.

## Quick Verification Commands

```powershell
# Rust library & CLI check
cargo check --manifest-path rust_core/Cargo.toml
cargo test --manifest-path rust_core/Cargo.toml
cargo run --manifest-path rust_core/Cargo.toml --bin test_cli
```

```powershell
# Android NDK build (Step 3+)
$env:ANDROID_NDK_HOME = "$env:LOCALAPPDATA\Android\Sdk\ndk\27.1.12297006"
cargo ndk -t arm64-v8a -o android_app/app/src/main/jniLibs build --release --manifest-path rust_core/Cargo.toml
```

## Delivery Roadmap

1. **Step 1:** Workspace scaffold (`rust_core/`, `android_app/`, `models/`, `README.md`, `AGENTS.md`).
2. **Step 2:** `rust_core/` preprocessing, ONNX session + mock fallback, and PC `test_cli`.
3. **Step 3:** `cargo-ndk` cross-compilation (`arm64-v8a`) and UniFFI (or minimal JNI) Kotlin bindings.
4. **Step 4:** Compose UI, CameraX non-blocking pipeline, coordinate mapping, `Canvas` overlay, and `AutoZoomController`.
