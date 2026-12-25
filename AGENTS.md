# AGENTS.md — HawkLock (Rust + Android)

## 1. Project Overview

- **Name:** HawkLock (MVP Phase 1)
- **Goal:** Offline Android camera scanner where the user enters a text description -> scans surroundings -> Rust core runs open-vocabulary ONNX detection -> Android draws bounding boxes and smoothly auto-zooms onto the best match.
- **Reference:** Read `docs/SPEC.md` before implementing any feature or changing API contracts.

## 2. Repository Layout

- `rust_core/` — Rust library (`cdylib` + `rlib`) handling image preprocessing, `ort` (ONNX Runtime) inference, NMS/filtering, mock mode, and PC CLI tester (`src/bin/test_cli.rs`).
- `android_app/` — Kotlin + Jetpack Compose + Material 3 + CameraX (`Preview`, `ImageAnalysis`).
- `models/` — Local `.onnx` model files (do not commit large binaries).
- `docs/SPEC.md` — Detailed MVP technical specification.

## 3. Architecture & Separation of Concerns

- **Rust (`rust_core/`):** Owns image buffers, letterbox resize, normalization, ONNX inference, post-processing, and deterministic mock fallback.
- **Android (`android_app/`):** Owns UI, lifecycle, camera permissions, `PreviewView`, `Canvas` overlay, coordinate rotation mapping, and `AutoZoomController` (`cameraControl.setZoomRatio()`).
- **Bridge:** Prefer **UniFFI**; use minimal **JNI** only if UniFFI causes hard NDK toolchain conflicts.
- **Data Contract:**
  - `Detection { label: String, score: f32, x1: f32, y1: f32, x2: f32, y2: f32 }` (normalized `0.0..1.0`).
  - `init_model(model_path: String) -> bool`
  - `detect_frame(frame_bytes: Vec<u8>, width: u32, height: u32, query: String, threshold: f32) -> Vec<Detection>`

## 4. Build & Verify Commands

- **PC Rust check & CLI test:**
  - `cargo check --manifest-path rust_core/Cargo.toml`
  - `cargo test --manifest-path rust_core/Cargo.toml`
  - `cargo run --manifest-path rust_core/Cargo.toml --bin test_cli -- --image <path> --query "<text>"`
- **Android NDK cross-compile (`arm64-v8a`, requires `rustup target add aarch64-linux-android` and `cargo-ndk`):**
  - Set `ANDROID_NDK_HOME` (e.g. `$env:LOCALAPPDATA\Android\Sdk\ndk\27.1.12297006` on Windows)
  - `cargo ndk -t arm64-v8a -o android_app/app/src/main/jniLibs build --release --manifest-path rust_core/Cargo.toml`
- **Android APK build (`com.hawklock.app`, `compileSdk = 35`, `minSdk = 26`):**
  - Open `android_app/` in Android Studio or add Gradle Wrapper (`gradlew.bat assembleDebug`) with JDK 17–21.

## 5. Guardrails & Coding Rules

- **Offline MVP only:** No cloud APIs, no databases, no unnecessary abstractions.
- **Never panic on runtime gaps:** Missing `.onnx` model files must gracefully switch to deterministic mock mode; denied camera permissions must show an inline status banner.
- **Non-blocking camera pipeline:** Use `STRATEGY_KEEP_ONLY_LATEST` and drop incoming frames while inference is busy.
- **Anti-jitter Auto-Zoom:** Require `score >= 0.45f` across `3` consecutive frames, clamp `zoomRatio` in `1.0f..2.5f`, apply deadband hysteresis + `600–1000 ms` cooldown, and reset to `1.0f` after sustained target loss.
- **Sequential delivery:** Implement one step at a time (Step 1: Scaffold -> Step 2: Rust core + CLI -> Step 3: NDK + bindings -> Step 4: Android UI/CameraX). Do not skip ahead without verification.

## 6. Reporting Format

After each step, report concisely:

1. Files created or modified.
2. Commands executed and verification result.
3. Blockers, warnings, or open decisions for the next step.
