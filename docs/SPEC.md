# HawkLock — Technical Specification (MVP Phase 1)

## 1. Overview & MVP Goals

- **Project Name:** HawkLock (Android + Rust)
- **Core Goal:** User enters a short text query describing an object/animal -> opens the camera to scan around -> Rust core runs on-device open-vocabulary detection -> Android draws bounding boxes and smoothly auto-zooms onto the highest-confidence match.
- **MVP Scope:** 100% offline on-device (CPU / optional NNAPI), no cloud APIs, no database, no over-engineering.
- **Definition of Done (DoD):**
  - PC CLI test (`test_cli`) runs on a static image and outputs valid normalized `Detection` results.
  - Rust core cross-compiles to `arm64-v8a` `.so` via `cargo-ndk` and links cleanly into the Android APK.
  - Real-device scan renders bounding boxes and triggers smooth auto-zoom when `score >= 0.45` holds across 3 consecutive frames.

## 2. System Architecture

```text
[Android App: Kotlin + Jetpack Compose]
   ├── SearchBar (query_text, threshold, start/stop scan)
   ├── CameraX (PreviewView + ImageAnalysis YUV/RGB, STRATEGY_KEEP_ONLY_LATEST)
   ├── Overlay Canvas (bounding box, label, confidence score, lock reticle)
   └── AutoZoomController (lock-on debounce, hysteresis, clamp 1.0x..2.5x)
          │
          ▼  UniFFI (preferred) / clean JNI fallback
[Rust Core: rust_core (cdylib + rlib)]
   ├── Bridge API: init_model(), detect_frame()
   ├── Preprocessor: letterbox resize + normalize + prompt hook
   ├── Inference Engine: ort (ONNX Runtime) + YOLO-World ONNX
   └── Postprocessor: NMS, threshold filter, deterministic Mock mode
```

- **Separation of Concerns:** Kotlin owns lifecycle, camera permissions, `Canvas` rendering, and `cameraControl.setZoomRatio()`. Rust owns image buffers, tensor prep, inference, and post-processing.

## 3. Tech Stack

- **Rust Core (`rust_core/`):**
  - `ort` (ONNX Runtime Rust) for YOLO-World open-vocabulary ONNX inference.
  - `uniffi` for Kotlin bindings (fall back to minimal `jni` only if NDK binding generation blocks build).
  - `image` / `ndarray` for resizing and tensor preprocessing.
  - `cargo-ndk` targeting `aarch64-linux-android` (`arm64-v8a`).
- **Android App (`android_app/`):**
  - Kotlin, Jetpack Compose, Material 3.
  - CameraX (`camera-camera2`, `camera-lifecycle`, `camera-view`).
  - Coroutines & `StateFlow` for non-blocking frame pipelines.

## 4. API & Data Contract

- **`Detection` struct:**
  - `label: String`
  - `score: f32` (`0.0..1.0`)
  - `x1: f32`, `y1: f32`, `x2: f32`, `y2: f32` (normalized `0.0..1.0` relative to input frame)
- **Exported Rust Functions:**
  - `init_model(model_path: String) -> bool`: Loads the ONNX session; gracefully enters mock mode (no panic) if model file is missing or mock flag is enabled.
  - `detect_frame(frame_bytes: Vec<u8>, width: u32, height: u32, query: String, threshold: f32) -> Vec<Detection>`.

## 5. UX & Algorithmic Design

- **Non-blocking Pipeline:** Drop incoming camera frames while inference is busy to prevent queue backlog and UI lag.
- **Coordinate Mapping:** Transform normalized bounding boxes using CameraX `rotationDegrees` and aspect-ratio fill before drawing on `Canvas`.
- **Anti-jitter Auto-Zoom:**
  - **Lock-on:** Require `score >= 0.45` for `>= 3` consecutive frames.
  - **Hysteresis & Cooldown:** Update zoom only when target center/area changes beyond a deadband threshold, with a `600–1000 ms` cooldown.
  - **Clamp & Reset:** Clamp `zoomRatio` within `[1.0, 2.5]`; reset smoothly to `1.0x` after `N` missed frames.
- **Status Feedback:** Show a clear inline banner when Camera permission is denied, `.onnx` model is missing, or Mock mode is active.

## 6. Workspace Layout & Phased Delivery

- **Directories:** `rust_core/`, `android_app/`, `models/`, `AGENTS.md`, `README.md`.
- **Step 1:** Scaffold workspace and create `AGENTS.md` with build/NDK conventions.
- **Step 2:** Build `rust_core/` + `src/bin/test_cli.rs` (including mock mode) and verify on PC.
- **Step 3:** Configure `cargo-ndk` (`arm64-v8a`) and generate Kotlin bindings.
- **Step 4:** Build Compose UI + CameraX + Overlay `Canvas` + `AutoZoomController`.

## 7. Roadmap (Post-MVP)

- **Phase 2:** Add CLIP/SigLIP or lightweight VLM verification for rich natural-language descriptions (color, state, spatial context).
- **Phase 3:** Add ByteTrack/Kalman smoothing, INT8 quantization, and NNAPI/Vulkan delegate tuning.
