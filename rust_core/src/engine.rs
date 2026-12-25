//! Thread-safe inference engine supporting ONNX Runtime (`ort`) and deterministic Mock Mode.

#[cfg(feature = "ort-dynamic")]
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

#[cfg(feature = "ort-dynamic")]
use ort::ep;
use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;

use crate::postprocess::{
    decode_yolo_output_with_labels, decode_yolo_proposals_with_labels, DEFAULT_NMS_IOU_THRESHOLD,
};
use crate::preprocess::{preprocess_frame, LetterboxMeta, MODEL_INPUT_SIZE};
use crate::query_i18n::translate_query_to_english;
use crate::tracker::BoxTracker;
use crate::verifier::ClipVerifier;
use crate::Detection;

/// Runtime mode of the detection engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineMode {
    OnnxWithClip,
    Onnx,
    Mock,
}

struct OnnxRuntimeState {
    _env: Environment,
    session: Session,
    input_names: Vec<String>,
    model_path: String,
    custom_labels: Option<Vec<String>>,
    verifier: Option<ClipVerifier>,
}

struct EngineState {
    mode: EngineMode,
    onnx: Option<OnnxRuntimeState>,
    tracker: BoxTracker,
    last_init_error: String,
}

impl Default for EngineState {
    fn default() -> Self {
        Self {
            mode: EngineMode::Mock,
            onnx: None,
            tracker: BoxTracker::default(),
            last_init_error: String::new(),
        }
    }
}

static ENGINE: OnceLock<Mutex<EngineState>> = OnceLock::new();

fn engine_lock() -> &'static Mutex<EngineState> {
    ENGINE.get_or_init(|| Mutex::new(EngineState::default()))
}

/// Builds an ONNX Runtime session using a 3-tier safe fallback chain:
/// 1. Level3 + bounded threads + XNNPACK (Android `ort-dynamic` only)
/// 2. Level3 + bounded threads (CPU)
/// 3. Default `Session::builder(env)?.commit_from_file(model_path)`
///
/// Guarantees optional delegates like XNNPACK can never cause `init_model` to drop into Mock Mode.
pub fn build_optimized_session(env: &Environment, model_path: &Path) -> Result<Session, String> {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(2, 4))
        .unwrap_or(4);

    #[cfg(feature = "ort-dynamic")]
    {
        let nz_threads = NonZeroUsize::new(threads).unwrap_or(NonZeroUsize::MIN);
        let xnnpack_attempt: Result<Session, String> = (|| {
            let mut b = Session::builder(env)
                .map_err(|e| e.to_string())?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| e.to_string())?
                .with_intra_op_spinning(false)
                .map_err(|e| e.to_string())?
                .with_intra_threads(threads)
                .map_err(|e| e.to_string())?
                .with_execution_providers([
                    ep::XNNPACK::default()
                        .with_intra_op_num_threads(nz_threads)
                        .build(),
                    ep::CPU::default().build(),
                ])
                .map_err(|e| e.to_string())?;
            b.commit_from_file(model_path).map_err(|e| e.to_string())
        })();

        match xnnpack_attempt {
            Ok(session) => return Ok(session),
            Err(err) => {
                eprintln!(
                    "[hawk_lock_core] XNNPACK session init failed for '{}' ({}); retrying CPU Level3.",
                    model_path.display(),
                    err
                );
            }
        }
    }

    let cpu_opt_attempt: Result<Session, String> = (|| {
        let mut b = Session::builder(env)
            .map_err(|e| e.to_string())?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| e.to_string())?
            .with_intra_op_spinning(false)
            .map_err(|e| e.to_string())?
            .with_intra_threads(threads)
            .map_err(|e| e.to_string())?;
        b.commit_from_file(model_path).map_err(|e| e.to_string())
    })();

    match cpu_opt_attempt {
        Ok(session) => Ok(session),
        Err(err) => {
            eprintln!(
                "[hawk_lock_core] Optimized CPU session init failed for '{}' ({}); retrying default session.",
                model_path.display(),
                err
            );
            Session::builder(env)
                .map_err(|e| e.to_string())?
                .commit_from_file(model_path)
                .map_err(|e| e.to_string())
        }
    }
}

/// Returns the last initialization error message (empty when model loaded cleanly).
pub fn last_init_error() -> String {
    match engine_lock().lock() {
        Ok(guard) => guard.last_init_error.clone(),
        Err(_) => "engine mutex poisoned".to_string(),
    }
}

/// Clears all temporal tracks (call when stopping a scan or switching targets).
pub fn reset_tracker() {
    if let Ok(mut guard) = engine_lock().lock() {
        guard.tracker.reset();
    }
}

/// Returns whether the engine currently has a live ONNX session loaded.
pub fn current_mode() -> EngineMode {
    match engine_lock().lock() {
        Ok(guard) => guard.mode,
        Err(_) => EngineMode::Mock,
    }
}

/// Loads an ONNX model from `model_path`.
/// Never panics: missing files or incompatible models cleanly switch the engine to `EngineMode::Mock`.
pub fn init_model(model_path: &str) -> bool {
    let trimmed = model_path.trim();
    if trimmed.is_empty() || !Path::new(trimmed).is_file() {
        let msg = format!("Model file not found at '{}'", trimmed);
        eprintln!("[hawk_lock_core] {}; switching to deterministic Mock Mode.", msg);
        set_mock_mode(msg);
        return false;
    }

    let session_result: Result<(Environment, Session), String> = (|| {
        #[cfg(feature = "ort-dynamic")]
        let env = ort::init_from("libonnxruntime.so")
            .map_err(|e| format!("failed to load libonnxruntime.so: {e}"))?
            .build()
            .map_err(|e| e.to_string())?;

        #[cfg(not(feature = "ort-dynamic"))]
        let env = ort::init().build().map_err(|e| e.to_string())?;

        let session = build_optimized_session(&env, Path::new(trimmed))?;
        Ok((env, session))
    })();
    match session_result {
        Ok((env, session)) => {
            let input_names: Vec<String> = session
                .inputs()
                .iter()
                .map(|input| input.name().to_string())
                .collect();

            eprintln!(
                "[hawk_lock_core] Loaded ONNX model '{}' (inputs={:?}, outputs={}).",
                trimmed,
                input_names,
                session.outputs().len()
            );

            let parent_dir = Path::new(trimmed).parent();
            let custom_labels = parent_dir.and_then(load_oiv7_labels);
            let verifier = parent_dir.and_then(|dir| ClipVerifier::try_load(&env, dir));
            let mode = if verifier.is_some() {
                EngineMode::OnnxWithClip
            } else {
                EngineMode::Onnx
            };

            if let Ok(mut guard) = engine_lock().lock() {
                guard.mode = mode;
                guard.onnx = Some(OnnxRuntimeState {
                    _env: env,
                    session,
                    input_names,
                    model_path: trimmed.to_string(),
                    custom_labels,
                    verifier,
                });
                guard.last_init_error.clear();
                return true;
            }
            false
        }
        Err(err) => {
            let msg = format!("Failed to load ONNX '{}': {}", trimmed, err);
            eprintln!("[hawk_lock_core] {}. Falling back to Mock Mode.", msg);
            set_mock_mode(msg);
            false
        }
    }
}

fn set_mock_mode(reason: String) {
    if let Ok(mut guard) = engine_lock().lock() {
        guard.mode = EngineMode::Mock;
        guard.onnx = None;
        guard.tracker.reset();
        guard.last_init_error = reason;
    }
}

/// Runs preprocessing + inference (or deterministic Mock Mode) + NMS post-processing.
/// Never panics on invalid frame buffers, empty queries, or runtime errors.
pub fn detect_frame(
    frame_bytes: &[u8],
    width: u32,
    height: u32,
    query: &str,
    threshold: f32,
) -> Vec<Detection> {
    let clean_query = query.trim();
    if clean_query.is_empty() {
        return Vec::new();
    }

    let preprocessed = match preprocess_frame(frame_bytes, width, height, MODEL_INPUT_SIZE) {
        Ok(p) => p,
        Err(err) => {
            eprintln!("[hawk_lock_core] Preprocessing skipped: {}", err);
            return Vec::new();
        }
    };

    let Ok(mut guard) = engine_lock().lock() else {
        return Vec::new();
    };

    if guard.mode == EngineMode::Onnx || guard.mode == EngineMode::OnnxWithClip {
        let raw_detections = if let Some(onnx_state) = guard.onnx.as_mut() {
            match run_onnx_inference(
                onnx_state,
                frame_bytes,
                width,
                height,
                preprocessed.tensor.as_slice().unwrap_or(&[]),
                &preprocessed.meta,
                clean_query,
                threshold,
            ) {
                Ok(detections) => detections,
                Err(err) => {
                    eprintln!(
                        "[hawk_lock_core] ONNX inference error for '{}': {}. Returning empty.",
                        onnx_state.model_path, err
                    );
                    Vec::new()
                }
            }
        } else {
            Vec::new()
        };

        return guard
            .tracker
            .update(clean_query, raw_detections, threshold);
    }

    run_mock_detection(frame_bytes, width, height, clean_query, threshold)
}

fn run_onnx_inference(
    onnx_state: &mut OnnxRuntimeState,
    frame_bytes: &[u8],
    width: u32,
    height: u32,
    tensor_slice: &[f32],
    meta: &LetterboxMeta,
    query: &str,
    threshold: f32,
) -> Result<Vec<Detection>, String> {
    if onnx_state.input_names.len() != 1 {
        return Err(format!(
            "model expects {} inputs ({:?}); single-image ONNX inference requires 1 image input (multi-input YOLO-World text-embedding models need paired text encoder wiring)",
            onnx_state.input_names.len(),
            onnx_state.input_names
        ));
    }

    let size = meta.input_size as usize;
    let input_tensor = Tensor::from_array(([1usize, 3, size, size], tensor_slice.to_vec()))
        .map_err(|e| format!("failed to construct input tensor: {e}"))?;

    let input_name = onnx_state.input_names[0].clone();
    let outputs = onnx_state
        .session
        .run(ort::inputs![input_name.as_str() => input_tensor])
        .map_err(|e| format!("session.run failed: {e}"))?;

    if outputs.len() == 0 {
        return Ok(Vec::new());
    }

    let (shape, data) = outputs[0]
        .try_extract_tensor::<f32>()
        .map_err(|e| format!("failed to extract f32 output tensor: {e}"))?;

    let dims: Vec<usize> = shape.iter().map(|&d| d.max(0) as usize).collect();

    let translated_query = translate_query_to_english(query);
    let q_lower = translated_query.trim().to_ascii_lowercase();
    let bypass_clip = q_lower == "all" || q_lower == "*";
    let labels_ref = onnx_state.custom_labels.as_deref();

    if !bypass_clip {
        if let Some(verifier) = onnx_state.verifier.as_mut() {
            // Lower Stage 1 proposal floor (0.15) so partially occluded objects still reach CLIP verification.
            let proposal_floor = threshold.min(0.15);
            let proposals = decode_yolo_proposals_with_labels(
                data,
                &dims,
                meta,
                &translated_query,
                labels_ref,
                proposal_floor,
                DEFAULT_NMS_IOU_THRESHOLD,
            );
            return verifier.verify_and_rerank(
                frame_bytes,
                width,
                height,
                &translated_query,
                query,
                proposals,
                threshold,
            );
        }
    }

    Ok(decode_yolo_output_with_labels(
        data,
        &dims,
        meta,
        &translated_query,
        labels_ref,
        threshold,
        DEFAULT_NMS_IOU_THRESHOLD,
    ))
}

fn load_oiv7_labels(dir: &Path) -> Option<Vec<String>> {
    let path = dir.join("oiv7_labels.txt");
    let content = std::fs::read_to_string(&path).ok()?;
    let labels: Vec<String> = content
        .lines()
        .map(|l| l.trim().to_ascii_lowercase())
        .filter(|l| !l.is_empty())
        .collect();
    if labels.is_empty() {
        None
    } else {
        eprintln!(
            "[hawk_lock_core] Loaded {} custom detector labels from '{}'.",
            labels.len(),
            path.display()
        );
        Some(labels)
    }
}

/// Deterministic mock detector used when no `.onnx` file is loaded.
///
/// Produces repeatable bounding boxes derived from FNV-1a hash of `(query, width, height, sampled_pixels)`
/// so PC CLI tests and Android AutoZoom lock-on behavior can be verified predictably.
pub fn run_mock_detection(
    frame_bytes: &[u8],
    width: u32,
    height: u32,
    query: &str,
    threshold: f32,
) -> Vec<Detection> {
    let mut hash: u64 = 0xcbf29ce484222325;
    let fnv_prime: u64 = 0x100000001b3;

    let mut mix = |byte: u8| {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(fnv_prime);
    };

    for b in query.to_ascii_lowercase().as_bytes() {
        mix(*b);
    }
    for b in width.to_le_bytes() {
        mix(b);
    }
    for b in height.to_le_bytes() {
        mix(b);
    }

    // Sample up to 64 evenly spaced bytes so box reacts subtly to image content
    // while staying fast and deterministic.
    if !frame_bytes.is_empty() {
        let step = (frame_bytes.len() / 64).max(1);
        for &b in frame_bytes.iter().step_by(step).take(64) {
            mix(b);
        }
    }

    // Map hash bits into normalized center/size and confidence score.
    let cx = 0.25 + ((hash & 0xFF) as f32 / 255.0) * 0.50; // 0.25..0.75
    let cy = 0.25 + (((hash >> 8) & 0xFF) as f32 / 255.0) * 0.50; // 0.25..0.75
    let bw = 0.20 + (((hash >> 16) & 0xFF) as f32 / 255.0) * 0.24; // 0.20..0.44
    let bh = 0.20 + (((hash >> 24) & 0xFF) as f32 / 255.0) * 0.24; // 0.20..0.44
    let score = 0.58 + (((hash >> 32) & 0xFF) as f32 / 255.0) * 0.34; // 0.58..0.92

    let primary = Detection {
        label: query.to_string(),
        score,
        x1: (cx - bw * 0.5).clamp(0.02, 0.96),
        y1: (cy - bh * 0.5).clamp(0.02, 0.96),
        x2: (cx + bw * 0.5).clamp(0.04, 0.98),
        y2: (cy + bh * 0.5).clamp(0.04, 0.98),
    };

    crate::postprocess::filter_and_nms(vec![primary], threshold, DEFAULT_NMS_IOU_THRESHOLD)
}
