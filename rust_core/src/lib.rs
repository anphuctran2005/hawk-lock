//! HawkLock Rust Core (Step 1 scaffold).
//!
//! Owns image preprocessing, ONNX Runtime inference, post-processing,
//! and deterministic mock fallback. Actual implementation lands in Step 2.

/// Normalized bounding-box detection returned across the Rust/Kotlin boundary.
/// Coordinates are normalized to `0.0..=1.0` relative to the input frame.
#[derive(Debug, Clone, PartialEq)]
pub struct Detection {
    pub label: String,
    pub score: f32,
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

/// Initializes the ONNX inference session from `model_path`.
/// Returns `true` when an ONNX model is loaded, or `false` when running in mock fallback mode.
pub fn init_model(_model_path: String) -> bool {
    // Step 2: Load ONNX session via `ort` or fall back to deterministic mock mode.
    false
}

/// Runs object detection on raw RGB/RGBA/YUV frame bytes for a text `query`.
/// Filters detections below `threshold` (`0.0..=1.0`).
pub fn detect_frame(
    _frame_bytes: Vec<u8>,
    _width: u32,
    _height: u32,
    _query: String,
    _threshold: f32,
) -> Vec<Detection> {
    // Step 2: Implement letterbox preprocessing, ONNX inference, NMS, and mock mode.
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scaffold_api_compiles_and_does_not_panic() {
        assert!(!init_model("models/missing.onnx".to_string()));
        let detections = detect_frame(Vec::new(), 640, 480, "cat".to_string(), 0.45);
        assert!(detections.is_empty());
    }
}
