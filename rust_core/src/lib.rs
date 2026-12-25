//! HawkLock Rust Core (Step 2).
//!
//! Owns image preprocessing, ONNX Runtime inference (`ort`), NMS post-processing,
//! and deterministic Mock Mode fallback.

pub mod engine;
pub mod postprocess;
pub mod preprocess;
pub mod query_i18n;
pub mod tracker;
pub mod verifier;

uniffi::setup_scaffolding!();

/// Normalized bounding-box detection returned across the Rust/Kotlin boundary.
/// Coordinates are normalized to `0.0..=1.0` relative to the input frame.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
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
#[uniffi::export]
pub fn init_model(model_path: String) -> bool {
    engine::init_model(&model_path)
}

/// Returns `true` when Phase 2 MobileCLIP semantic verifier is active alongside the YOLO detector.
#[uniffi::export]
pub fn is_clip_verifier_ready() -> bool {
    engine::current_mode() == engine::EngineMode::OnnxWithClip
}

/// Clears all temporal tracking state (call when stopping a scan or changing target).
#[uniffi::export]
pub fn reset_tracker() {
    engine::reset_tracker();
}

/// Returns the last model initialization error reason (empty string if loaded cleanly).
#[uniffi::export]
pub fn last_init_error() -> String {
    engine::last_init_error()
}

/// Runs object detection on raw RGB8 or RGBA8 frame bytes for a text `query`.
/// Filters detections below `threshold` (`0.0..=1.0`).
#[uniffi::export]
pub fn detect_frame(
    frame_bytes: Vec<u8>,
    width: u32,
    height: u32,
    query: String,
    threshold: f32,
) -> Vec<Detection> {
    engine::detect_frame(&frame_bytes, width, height, &query, threshold)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::postprocess::{compute_iou, decode_yolo_output, filter_and_nms};
    use crate::preprocess::{preprocess_frame, PixelFormat, MODEL_INPUT_SIZE};

    #[test]
    fn missing_model_falls_back_to_mock_without_panic() {
        assert!(!init_model("models/does_not_exist.onnx".to_string()));
        assert_eq!(engine::current_mode(), engine::EngineMode::Mock);

        let frame = vec![128u8; 64 * 48 * 3];
        let dets = detect_frame(frame.clone(), 64, 48, "red mug".to_string(), 0.45);
        assert_eq!(dets.len(), 1);

        let d = &dets[0];
        assert_eq!(d.label, "red mug");
        assert!(d.score >= 0.45 && d.score <= 1.0);
        assert!(d.x1 >= 0.0 && d.x1 < d.x2 && d.x2 <= 1.0);
        assert!(d.y1 >= 0.0 && d.y1 < d.y2 && d.y2 <= 1.0);

        // Deterministic: identical input produces identical output.
        let dets_repeat = detect_frame(frame, 64, 48, "red mug".to_string(), 0.45);
        assert_eq!(dets, dets_repeat);
    }

    #[test]
    fn invalid_buffer_or_empty_query_returns_empty_safely() {
        let _ = init_model("".to_string());
        assert!(detect_frame(vec![0u8; 10], 64, 48, "cat".to_string(), 0.3).is_empty());
        assert!(detect_frame(vec![0u8; 64 * 48 * 3], 64, 48, "   ".to_string(), 0.3).is_empty());
        assert!(detect_frame(Vec::new(), 0, 0, "cat".to_string(), 0.3).is_empty());
    }

    #[test]
    fn preprocess_supports_rgb_and_rgba_and_unletterbox_roundtrip() {
        // 1280x640 landscape image -> scale = 0.5 -> resized 640x320 -> pad_x = 0, pad_y = 160
        let rgba = vec![255u8; 128 * 64 * 4];
        let pre = preprocess_frame(&rgba, 128, 64, MODEL_INPUT_SIZE).expect("rgba preprocess");
        assert_eq!(pre.pixel_format, PixelFormat::Rgba8);
        assert_eq!(pre.tensor.shape(), &[1, 3, 640, 640]);
        assert!((pre.meta.scale - 5.0).abs() < 1e-4);
        assert!((pre.meta.pad_x - 0.0).abs() < 1e-4);
        assert!((pre.meta.pad_y - 160.0).abs() < 1e-4);

        // Box covering the entire active image area in 640x640 canvas should map to [0, 0, 1, 1].
        let norm = pre.meta.unletterbox_to_normalized(0.0, 160.0, 640.0, 480.0);
        assert!((norm[0] - 0.0).abs() < 1e-4);
        assert!((norm[1] - 0.0).abs() < 1e-4);
        assert!((norm[2] - 1.0).abs() < 1e-4);
        assert!((norm[3] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn nms_suppresses_overlapping_lower_score_boxes() {
        let high = Detection {
            label: "dog".to_string(),
            score: 0.90,
            x1: 0.2,
            y1: 0.2,
            x2: 0.6,
            y2: 0.6,
        };
        let overlapping = Detection {
            label: "dog".to_string(),
            score: 0.75,
            x1: 0.22,
            y1: 0.22,
            x2: 0.62,
            y2: 0.62,
        };
        let separate = Detection {
            label: "dog".to_string(),
            score: 0.60,
            x1: 0.7,
            y1: 0.7,
            x2: 0.9,
            y2: 0.9,
        };

        assert!(compute_iou(&high, &overlapping) > 0.7);
        let kept = filter_and_nms(vec![overlapping, separate.clone(), high.clone()], 0.45, 0.45);
        assert_eq!(kept.len(), 2);
        assert_eq!(kept[0], high);
        assert_eq!(kept[1], separate);
    }

    #[test]
    fn decode_yolo_channels_first_tensor() {
        let pre = preprocess_frame(&vec![0u8; 640 * 640 * 3], 640, 640, 640).unwrap();
        // Shape [1, 5, 2]: 4 box coords + 1 class score across 2 anchors.
        // Anchor 0: cx=320, cy=320, w=160, h=160, score=0.85 -> [0.375, 0.375, 0.625, 0.625]
        // Anchor 1: score=0.20 (below threshold)
        let data = vec![
            320.0, 100.0, // cx
            320.0, 100.0, // cy
            160.0, 50.0, // w
            160.0, 50.0, // h
            0.85, 0.20, // class 0 score
        ];

        let dets = decode_yolo_output(&data, &[1, 5, 2], &pre.meta, "bottle", 0.45, 0.45);
        assert_eq!(dets.len(), 1);
        assert!((dets[0].x1 - 0.375).abs() < 1e-4);
        assert!((dets[0].y1 - 0.375).abs() < 1e-4);
        assert!((dets[0].x2 - 0.625).abs() < 1e-4);
        assert!((dets[0].y2 - 0.625).abs() < 1e-4);
    }

    #[test]
    fn decode_coco_80_class_filters_by_query_and_synonyms() {
        use crate::postprocess::query_matches_class;

        assert!(query_matches_class("black cat", "cat"));
        assert!(query_matches_class("red mug", "cup"));
        assert!(query_matches_class("all", "bus"));
        assert!(!query_matches_class("black cat", "person"));

        let pre = preprocess_frame(&vec![0u8; 640 * 640 * 3], 640, 640, 640).unwrap();
        // Shape [1, 84, 2]: Anchor 0 = person (class 0, score 0.91), Anchor 1 = cat (class 15, score 0.82)
        let mut data = vec![0.0_f32; 84 * 2];
        // Anchor 0 coords
        data[0 * 2 + 0] = 160.0;
        data[1 * 2 + 0] = 160.0;
        data[2 * 2 + 0] = 100.0;
        data[3 * 2 + 0] = 200.0;
        data[(4 + 0) * 2 + 0] = 0.91;
        // Anchor 1 coords
        data[0 * 2 + 1] = 480.0;
        data[1 * 2 + 1] = 400.0;
        data[2 * 2 + 1] = 120.0;
        data[3 * 2 + 1] = 120.0;
        data[(4 + 15) * 2 + 1] = 0.82;

        let cat_only = decode_yolo_output(&data, &[1, 84, 2], &pre.meta, "black cat", 0.45, 0.45);
        assert_eq!(cat_only.len(), 1);
        assert_eq!(cat_only[0].label, "cat");

        let all_dets = decode_yolo_output(&data, &[1, 84, 2], &pre.meta, "all", 0.45, 0.45);
        assert_eq!(all_dets.len(), 2);
    }

    #[test]
    fn clip_crop_and_contrastive_scoring_behave_as_expected() {
        use crate::verifier::{contrastive_score, crop_and_preprocess, CLIP_IMAGE_SIZE};

        // Positive cosine clearly above negative baseline should score > 0.70.
        assert!(contrastive_score(0.32, 0.22) > 0.80);
        // Unrelated query with very low raw cosine should be suppressed.
        assert!(contrastive_score(0.08, 0.05) < 0.40);
        // Negative higher than positive should score < 0.30.
        assert!(contrastive_score(0.20, 0.28) < 0.30);

        let rgba = vec![200u8; 64 * 48 * 4];
        let det = Detection {
            label: "cup".to_string(),
            score: 0.85,
            x1: 0.2,
            y1: 0.2,
            x2: 0.6,
            y2: 0.7,
        };
        let nchw = crop_and_preprocess(&rgba, 64, 48, &det, CLIP_IMAGE_SIZE).expect("crop ok");
        assert_eq!(nchw.len(), 3 * (CLIP_IMAGE_SIZE as usize) * (CLIP_IMAGE_SIZE as usize));
        assert!(nchw.iter().all(|&v| (0.0..=1.0).contains(&v)));
    }

    #[test]
    fn tracker_smooths_jitter_coasts_brief_dropouts_and_resets_on_query_change() {
        use crate::tracker::BoxTracker;

        let mut tracker = BoxTracker::default();
        let d1 = Detection {
            label: "cup".to_string(),
            score: 0.90,
            x1: 0.20,
            y1: 0.20,
            x2: 0.40,
            y2: 0.40,
        };
        let out1 = tracker.update("cup", vec![d1.clone()], 0.45);
        assert_eq!(out1.len(), 1);

        // Small jitter in frame 2 should be smoothed between d1 (0.20) and d2 (0.26).
        let d2 = Detection {
            x1: 0.26,
            x2: 0.46,
            ..d1.clone()
        };
        let out2 = tracker.update("cup", vec![d2], 0.45);
        assert_eq!(out2.len(), 1);
        assert!(out2[0].x1 > 0.20 && out2[0].x1 < 0.26);

        // Brief 1-frame dropout should coast smoothly without flickering out.
        let coast1 = tracker.update("cup", Vec::new(), 0.45);
        assert_eq!(coast1.len(), 1);
        assert!(coast1[0].score < out2[0].score);

        // Changing query immediately clears old tracks.
        let changed = tracker.update("cat", Vec::new(), 0.45);
        assert!(changed.is_empty());
    }

    #[test]
    fn vietnamese_query_translation_handles_accents_unaccented_and_colors() {
        use crate::query_i18n::translate_query_to_english;

        assert_eq!(translate_query_to_english("cái chai nước màu xanh dương"), "blue bottle");
        assert_eq!(translate_query_to_english("chai nuoc trang"), "white bottle");
        assert_eq!(translate_query_to_english("con mèo đen"), "black cat");
        assert_eq!(translate_query_to_english("tai nghe trắng"), "white headphones");
        assert_eq!(translate_query_to_english("tất cả"), "all");
        assert_eq!(translate_query_to_english("red mug"), "red mug");
    }
}
