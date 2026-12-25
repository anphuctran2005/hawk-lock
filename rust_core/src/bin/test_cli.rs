//! PC CLI tester for `hawk_lock_core` (Step 1 scaffold).
//!
//! Full image loading, query parsing, and formatted output will be implemented in Step 2.

use hawk_lock_core::{detect_frame, init_model};

fn main() {
    let loaded = init_model("models/yolo_world.onnx".to_string());
    let detections = detect_frame(Vec::new(), 0, 0, "object".to_string(), 0.45);
    println!(
        "HawkLock test_cli scaffold ready (model_loaded={}, detections={})",
        loaded,
        detections.len()
    );
}
