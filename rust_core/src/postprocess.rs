//! Post-processing utilities: YOLO tensor decoding, IoU, and Greedy NMS.

use crate::preprocess::LetterboxMeta;
use crate::Detection;

/// Default IoU threshold for Non-Maximum Suppression.
pub const DEFAULT_NMS_IOU_THRESHOLD: f32 = 0.45;

/// Standard 80-class COCO label table matching Ultralytics YOLOv8/YOLO11 exports.
pub const COCO_CLASSES: [&str; 80] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
];

/// Matches a free-text user `query` (e.g. `"black cat"`, `"red mug"`, `"bus"`, `"all"`)
/// against a COCO class label.
pub fn query_matches_class(query: &str, class_name: &str) -> bool {
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() {
        return false;
    }
    if q == "*" || q == "all" {
        return true;
    }

    let cls = class_name.to_ascii_lowercase();
    if q == cls {
        return true;
    }

    // Whole-phrase or token match (e.g. "black cat" -> "cat", "school bus" -> "bus").
    let tokens: Vec<&str> = q
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty())
        .collect();

    if q.contains(&cls) || tokens.iter().any(|&t| t == cls) {
        return true;
    }

    // Match multi-word OpenImagesV7 labels (e.g. "computer mouse", "mobile phone", "coffee cup")
    // when the user's query contains the core noun token (e.g. "mouse", "phone", "cup").
    let cls_tokens: Vec<&str> = cls
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| t.len() >= 3)
        .collect();
    if cls_tokens.iter().any(|&ct| tokens.contains(&ct)) {
        return true;
    }

    // Common everyday synonyms for COCO & OpenImagesV7 classes.
    let aliases: &[&str] = match cls.as_str() {
        "person" | "man" | "woman" | "boy" | "girl" | "human face" => {
            &["person", "human", "man", "woman", "people", "guy", "girl", "child"]
        }
        "cup" | "coffee cup" | "mug" => &["cup", "mug", "coffee", "tea"],
        "cell phone" | "mobile phone" | "telephone" => &["phone", "smartphone", "mobile", "iphone"],
        "computer mouse" | "mouse" => &["mouse"],
        "computer keyboard" | "keyboard" => &["keyboard"],
        "computer monitor" | "television" | "tv" => &["tv", "television", "monitor", "screen"],
        "couch" | "sofa bed" => &["couch", "sofa"],
        "bicycle" => &["bike", "bicycle"],
        "motorcycle" => &["motorbike", "scooter", "motorcycle"],
        "backpack" => &["bag", "rucksack", "backpack"],
        "handbag" => &["bag", "purse", "handbag"],
        "dining table" | "table" | "desk" => &["table", "desk"],
        "potted plant" | "houseplant" => &["plant", "flower", "houseplant"],
        "sports ball" | "ball" => &["ball", "football", "soccer", "basketball"],
        "glasses" | "sunglasses" | "goggles" => &["glasses", "eyeglasses", "sunglasses"],
        "footwear" | "shoe" | "boot" | "sandal" => &["shoe", "shoes", "sneaker", "sandal", "boot"],
        "headphones" => &["headphone", "headphones", "earphone", "earbuds"],
        "bottle" | "wine" | "drink" => &["bottle"],
        _ => &[],
    };

    aliases.iter().any(|&alias| tokens.contains(&alias))
}

/// Computes Intersection-over-Union (IoU) for two normalized boxes `[x1, y1, x2, y2]`.
pub fn compute_iou(a: &Detection, b: &Detection) -> f32 {
    let inter_x1 = a.x1.max(b.x1);
    let inter_y1 = a.y1.max(b.y1);
    let inter_x2 = a.x2.min(b.x2);
    let inter_y2 = a.y2.min(b.y2);

    let inter_w = (inter_x2 - inter_x1).max(0.0);
    let inter_h = (inter_y2 - inter_y1).max(0.0);
    let inter_area = inter_w * inter_h;

    if inter_area <= 0.0 {
        return 0.0;
    }

    let area_a = (a.x2 - a.x1).max(0.0) * (a.y2 - a.y1).max(0.0);
    let area_b = (b.x2 - b.x1).max(0.0) * (b.y2 - b.y1).max(0.0);
    let union = area_a + area_b - inter_area;

    if union <= 0.0 {
        0.0
    } else {
        inter_area / union
    }
}

/// Filters detections by `score_threshold`, clamps boxes to `0.0..=1.0`,
/// and applies Greedy Non-Maximum Suppression sorted by descending confidence.
pub fn filter_and_nms(
    candidates: Vec<Detection>,
    score_threshold: f32,
    iou_threshold: f32,
) -> Vec<Detection> {
    let clamped_threshold = score_threshold.clamp(0.0, 1.0);
    let mut filtered: Vec<Detection> = candidates
        .into_iter()
        .filter_map(|d| {
            if !d.score.is_finite() || d.score < clamped_threshold {
                return None;
            }
            let x1 = d.x1.clamp(0.0, 1.0);
            let y1 = d.y1.clamp(0.0, 1.0);
            let x2 = d.x2.clamp(0.0, 1.0);
            let y2 = d.y2.clamp(0.0, 1.0);
            let (x1, x2) = (x1.min(x2), x1.max(x2));
            let (y1, y2) = (y1.min(y2), y1.max(y2));
            if (x2 - x1) <= 1e-4 || (y2 - y1) <= 1e-4 {
                return None;
            }
            Some(Detection {
                label: d.label,
                score: d.score.clamp(0.0, 1.0),
                x1,
                y1,
                x2,
                y2,
            })
        })
        .collect();

    filtered.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut kept: Vec<Detection> = Vec::with_capacity(filtered.len());
    for det in filtered {
        let suppressed = kept
            .iter()
            .any(|k| compute_iou(k, &det) > iou_threshold);
        if !suppressed {
            kept.push(det);
        }
    }

    kept
}

/// Decodes common YOLO / YOLO-World raw 3D output tensors into `Detection`s.
///
/// Supported shapes:
/// - `[1, 4 + C, N]` (channels-first, standard Ultralytics YOLOv8 / YOLO-World export)
/// - `[1, N, 4 + C]` (anchors-first, e.g. transposed exports)
///
/// Coordinates `[cx, cy, w, h]` are assumed in model-input pixel space (`0..input_size`),
/// or auto-scaled if they appear normalized (`<= 1.5`).
pub fn decode_yolo_output(
    data: &[f32],
    shape: &[usize],
    meta: &LetterboxMeta,
    query_label: &str,
    score_threshold: f32,
    iou_threshold: f32,
) -> Vec<Detection> {
    decode_yolo_output_with_labels(
        data,
        shape,
        meta,
        query_label,
        None,
        score_threshold,
        iou_threshold,
    )
}

/// Decodes YOLO output tensors using an optional dynamic label table (e.g. 600-class OpenImagesV7),
/// falling back to the built-in 80-class COCO table when `custom_labels` is `None` and `C == 80`.
pub fn decode_yolo_output_with_labels(
    data: &[f32],
    shape: &[usize],
    meta: &LetterboxMeta,
    query_label: &str,
    custom_labels: Option<&[String]>,
    score_threshold: f32,
    iou_threshold: f32,
) -> Vec<Detection> {
    if shape.len() != 3 || shape[0] != 1 {
        return Vec::new();
    }

    let dim1 = shape[1];
    let dim2 = shape[2];
    if dim1 < 5 && dim2 < 5 {
        return Vec::new();
    }

    // Determine layout: channels must be >= 5 (4 box coords + >= 1 class score).
    // When both dims >= 5, anchor count N (e.g. 8400) is typically larger than 4 + num_classes.
    let channels_first = if dim1 >= 5 && dim2 < 5 {
        true
    } else if dim2 >= 5 && dim1 < 5 {
        false
    } else {
        dim1 <= dim2
    };
    let (channels, num_anchors) = if channels_first {
        (dim1, dim2)
    } else {
        (dim2, dim1)
    };

    if channels < 5 || data.len() < channels * num_anchors {
        return Vec::new();
    }

    let read_val = |c: usize, a: usize| -> f32 {
        if channels_first {
            data[c * num_anchors + a]
        } else {
            data[a * channels + c]
        }
    };

    let mut candidates = Vec::new();
    let input_size = meta.input_size as f32;
    let num_classes = channels - 4;
    let active_custom = custom_labels.filter(|list| list.len() == num_classes);
    let is_coco = active_custom.is_none() && num_classes == COCO_CLASSES.len();

    for a in 0..num_anchors {
        let mut best_score = 0.0_f32;
        let mut best_class = 0usize;
        for c in 4..channels {
            let s = read_val(c, a);
            if s > best_score {
                best_score = s;
                best_class = c - 4;
            }
        }

        if best_score < score_threshold {
            continue;
        }

        let resolved_label = if let Some(labels) = active_custom {
            let class_name = labels[best_class].as_str();
            if !query_matches_class(query_label, class_name) {
                continue;
            }
            class_name.to_string()
        } else if is_coco {
            let class_name = COCO_CLASSES[best_class];
            if !query_matches_class(query_label, class_name) {
                continue;
            }
            class_name.to_string()
        } else {
            query_label.to_string()
        };

        let mut cx = read_val(0, a);
        let mut cy = read_val(1, a);
        let mut w = read_val(2, a);
        let mut h = read_val(3, a);

        // If model outputs normalized 0..1 box coords, scale to input_size before un-letterboxing.
        if cx <= 1.5 && cy <= 1.5 && w <= 1.5 && h <= 1.5 {
            cx *= input_size;
            cy *= input_size;
            w *= input_size;
            h *= input_size;
        }

        let x1 = cx - w * 0.5;
        let y1 = cy - h * 0.5;
        let x2 = cx + w * 0.5;
        let y2 = cy + h * 0.5;

        let [nx1, ny1, nx2, ny2] = meta.unletterbox_to_normalized(x1, y1, x2, y2);
        candidates.push(Detection {
            label: resolved_label,
            score: best_score,
            x1: nx1,
            y1: ny1,
            x2: nx2,
            y2: ny2,
        });
    }

    filter_and_nms(candidates, score_threshold, iou_threshold)
}

/// Decodes Stage 1 object proposals from a YOLO output tensor for Phase 2 CLIP verification.
pub fn decode_yolo_proposals(
    data: &[f32],
    shape: &[usize],
    meta: &LetterboxMeta,
    query_label: &str,
    proposal_threshold: f32,
    iou_threshold: f32,
) -> Vec<Detection> {
    decode_yolo_proposals_with_labels(
        data,
        shape,
        meta,
        query_label,
        None,
        proposal_threshold,
        iou_threshold,
    )
}

/// Dynamic-label variant of [decode_yolo_proposals].
///
/// If `query_label` references one or more known detector classes, keeps proposals from those
/// matching classes (and falls back to all proposals if none are detected so CLIP can still
/// verify partially occluded or open-vocabulary objects).
pub fn decode_yolo_proposals_with_labels(
    data: &[f32],
    shape: &[usize],
    meta: &LetterboxMeta,
    query_label: &str,
    custom_labels: Option<&[String]>,
    proposal_threshold: f32,
    iou_threshold: f32,
) -> Vec<Detection> {
    let has_known_hint = if let Some(labels) = custom_labels {
        labels.iter().any(|cls| query_matches_class(query_label, cls))
    } else {
        COCO_CLASSES
            .iter()
            .any(|&cls| query_matches_class(query_label, cls))
    };

    if has_known_hint {
        let matched = decode_yolo_output_with_labels(
            data,
            shape,
            meta,
            query_label,
            custom_labels,
            proposal_threshold,
            iou_threshold,
        );
        if !matched.is_empty() {
            return matched;
        }
    }

    decode_yolo_output_with_labels(
        data,
        shape,
        meta,
        "all",
        custom_labels,
        proposal_threshold,
        iou_threshold,
    )
}
