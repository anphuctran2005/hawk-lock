//! Phase 2 semantic verifier powered by MobileCLIP2-S0 INT8 ONNX (`clip_image.onnx` + `clip_text.onnx`)
//! and pure-Rust BPE tokenization (`tokenizers` with `fancy-regex`).
//!
//! Stage 1 (YOLOv8n) proposes candidate bounding boxes; Stage 2 (ClipVerifier) crops each candidate,
//! computes L2-normalized 512-dim image embeddings, and re-ranks them against the cached query
//! text embedding via contrastive cosine similarity.

use std::path::Path;

use image::{imageops::FilterType, RgbImage};
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;
use tokenizers::Tokenizer;

use crate::engine::build_optimized_session;
use crate::preprocess::{detect_pixel_format, PixelFormat};
use crate::Detection;

/// Verified input resolution for `MobileCLIP2-S0`.
pub const CLIP_IMAGE_SIZE: u32 = 256;

/// Verified context length for OpenAI CLIP / MobileCLIP2 BPE tokenizer.
pub const CLIP_CONTEXT_LENGTH: usize = 77;

/// OpenAI CLIP End-Of-Text token ID (`<|endoftext|>`).
const CLIP_EOT_TOKEN_ID: i64 = 49407;

/// Maximum number of Stage 1 proposals verified per frame to keep mobile latency bounded.
const CLIP_MAX_PROPOSALS: usize = 3;

/// Logit temperature scaling for contrastive `(pos_sim - neg_sim)` scoring.
const CONTRASTIVE_LOGIT_SCALE: f32 = 20.0;

/// Minimum raw cosine similarity floor to prevent unrelated queries from scoring high.
const MIN_RAW_COSINE_SIM: f32 = 0.16;

/// Contrastive generic baseline prompt used to calibrate raw CLIP cosine scores into `0.0..=1.0`.
const NEGATIVE_BASELINE_PROMPT: &str = "a photo of a random background object";

pub struct ClipVerifier {
    image_session: Session,
    text_session: Session,
    tokenizer: Tokenizer,
    cached_query: Option<String>,
    cached_pos_emb: Vec<f32>,
    cached_neg_emb: Vec<f32>,
}

impl ClipVerifier {
    /// Attempts to load `clip_image.onnx`, `clip_text.onnx`, and `clip_tokenizer.json`
    /// from `models_dir`. Returns `None` without panicking if any file is absent or invalid.
    pub fn try_load(env: &Environment, models_dir: &Path) -> Option<Self> {
        let img_path = models_dir.join("clip_image.onnx");
        let txt_path = models_dir.join("clip_text.onnx");
        let tok_path = models_dir.join("clip_tokenizer.json");

        if !img_path.is_file() || !txt_path.is_file() || !tok_path.is_file() {
            return None;
        }

        let tokenizer = match Tokenizer::from_file(&tok_path) {
            Ok(t) => t,
            Err(err) => {
                eprintln!(
                    "[hawk_lock_core] Failed to load CLIP tokenizer '{}': {}",
                    tok_path.display(),
                    err
                );
                return None;
            }
        };

        let image_session = match build_optimized_session(env, &img_path) {
            Ok(s) => s,
            Err(err) => {
                eprintln!(
                    "[hawk_lock_core] Failed to load CLIP image encoder '{}': {}",
                    img_path.display(),
                    err
                );
                return None;
            }
        };

        let text_session = match build_optimized_session(env, &txt_path) {
            Ok(s) => s,
            Err(err) => {
                eprintln!(
                    "[hawk_lock_core] Failed to load CLIP text encoder '{}': {}",
                    txt_path.display(),
                    err
                );
                return None;
            }
        };

        eprintln!(
            "[hawk_lock_core] Loaded Phase 2 MobileCLIP2 verifier from '{}'.",
            models_dir.display()
        );

        Some(Self {
            image_session,
            text_session,
            tokenizer,
            cached_query: None,
            cached_pos_emb: Vec::new(),
            cached_neg_emb: Vec::new(),
        })
    }

    /// Re-ranks and filters Stage 1 proposals using CLIP semantic similarity to `english_query`,
    /// preserving `display_label` (e.g. original Vietnamese text) on returned detections.
    pub fn verify_and_rerank(
        &mut self,
        frame_bytes: &[u8],
        width: u32,
        height: u32,
        english_query: &str,
        display_label: &str,
        mut proposals: Vec<Detection>,
        threshold: f32,
    ) -> Result<Vec<Detection>, String> {
        if proposals.is_empty() {
            return Ok(Vec::new());
        }

        self.ensure_query_embeddings(english_query)?;

        proposals.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        proposals.truncate(CLIP_MAX_PROPOSALS);

        let mut verified = Vec::with_capacity(proposals.len());

        for prop in proposals {
            let crop_tensor = crop_and_preprocess(frame_bytes, width, height, &prop, CLIP_IMAGE_SIZE)?;
            let img_emb = self.encode_image_tensor(crop_tensor)?;

            let pos_sim = dot_product(&img_emb, &self.cached_pos_emb);
            let neg_sim = dot_product(&img_emb, &self.cached_neg_emb);

            let clip_prob = contrastive_score(pos_sim, neg_sim);
            if std::env::var_os("HAWK_DEBUG_CLIP").is_some() {
                eprintln!(
                    "[clip_debug] prop={} yolo={:.3} pos_sim={:.4} neg_sim={:.4} clip_prob={:.3}",
                    prop.label, prop.score, pos_sim, neg_sim, clip_prob
                );
            }
            if clip_prob < 0.38 {
                continue;
            }

            let combined_score = (prop.score * 0.25 + clip_prob * 0.75).clamp(0.0, 1.0);
            if combined_score >= threshold {
                verified.push(Detection {
                    label: display_label.to_string(),
                    score: combined_score,
                    x1: prop.x1,
                    y1: prop.y1,
                    x2: prop.x2,
                    y2: prop.y2,
                });
            }
        }

        verified.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        Ok(verified)
    }

    fn ensure_query_embeddings(&mut self, query: &str) -> Result<(), String> {
        if self.cached_query.as_deref() == Some(query) && !self.cached_pos_emb.is_empty() {
            return Ok(());
        }

        let pos_prompt = format!("a photo of {query}");
        let pos_emb = self.encode_text(&pos_prompt)?;

        if self.cached_neg_emb.is_empty() {
            self.cached_neg_emb = self.encode_text(NEGATIVE_BASELINE_PROMPT)?;
        }

        self.cached_pos_emb = pos_emb;
        self.cached_query = Some(query.to_string());
        Ok(())
    }

    fn encode_text(&mut self, text: &str) -> Result<Vec<f32>, String> {
        let ids = self.tokenize_open_clip(text)?;
        let input_tensor = Tensor::from_array(([1usize, CLIP_CONTEXT_LENGTH], ids))
            .map_err(|e| format!("failed to construct CLIP text tensor: {e}"))?;

        let outputs = self
            .text_session
            .run(ort::inputs!["input_ids" => input_tensor])
            .map_err(|e| format!("CLIP text inference failed: {e}"))?;

        let (_, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("failed to extract CLIP text embedding: {e}"))?;

        Ok(l2_normalize(data))
    }

    fn encode_image_tensor(&mut self, nchw: Vec<f32>) -> Result<Vec<f32>, String> {
        let size = CLIP_IMAGE_SIZE as usize;
        let input_tensor = Tensor::from_array(([1usize, 3, size, size], nchw))
            .map_err(|e| format!("failed to construct CLIP image tensor: {e}"))?;

        let outputs = self
            .image_session
            .run(ort::inputs!["pixel_values" => input_tensor])
            .map_err(|e| format!("CLIP image inference failed: {e}"))?;

        let (_, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("failed to extract CLIP image embedding: {e}"))?;

        Ok(l2_normalize(data))
    }

    /// Encodes `text` to `[77]` int64 token IDs padded with `0` after EOT (`49407`),
    /// matching `open_clip.get_tokenizer("MobileCLIP2-S0")`.
    fn tokenize_open_clip(&self, text: &str) -> Result<Vec<i64>, String> {
        let encoding = self
            .tokenizer
            .encode(text, true)
            .map_err(|e| format!("CLIP tokenize failed: {e}"))?;

        let mut ids = vec![0i64; CLIP_CONTEXT_LENGTH];
        let raw_ids = encoding.get_ids();
        let copy_len = raw_ids.len().min(CLIP_CONTEXT_LENGTH);

        for i in 0..copy_len {
            let id = raw_ids[i] as i64;
            ids[i] = id;
            if id == CLIP_EOT_TOKEN_ID {
                break;
            }
        }

        // Ensure EOT token is present at the end if the prompt was truncated.
        if !ids.contains(&CLIP_EOT_TOKEN_ID) {
            ids[CLIP_CONTEXT_LENGTH - 1] = CLIP_EOT_TOKEN_ID;
        }

        Ok(ids)
    }
}

/// Crops a normalized `Detection` region (with 8% context margin) from an RGB8/RGBA8 frame,
/// resizes to `target_size x target_size`, and converts to NCHW float32 in `0.0..=1.0`.
pub fn crop_and_preprocess(
    frame_bytes: &[u8],
    width: u32,
    height: u32,
    det: &Detection,
    target_size: u32,
) -> Result<Vec<f32>, String> {
    let pixel_format = detect_pixel_format(frame_bytes.len(), width, height)
        .ok_or_else(|| "invalid frame buffer for CLIP crop".to_string())?;
    let channels = match pixel_format {
        PixelFormat::Rgb8 => 3usize,
        PixelFormat::Rgba8 => 4usize,
    };

    let bw = (det.x2 - det.x1).max(0.01);
    let bh = (det.y2 - det.y1).max(0.01);
    let margin_x = bw * 0.08;
    let margin_y = bh * 0.08;

    let x1 = (((det.x1 - margin_x).clamp(0.0, 1.0) * width as f32).floor() as u32)
        .min(width.saturating_sub(1));
    let y1 = (((det.y1 - margin_y).clamp(0.0, 1.0) * height as f32).floor() as u32)
        .min(height.saturating_sub(1));
    let x2 = (((det.x2 + margin_x).clamp(0.0, 1.0) * width as f32).ceil() as u32)
        .clamp(x1 + 1, width);
    let y2 = (((det.y2 + margin_y).clamp(0.0, 1.0) * height as f32).ceil() as u32)
        .clamp(y1 + 1, height);

    let crop_w = x2 - x1;
    let crop_h = y2 - y1;
    let mut crop_rgb = Vec::with_capacity((crop_w as usize) * (crop_h as usize) * 3);

    for y in y1..y2 {
        let row_offset = (y as usize) * (width as usize) * channels;
        for x in x1..x2 {
            let idx = row_offset + (x as usize) * channels;
            crop_rgb.push(frame_bytes[idx]);
            crop_rgb.push(frame_bytes[idx + 1]);
            crop_rgb.push(frame_bytes[idx + 2]);
        }
    }

    let crop_img = RgbImage::from_raw(crop_w, crop_h, crop_rgb)
        .ok_or_else(|| "failed to build cropped RgbImage".to_string())?;
    let resized = image::imageops::resize(&crop_img, target_size, target_size, FilterType::Triangle);

    let side = target_size as usize;
    let plane_size = side * side;
    let mut nchw = vec![0.0_f32; 3 * plane_size];
    let inv_255 = 1.0_f32 / 255.0_f32;

    for y in 0..side {
        for x in 0..side {
            let [r, g, b] = resized.get_pixel(x as u32, y as u32).0;
            let p = y * side + x;
            nchw[p] = r as f32 * inv_255;
            nchw[plane_size + p] = g as f32 * inv_255;
            nchw[2 * plane_size + p] = b as f32 * inv_255;
        }
    }

    Ok(nchw)
}

/// Computes contrastive semantic confidence in `0.0..=1.0` from positive and negative CLIP cosines.
pub fn contrastive_score(pos_sim: f32, neg_sim: f32) -> f32 {
    let diff = (pos_sim - neg_sim) * CONTRASTIVE_LOGIT_SCALE;
    let mut prob = 1.0 / (1.0 + (-diff).exp());
    if pos_sim < MIN_RAW_COSINE_SIM {
        prob *= (pos_sim / MIN_RAW_COSINE_SIM).clamp(0.0, 1.0);
    }
    prob.clamp(0.0, 1.0)
}

pub fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn l2_normalize(v: &[f32]) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm <= 1e-8 {
        return v.to_vec();
    }
    v.iter().map(|x| x / norm).collect()
}
