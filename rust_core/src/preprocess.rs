//! Image preprocessing for YOLO-World / YOLO ONNX models.
//!
//! Converts raw RGB or RGBA frame buffers into a 640x640 letterboxed NCHW tensor
//! normalized to `0.0..=1.0`, while preserving exact metadata to map predicted
//! boxes back to normalized `0.0..=1.0` coordinates on the original frame.

use image::{imageops::FilterType, Rgb, RgbImage};
use ndarray::Array4;

/// Default YOLO-World / YOLOv8 square input dimension.
pub const MODEL_INPUT_SIZE: u32 = 640;

/// Standard YOLO letterbox pad value (neutral gray).
const LETTERBOX_PAD_VALUE: u8 = 114;

/// Supported raw frame pixel layouts passed across the FFI boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    Rgb8,
    Rgba8,
}

/// Geometry metadata recorded during letterboxing so post-processing can
/// invert the padding and scaling back to original-frame normalized coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LetterboxMeta {
    pub orig_width: u32,
    pub orig_height: u32,
    pub input_size: u32,
    pub scale: f32,
    pub pad_x: f32,
    pub pad_y: f32,
}

impl LetterboxMeta {
    /// Maps a bounding box in model-input pixel space (`0..input_size`) back to
    /// normalized coordinates (`0.0..=1.0`) in the original frame.
    pub fn unletterbox_to_normalized(&self, x1: f32, y1: f32, x2: f32, y2: f32) -> [f32; 4] {
        if self.orig_width == 0 || self.orig_height == 0 || self.scale <= 0.0 {
            return [0.0, 0.0, 0.0, 0.0];
        }

        let orig_w = self.orig_width as f32;
        let orig_h = self.orig_height as f32;

        let ox1 = ((x1 - self.pad_x) / self.scale).clamp(0.0, orig_w);
        let oy1 = ((y1 - self.pad_y) / self.scale).clamp(0.0, orig_h);
        let ox2 = ((x2 - self.pad_x) / self.scale).clamp(0.0, orig_w);
        let oy2 = ((y2 - self.pad_y) / self.scale).clamp(0.0, orig_h);

        let nx1 = (ox1 / orig_w).clamp(0.0, 1.0);
        let ny1 = (oy1 / orig_h).clamp(0.0, 1.0);
        let nx2 = (ox2 / orig_w).clamp(0.0, 1.0);
        let ny2 = (oy2 / orig_h).clamp(0.0, 1.0);

        [nx1.min(nx2), ny1.min(ny2), nx1.max(nx2), ny1.max(ny2)]
    }
}

/// Result of preprocessing a single camera frame.
#[derive(Debug)]
pub struct PreprocessedFrame {
    /// NCHW float32 tensor with shape `[1, 3, input_size, input_size]`, values in `0.0..=1.0`.
    pub tensor: Array4<f32>,
    pub meta: LetterboxMeta,
    pub pixel_format: PixelFormat,
}

/// Infers whether `frame_bytes` is tightly packed RGB8 or RGBA8.
pub fn detect_pixel_format(byte_len: usize, width: u32, height: u32) -> Option<PixelFormat> {
    if width == 0 || height == 0 {
        return None;
    }
    let pixels = (width as usize).checked_mul(height as usize)?;
    if byte_len == pixels.checked_mul(3)? {
        Some(PixelFormat::Rgb8)
    } else if byte_len == pixels.checked_mul(4)? {
        Some(PixelFormat::Rgba8)
    } else {
        None
    }
}

/// Converts raw RGB8 or RGBA8 bytes into a letterboxed `[1, 3, input_size, input_size]` NCHW tensor.
/// Returns `Err` (never panics) if dimensions or buffer length are invalid.
pub fn preprocess_frame(
    frame_bytes: &[u8],
    width: u32,
    height: u32,
    input_size: u32,
) -> Result<PreprocessedFrame, String> {
    if input_size == 0 {
        return Err("input_size must be > 0".to_string());
    }

    let pixel_format = detect_pixel_format(frame_bytes.len(), width, height).ok_or_else(|| {
        format!(
            "invalid frame buffer: len={} does not match {}x{} RGB or RGBA",
            frame_bytes.len(),
            width,
            height
        )
    })?;

    let rgb_image = match pixel_format {
        PixelFormat::Rgb8 => RgbImage::from_raw(width, height, frame_bytes.to_vec())
            .ok_or_else(|| "failed to build RgbImage from RGB8 buffer".to_string())?,
        PixelFormat::Rgba8 => {
            let mut rgb = Vec::with_capacity((width as usize) * (height as usize) * 3);
            for chunk in frame_bytes.chunks_exact(4) {
                rgb.push(chunk[0]);
                rgb.push(chunk[1]);
                rgb.push(chunk[2]);
            }
            RgbImage::from_raw(width, height, rgb)
                .ok_or_else(|| "failed to build RgbImage from RGBA8 buffer".to_string())?
        }
    };

    let scale = (input_size as f32 / width as f32).min(input_size as f32 / height as f32);
    let new_w = ((width as f32 * scale).round() as u32).clamp(1, input_size);
    let new_h = ((height as f32 * scale).round() as u32).clamp(1, input_size);

    let resized = image::imageops::resize(&rgb_image, new_w, new_h, FilterType::Triangle);

    let pad_x = (input_size - new_w) / 2;
    let pad_y = (input_size - new_h) / 2;

    let mut canvas = RgbImage::from_pixel(
        input_size,
        input_size,
        Rgb([LETTERBOX_PAD_VALUE, LETTERBOX_PAD_VALUE, LETTERBOX_PAD_VALUE]),
    );

    for y in 0..new_h {
        for x in 0..new_w {
            let px = resized.get_pixel(x, y);
            canvas.put_pixel(x + pad_x, y + pad_y, *px);
        }
    }

    let size = input_size as usize;
    let mut tensor = Array4::<f32>::zeros((1, 3, size, size));
    let inv_255 = 1.0_f32 / 255.0_f32;

    for y in 0..size {
        for x in 0..size {
            let [r, g, b] = canvas.get_pixel(x as u32, y as u32).0;
            tensor[[0, 0, y, x]] = r as f32 * inv_255;
            tensor[[0, 1, y, x]] = g as f32 * inv_255;
            tensor[[0, 2, y, x]] = b as f32 * inv_255;
        }
    }

    let meta = LetterboxMeta {
        orig_width: width,
        orig_height: height,
        input_size,
        scale,
        pad_x: pad_x as f32,
        pad_y: pad_y as f32,
    };

    Ok(PreprocessedFrame {
        tensor,
        meta,
        pixel_format,
    })
}
