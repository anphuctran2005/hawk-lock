//! Lightweight ByteTrack-style IoU tracker with Alpha-Beta (constant-velocity) smoothing.
//!
//! Reduces frame-to-frame bounding box jitter and bridges brief 1-3 frame detection dropouts
//! caused by motion blur while panning the camera.

use crate::postprocess::compute_iou;
use crate::Detection;

/// Minimum IoU required to associate a new detection with an existing track.
const MATCH_IOU_THRESHOLD: f32 = 0.30;

/// Position smoothing factor (`0..1`): higher trusts new measurement more, lower is smoother.
const ALPHA_POS: f32 = 0.55;

/// Velocity smoothing factor (`0..1`) for constant-velocity prediction.
const BETA_VEL: f32 = 0.25;

/// Score smoothing factor (`0..1`).
const ALPHA_SCORE: f32 = 0.60;

/// Maximum consecutive missed frames a track can coast before being pruned.
const MAX_MISSED_FRAMES: u32 = 3;

/// Per-frame score decay applied while a track is coasting without a fresh match.
const COAST_SCORE_DECAY: f32 = 0.85;

#[derive(Debug, Clone)]
struct Track {
    label: String,
    score: f32,
    cx: f32,
    cy: f32,
    w: f32,
    h: f32,
    vx: f32,
    vy: f32,
    vw: f32,
    vh: f32,
    missed_frames: u32,
}

impl Track {
    fn from_detection(d: &Detection) -> Self {
        let w = (d.x2 - d.x1).max(1e-4);
        let h = (d.y2 - d.y1).max(1e-4);
        Self {
            label: d.label.clone(),
            score: d.score,
            cx: (d.x1 + d.x2) * 0.5,
            cy: (d.y1 + d.y2) * 0.5,
            w,
            h,
            vx: 0.0,
            vy: 0.0,
            vw: 0.0,
            vh: 0.0,
            missed_frames: 0,
        }
    }

    fn predict(&mut self) {
        self.cx = (self.cx + self.vx).clamp(0.0, 1.0);
        self.cy = (self.cy + self.vy).clamp(0.0, 1.0);
        self.w = (self.w + self.vw).clamp(0.01, 1.0);
        self.h = (self.h + self.vh).clamp(0.01, 1.0);
    }

    fn update(&mut self, d: &Detection) {
        let meas_cx = (d.x1 + d.x2) * 0.5;
        let meas_cy = (d.y1 + d.y2) * 0.5;
        let meas_w = (d.x2 - d.x1).max(0.01);
        let meas_h = (d.y2 - d.y1).max(0.01);

        let rx = meas_cx - self.cx;
        let ry = meas_cy - self.cy;
        let rw = meas_w - self.w;
        let rh = meas_h - self.h;

        self.cx = (self.cx + ALPHA_POS * rx).clamp(0.0, 1.0);
        self.cy = (self.cy + ALPHA_POS * ry).clamp(0.0, 1.0);
        self.w = (self.w + ALPHA_POS * rw).clamp(0.01, 1.0);
        self.h = (self.h + ALPHA_POS * rh).clamp(0.01, 1.0);

        self.vx = (self.vx + BETA_VEL * rx).clamp(-0.15, 0.15);
        self.vy = (self.vy + BETA_VEL * ry).clamp(-0.15, 0.15);
        self.vw = (self.vw + BETA_VEL * rw).clamp(-0.10, 0.10);
        self.vh = (self.vh + BETA_VEL * rh).clamp(-0.10, 0.10);

        self.score = (self.score * (1.0 - ALPHA_SCORE) + d.score * ALPHA_SCORE).clamp(0.0, 1.0);
        self.label = d.label.clone();
        self.missed_frames = 0;
    }

    fn to_detection(&self) -> Detection {
        let half_w = self.w * 0.5;
        let half_h = self.h * 0.5;
        let x1 = (self.cx - half_w).clamp(0.0, 0.99);
        let y1 = (self.cy - half_h).clamp(0.0, 0.99);
        let x2 = (self.cx + half_w).clamp(x1 + 0.01, 1.0);
        let y2 = (self.cy + half_h).clamp(y1 + 0.01, 1.0);
        Detection {
            label: self.label.clone(),
            score: self.score,
            x1,
            y1,
            x2,
            y2,
        }
    }
}

/// Stateful multi-object tracker that smooths bounding boxes across frames.
#[derive(Debug, Default)]
pub struct BoxTracker {
    active_query: Option<String>,
    tracks: Vec<Track>,
}

impl BoxTracker {
    pub fn reset(&mut self) {
        self.active_query = None;
        self.tracks.clear();
    }

    /// Associates `detections` for `query` with existing tracks, applies Alpha-Beta smoothing,
    /// coasts briefly missed tracks, and returns smoothed detections sorted by descending score.
    pub fn update(&mut self, query: &str, detections: Vec<Detection>, threshold: f32) -> Vec<Detection> {
        let normalized_query = query.trim().to_ascii_lowercase();
        if self.active_query.as_deref() != Some(normalized_query.as_str()) {
            self.tracks.clear();
            self.active_query = Some(normalized_query);
        }

        // 1. Predict all existing tracks forward by 1 frame.
        for track in &mut self.tracks {
            track.predict();
        }

        // 2. Greedy IoU association (highest-score detections first).
        let mut sorted_dets = detections;
        sorted_dets.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut matched_track = vec![false; self.tracks.len()];
        let mut unmatched_dets = Vec::new();

        for det in sorted_dets {
            let mut best_idx = None;
            let mut best_iou = MATCH_IOU_THRESHOLD;

            for (idx, track) in self.tracks.iter().enumerate() {
                if matched_track[idx] {
                    continue;
                }
                let iou = compute_iou(&track.to_detection(), &det);
                if iou >= best_iou {
                    best_iou = iou;
                    best_idx = Some(idx);
                }
            }

            if let Some(idx) = best_idx {
                self.tracks[idx].update(&det);
                matched_track[idx] = true;
            } else {
                unmatched_dets.push(det);
            }
        }

        // 3. Age unmatched tracks (coast briefly to prevent flicker, decay confidence).
        for (idx, track) in self.tracks.iter_mut().enumerate() {
            if !matched_track[idx] {
                track.missed_frames += 1;
                track.score *= COAST_SCORE_DECAY;
                // Dampen velocity while coasting so box doesn't drift off-screen.
                track.vx *= 0.5;
                track.vy *= 0.5;
                track.vw *= 0.5;
                track.vh *= 0.5;
            }
        }

        self.tracks
            .retain(|t| t.missed_frames <= MAX_MISSED_FRAMES && t.score >= threshold * 0.75);

        // 4. Spawn new tracks for unmatched detections.
        for det in unmatched_dets {
            self.tracks.push(Track::from_detection(&det));
        }

        let mut output: Vec<Detection> = self
            .tracks
            .iter()
            .filter(|t| t.score >= threshold)
            .map(Track::to_detection)
            .collect();

        output.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        output
    }
}
