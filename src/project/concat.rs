//! Video concatenation, transitions, and AI boundary-seam stitching configuration shared by
//! standalone `WorkItemKind::VideoConcat` and multi-clip `ModelAdapter::VideoPostProcess`.

use serde::{Deserialize, Serialize};

use super::{EncodingConfig, VideoCodec, VideoQualityPreset};

pub const CONCAT_DURATION_MIN_S: f32 = 0.05;
pub const CONCAT_DURATION_MAX_S: f32 = 3.0;
pub const CONCAT_MORPH_FRAMES_MIN: u32 = 2;
pub const CONCAT_MORPH_FRAMES_MAX: u32 = 24;
pub const CONCAT_TRIM_FRAMES_MAX: u32 = 24;
pub const CONCAT_AUDIO_XFADE_MAX_S: f32 = 3.0;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConcatTransitionKind {
    #[default]
    #[serde(rename = "hard_cut", alias = "none")]
    HardCut,
    #[serde(rename = "crossfade", alias = "fade")]
    Crossfade,
    #[serde(rename = "dissolve")]
    Dissolve,
    #[serde(rename = "rife_morph")]
    RifeMorph,
    #[serde(rename = "dip_to_black", alias = "fadeblack")]
    DipToBlack,
    #[serde(rename = "dip_to_white", alias = "fadewhite")]
    DipToWhite,
    #[serde(rename = "smooth_left", alias = "smoothleft")]
    SmoothLeft,
    #[serde(rename = "smooth_right", alias = "smoothright")]
    SmoothRight,
    #[serde(rename = "smooth_up", alias = "smoothup")]
    SmoothUp,
    #[serde(rename = "smooth_down", alias = "smoothdown")]
    SmoothDown,
    #[serde(rename = "zoom_in", alias = "zoomin")]
    ZoomIn,
    #[serde(rename = "circle_open", alias = "circleopen")]
    CircleOpen,
    #[serde(rename = "radial")]
    Radial,
}

impl ConcatTransitionKind {
    pub const ALL: [ConcatTransitionKind; 13] = [
        Self::HardCut,
        Self::Crossfade,
        Self::Dissolve,
        Self::RifeMorph,
        Self::DipToBlack,
        Self::DipToWhite,
        Self::SmoothLeft,
        Self::SmoothRight,
        Self::SmoothUp,
        Self::SmoothDown,
        Self::ZoomIn,
        Self::CircleOpen,
        Self::Radial,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Self::HardCut => "hard_cut",
            Self::Crossfade => "crossfade",
            Self::Dissolve => "dissolve",
            Self::RifeMorph => "rife_morph",
            Self::DipToBlack => "dip_to_black",
            Self::DipToWhite => "dip_to_white",
            Self::SmoothLeft => "smooth_left",
            Self::SmoothRight => "smooth_right",
            Self::SmoothUp => "smooth_up",
            Self::SmoothDown => "smooth_down",
            Self::ZoomIn => "zoom_in",
            Self::CircleOpen => "circle_open",
            Self::Radial => "radial",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::HardCut => "Hard Cut (Direct)",
            Self::Crossfade => "Crossfade (Fade)",
            Self::Dissolve => "Dissolve (Fast AI Seam)",
            Self::RifeMorph => "RIFE Optical-Flow Morph (AI)",
            Self::DipToBlack => "Dip to Black (Hide Mismatched Seam)",
            Self::DipToWhite => "Dip to White",
            Self::SmoothLeft => "Smooth Wipe Left",
            Self::SmoothRight => "Smooth Wipe Right",
            Self::SmoothUp => "Smooth Wipe Up",
            Self::SmoothDown => "Smooth Wipe Down",
            Self::ZoomIn => "Zoom In",
            Self::CircleOpen => "Circle Open",
            Self::Radial => "Radial Wipe",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::HardCut => "Hard Cut",
            Self::Crossfade => "Crossfade",
            Self::Dissolve => "Dissolve",
            Self::RifeMorph => "RIFE Morph",
            Self::DipToBlack => "Dip Black",
            Self::DipToWhite => "Dip White",
            Self::SmoothLeft => "Smooth Left",
            Self::SmoothRight => "Smooth Right",
            Self::SmoothUp => "Smooth Up",
            Self::SmoothDown => "Smooth Down",
            Self::ZoomIn => "Zoom In",
            Self::CircleOpen => "Circle Open",
            Self::Radial => "Radial",
        }
    }

    pub fn tooltip(self) -> &'static str {
        match self {
            Self::HardCut => {
                "Direct cut with zero overlap. Uses lossless stream copy when all clips share codec, pixel format, resolution, FPS, and audio."
            }
            Self::Crossfade => {
                "Smooth opacity blend with matching audio crossfade. Great general-purpose transition for consecutive shots."
            }
            Self::Dissolve => {
                "Fast pixel-dithered dissolve (0.15s-0.35s). Excellent lightweight transition for hiding subtle AI texture or lighting drift."
            }
            Self::RifeMorph => {
                "Uses RIFE v4.x optical flow to synthesize warped bridge frames from Clip A's tail into Clip B's head. Ideal for chained AI clips with small pose/camera jumps (falls back to Crossfade if PyTorch/RIFE is unavailable)."
            }
            Self::DipToBlack => {
                "Fades cleanly through black. Best pure-FFmpeg transition for unrelated AI clips with mismatched lighting, framing, or abrupt subject jumps."
            }
            Self::DipToWhite => {
                "Fades cleanly through white for bright editorial cuts or dreamlike transitions."
            }
            Self::SmoothLeft => {
                "Soft feathered wipe sliding left; much more forgiving on AI seams than hard wipes."
            }
            Self::SmoothRight => {
                "Soft feathered wipe sliding right; much more forgiving on AI seams than hard wipes."
            }
            Self::SmoothUp => "Soft feathered wipe sliding upward.",
            Self::SmoothDown => "Soft feathered wipe sliding downward.",
            Self::ZoomIn => "Dynamic zoom-in editorial transition into the incoming clip.",
            Self::CircleOpen => "Soft circular iris reveal into the incoming clip.",
            Self::Radial => "Radial clock-sweep transition between clips.",
        }
    }

    pub fn uses_duration(self) -> bool {
        !matches!(self, Self::HardCut | Self::RifeMorph)
    }

    pub fn is_rife_morph(self) -> bool {
        self == Self::RifeMorph
    }
}

/// Optional per-join transition override between clip `join_index` and clip `join_index + 1`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConcatJoinOverride {
    pub join_index: usize,
    pub transition: ConcatTransitionKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_s: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub morph_frames: Option<u32>,
}

/// Multi-clip concatenation, transition, AI seam-trim, and encoding configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ConcatConfig {
    /// Default transition applied to every clip join unless overridden in `join_overrides`.
    pub transition: ConcatTransitionKind,
    /// Overlap duration in seconds for FFmpeg `xfade` transitions (`0.05..=3.0`).
    pub transition_duration_s: f32,
    /// Number of synthesized intermediate bridge frames for `RifeMorph` (`2..=24`).
    pub morph_frames: u32,
    /// Frames trimmed off the start of incoming clips (`#2..#N`) to hide AI frame-1 pop (`0..=24`).
    pub trim_start_frames: u32,
    /// Frames trimmed off the end of outgoing clips (`#1..#N-1`) to hide AI tail drift (`0..=24`).
    pub trim_end_frames: u32,
    /// Auto-detect and drop 1 duplicate anchor frame on clip joins (eliminates 2-frame stutter
    /// on FLF2V / last-frame-chained AI clips).
    pub drop_duplicate_bridge_frame: bool,
    /// Audio crossfade duration in seconds (`0.0..=3.0`). For overlap transitions, defaults to
    /// matching `transition_duration_s` if smaller; for Hard Cut, `0.0` allows lossless copy.
    pub audio_crossfade_s: f32,
    /// Target CFR frame rate for standalone concat (`None` = match Clip 1's FPS).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_fps: Option<u32>,
    /// When `true` and all joins are Hard Cut with no trims/FPS override and identical streams
    /// (codec, pixel format, resolution, FPS, audio), uses zero-loss `ffmpeg -c copy`.
    pub lossless_copy_when_matching: bool,
    /// Re-encode codec, quality preset, CRF, 10-bit toggle, and audio mode used by standalone
    /// `VideoConcat` whenever stream-copy is not possible or transitions/trims are active.
    pub encoding: EncodingConfig,
    /// Optional per-join transition overrides (0-based index between clip `i` and clip `i + 1`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub join_overrides: Vec<ConcatJoinOverride>,
}

impl Default for ConcatConfig {
    fn default() -> Self {
        Self {
            transition: ConcatTransitionKind::HardCut,
            transition_duration_s: 0.35,
            morph_frames: 6,
            trim_start_frames: 0,
            trim_end_frames: 0,
            drop_duplicate_bridge_frame: false,
            audio_crossfade_s: 0.0,
            target_fps: None,
            lossless_copy_when_matching: true,
            encoding: EncodingConfig::default(),
            join_overrides: Vec::new(),
        }
    }
}

impl ConcatConfig {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    pub fn sanitize(&mut self) {
        if !self.transition_duration_s.is_finite() {
            self.transition_duration_s = 0.35;
        }
        self.transition_duration_s = self
            .transition_duration_s
            .clamp(CONCAT_DURATION_MIN_S, CONCAT_DURATION_MAX_S);
        self.morph_frames = self
            .morph_frames
            .clamp(CONCAT_MORPH_FRAMES_MIN, CONCAT_MORPH_FRAMES_MAX);
        self.trim_start_frames = self.trim_start_frames.min(CONCAT_TRIM_FRAMES_MAX);
        self.trim_end_frames = self.trim_end_frames.min(CONCAT_TRIM_FRAMES_MAX);
        if !self.audio_crossfade_s.is_finite() {
            self.audio_crossfade_s = 0.0;
        }
        self.audio_crossfade_s = self.audio_crossfade_s.clamp(0.0, CONCAT_AUDIO_XFADE_MAX_S);
        if let Some(fps) = self.target_fps {
            self.target_fps = Some(fps.clamp(8, 120));
        }

        let (min_crf, max_crf) = self.encoding.codec.crf_range();
        self.encoding.crf = self.encoding.crf.clamp(min_crf, max_crf);
        if !self.encoding.codec.supports_10bit() {
            self.encoding.bit_depth_10bit = false;
        }
        if self.encoding.codec == VideoCodec::ProRes422Hq {
            self.encoding.bit_depth_10bit = true;
            self.encoding.quality = VideoQualityPreset::HighQuality;
        }

        // Deduplicate and sort per-join overrides cleanly by join_index.
        let mut deduped: Vec<ConcatJoinOverride> = Vec::with_capacity(self.join_overrides.len());
        for mut ov in self.join_overrides.drain(..) {
            if let Some(d) = ov.duration_s {
                ov.duration_s = Some(if d.is_finite() {
                    d.clamp(CONCAT_DURATION_MIN_S, CONCAT_DURATION_MAX_S)
                } else {
                    self.transition_duration_s
                });
            }
            if let Some(m) = ov.morph_frames {
                ov.morph_frames = Some(m.clamp(CONCAT_MORPH_FRAMES_MIN, CONCAT_MORPH_FRAMES_MAX));
            }
            if let Some(existing) = deduped.iter_mut().find(|e| e.join_index == ov.join_index) {
                *existing = ov;
            } else {
                deduped.push(ov);
            }
        }
        deduped.sort_by_key(|o| o.join_index);
        self.join_overrides = deduped;
    }

    pub fn prune_overrides_for_clip_count(&mut self, clip_count: usize) {
        let max_joins = clip_count.saturating_sub(1);
        self.join_overrides.retain(|o| o.join_index < max_joins);
    }

    pub fn join_override(&self, join_index: usize) -> Option<&ConcatJoinOverride> {
        self.join_overrides
            .iter()
            .find(|o| o.join_index == join_index)
    }

    pub fn effective_join_transition(&self, join_index: usize) -> ConcatTransitionKind {
        self.join_override(join_index)
            .map(|o| o.transition)
            .unwrap_or(self.transition)
    }

    pub fn set_join_override(
        &mut self,
        join_index: usize,
        transition: Option<ConcatTransitionKind>,
    ) {
        self.join_overrides.retain(|o| o.join_index != join_index);
        if let Some(kind) = transition {
            self.join_overrides.push(ConcatJoinOverride {
                join_index,
                transition: kind,
                duration_s: None,
                morph_frames: None,
            });
            self.join_overrides.sort_by_key(|o| o.join_index);
        }
    }

    pub fn uses_rife_morph(&self, clip_count: usize) -> bool {
        let joins = clip_count.saturating_sub(1);
        if joins == 0 {
            return false;
        }
        (0..joins).any(|idx| self.effective_join_transition(idx).is_rife_morph())
    }

    pub fn compact_summary(&self, clip_count: usize) -> String {
        let mut parts = vec![format!(
            "{clip_count} clip{}",
            if clip_count == 1 { "" } else { "s" }
        )];
        if clip_count >= 2 {
            let t_lbl = match self.transition {
                ConcatTransitionKind::HardCut => "Hard Cut".to_owned(),
                ConcatTransitionKind::RifeMorph => {
                    format!("RIFE Morph ({}f)", self.morph_frames)
                }
                other => format!("{} {:.2}s", other.short_label(), self.transition_duration_s),
            };
            parts.push(t_lbl);
            let active_ov = self
                .join_overrides
                .iter()
                .filter(|o| o.join_index + 1 < clip_count)
                .count();
            if active_ov > 0 {
                parts.push(format!(
                    "{active_ov} custom join{}",
                    if active_ov == 1 { "" } else { "s" }
                ));
            }
            if self.drop_duplicate_bridge_frame {
                parts.push("dedup".to_owned());
            }
            if self.trim_start_frames > 0 || self.trim_end_frames > 0 {
                parts.push(format!(
                    "trim -{}f/-{}f",
                    self.trim_end_frames, self.trim_start_frames
                ));
            }
        }
        if let Some(fps) = self.target_fps {
            parts.push(format!("{fps}fps"));
        }
        parts.join(" · ")
    }
}
