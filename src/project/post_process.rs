//! Video post-processing configuration schema, presets, and helper methods.
//!
//! Covers spatial super-resolution (classical FFmpeg, Spandrel neural SR for realistic & animated
//! video, custom checkpoints, and Phase 2 temporal diffusion VSR via SeedVR2 / FlashVSR),
//! face restoration (CodeFormer / GFPGAN via Spandrel + OpenCV YuNet), frame rate interpolation
//! & slow-motion (RIFE v4.x + FFmpeg MCI / Frame Blend with scene-cut & anime-dedup),
//! pre-cleanup & stabilization, single-pass FFmpeg look/color/LUT/grain polish, and encoding.

use serde::{Deserialize, Serialize};

/// Sentinel `model_id` used by Video work items configured for Video Post-Processing.
pub const VIDEO_POST_PROCESS_MODEL_ID: &str = "video-post-process";

/// Supported video container extensions recognized across preflight, drag-drop, and extension sync.
pub const VIDEO_EXTS: &[&str] = &["mp4", "mov", "mkv", "webm", "avi", "m4v"];

/// Returns true if `path` has a recognized video container extension (case-insensitive).
pub fn is_video_path(path: &str) -> bool {
    std::path::Path::new(path.trim())
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| VIDEO_EXTS.iter().any(|v| v.eq_ignore_ascii_case(ext)))
}

/// Returns true if `model_id` is one of the sentinel aliases for Video Post-Processing.
pub fn is_post_process_sentinel(model_id: &str) -> bool {
    let lower = model_id.trim().to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "video-post-process" | "video_post_process" | "post-process"
    )
}

/// Returns true if `raw` looks like a local model weight file path (`.safetensors`, `.pth`, `.pt`, `.ckpt`, `.bin`)
/// rather than a Hugging Face `org/repo` identifier.
pub fn is_local_weight_file_path(raw: &str) -> bool {
    let lower = raw.trim().to_ascii_lowercase();
    matches!(
        std::path::Path::new(&lower)
            .extension()
            .and_then(|e| e.to_str()),
        Some("safetensors" | "pth" | "pt" | "ckpt" | "bin")
    )
}

// Authoritative parameter bounds shared by `VideoPostProcessConfig::sanitize()` and UI sliders.
pub const UNIT_STRENGTH_RANGE: (f32, f32) = (0.0, 1.0);
pub const SCALE_FACTOR_RANGE: (f32, f32) = (1.0, 4.0);
pub const TARGET_HEIGHT_RANGE: (u32, u32) = (240, 4320);
pub const DIFFUSION_CHUNK_RANGE: (u32, u32) = (5, 65);
pub const DIFFUSION_STEPS_RANGE: (u32, u32) = (1, 8);
pub const MIN_FACE_PX_RANGE: (u32, u32) = (16, 256);
pub const VFI_MULTIPLIER_RANGE: (u32, u32) = (1, 8);
pub const VFI_TARGET_FPS_RANGE: (u32, u32) = (8, 240);
pub const SPEED_FACTOR_RANGE: (f32, f32) = (0.25, 2.0);
pub const SCENE_CUT_RANGE: (f32, f32) = (0.0, 0.8);
pub const BRIGHTNESS_RANGE: (f32, f32) = (-0.5, 0.5);
pub const CONTRAST_RANGE: (f32, f32) = (0.5, 1.5);
pub const SATURATION_RANGE: (f32, f32) = (0.0, 2.0);
pub const GAMMA_RANGE: (f32, f32) = (0.5, 2.0);
pub const TEMPERATURE_RANGE: (f32, f32) = (-1.0, 1.0);

/// Snaps a Diffusion VSR temporal chunk length to the nearest `4n + 1` in `[5, 65]` using
/// half-up integer arithmetic matching Python's `snap_chunk_4n_plus_1`.
pub fn snap_diffusion_chunk_frames(frames: u32) -> u32 {
    let clamped = frames.clamp(DIFFUSION_CHUNK_RANGE.0, DIFFUSION_CHUNK_RANGE.1);
    let n = ((clamped.saturating_sub(1) + 2) / 4).max(1);
    (n * 4 + 1).clamp(DIFFUSION_CHUNK_RANGE.0, DIFFUSION_CHUNK_RANGE.1)
}

fn sanitize_f32(val: f32, range: (f32, f32), fallback: f32) -> f32 {
    if !val.is_finite() {
        fallback.clamp(range.0, range.1)
    } else {
        val.clamp(range.0, range.1)
    }
}

fn normalize_opt_string(opt: &mut Option<String>) {
    if let Some(s) = opt {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            *opt = None;
        } else if trimmed.len() != s.len() {
            *s = trimmed.to_owned();
        }
    }
}

/// One-click starter recipes populating sensible defaults across realistic, animated,
/// slow-motion, diffusion VSR, and zero-download FFmpeg workflows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PostProcessPreset {
    #[default]
    Custom,
    RealisticCinemaUpscale,
    #[serde(rename = "realistic_4k_smooth_60", alias = "realistic4k_smooth60")]
    Realistic4kSmooth60,
    RealisticFacePolish,
    RealisticDiffusionRestore,
    #[serde(rename = "anime_crisp_1080p", alias = "anime_crisp1080p")]
    AnimeCrisp1080p,
    #[serde(rename = "anime_smooth_60", alias = "anime_smooth60")]
    AnimeSmooth60,
    SmoothSlowMotion,
    QuickFfmpegPolish,
}

impl PostProcessPreset {
    /// Curated quick-start recipes shown in the Post-Process Tuning recipe dropdown.
    /// Experimental Diffusion VSR (`RealisticDiffusionRestore`) is kept in the enum for
    /// serde compatibility and remains selectable via Spatial Upscaling -> Engine, but is
    /// omitted from quick-start recipes until mainline Diffusers pipelines are published.
    pub const ALL_RECIPES: [PostProcessPreset; 7] = [
        PostProcessPreset::RealisticCinemaUpscale,
        PostProcessPreset::Realistic4kSmooth60,
        PostProcessPreset::RealisticFacePolish,
        PostProcessPreset::AnimeCrisp1080p,
        PostProcessPreset::AnimeSmooth60,
        PostProcessPreset::SmoothSlowMotion,
        PostProcessPreset::QuickFfmpegPolish,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Self::Custom => "custom",
            Self::RealisticCinemaUpscale => "realistic_cinema_upscale",
            Self::Realistic4kSmooth60 => "realistic_4k_smooth_60",
            Self::RealisticFacePolish => "realistic_face_polish",
            Self::RealisticDiffusionRestore => "realistic_diffusion_restore",
            Self::AnimeCrisp1080p => "anime_crisp_1080p",
            Self::AnimeSmooth60 => "anime_smooth_60",
            Self::SmoothSlowMotion => "smooth_slow_motion",
            Self::QuickFfmpegPolish => "quick_ffmpeg_polish",
        }
    }

    pub fn from_id(id: &str) -> Self {
        match id {
            "realistic_cinema_upscale" => Self::RealisticCinemaUpscale,
            "realistic_4k_smooth_60" => Self::Realistic4kSmooth60,
            "realistic_face_polish" => Self::RealisticFacePolish,
            "realistic_diffusion_restore" => Self::RealisticDiffusionRestore,
            "anime_crisp_1080p" => Self::AnimeCrisp1080p,
            "anime_smooth_60" => Self::AnimeSmooth60,
            "smooth_slow_motion" => Self::SmoothSlowMotion,
            "quick_ffmpeg_polish" => Self::QuickFfmpegPolish,
            _ => Self::Custom,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Custom => "Custom",
            Self::RealisticCinemaUpscale => "Realistic — Cinema 2× Upscale",
            Self::Realistic4kSmooth60 => "Realistic — 4K Smooth 60fps",
            Self::RealisticFacePolish => "Realistic — Face & Detail Polish",
            Self::RealisticDiffusionRestore => "Realistic — Diffusion VSR (SeedVR2)",
            Self::AnimeCrisp1080p => "Anime / 2D — Crisp 1080p",
            Self::AnimeSmooth60 => "Anime / 2D — Smooth 60fps",
            Self::SmoothSlowMotion => "Smooth Slow-Motion (0.5×)",
            Self::QuickFfmpegPolish => "Quick Polish (No AI Download)",
        }
    }

    pub fn tooltip(self) -> &'static str {
        match self {
            Self::Custom => "User-customized video post-processing pipeline",
            Self::RealisticCinemaUpscale => {
                "2× SPAN ClearReality upscale + subtle deflicker + CAS micro-contrast + fine 35mm film grain. Fast and natural for Wan/LTX/Hunyuan realistic clips."
            }
            Self::Realistic4kSmooth60 => {
                "4K 4x-UltraSharp (85% blend) + CodeFormer face restore (0.75) + RIFE v4.25 60fps + deband + fine 35mm grain."
            }
            Self::RealisticFacePolish => {
                "2× SPAN ClearReality + CodeFormer face restoration (0.75 fidelity, temporal landmark smoothing) + subtle deflicker + light CAS."
            }
            Self::RealisticDiffusionRestore => {
                "Phase 2 temporal diffusion video super-resolution via SeedVR2-3B (1080p target, 4n+1 chunking) + deband + fine 35mm grain. Best temporal stability for hero realistic clips (12+ GB VRAM)."
            }
            Self::AnimeCrisp1080p => {
                "Real-ESRGAN AnimeVideo v3 to 1080p + edge-preserving Anime Clean + medium debanding + subtle unsharp mask. Preserves clean cel lines."
            }
            Self::AnimeSmooth60 => {
                "Real-ESRGAN Anime 6B to 1080p + RIFE v4.25 60fps with anime duplicate-frame deduplication + deband + vibrant pop."
            }
            Self::SmoothSlowMotion => {
                "0.5× playback speed combined with 2× RIFE v4.25 interpolation + subtle deflicker for buttery native-fps slow-motion."
            }
            Self::QuickFfmpegPolish => {
                "Zero AI model downloads: FSR-style Lanczos+CAS to 1080p + subtle deflicker + deband + fine film grain. Instant on CPU or GPU."
            }
        }
    }
}

/// Pre-upscale temporal flicker & diffusion noise reduction mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TemporalCleanupMode {
    #[default]
    Off,
    SubtleDeflicker,
    TemporalDenoiseHq,
    #[serde(rename = "strong_denoise_nlmeans", alias = "strong_denoise_nl_means")]
    StrongDenoiseNlMeans,
    AnimeClean,
}

impl TemporalCleanupMode {
    pub const ALL: [TemporalCleanupMode; 5] = [
        Self::Off,
        Self::SubtleDeflicker,
        Self::TemporalDenoiseHq,
        Self::StrongDenoiseNlMeans,
        Self::AnimeClean,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::SubtleDeflicker => "subtle_deflicker",
            Self::TemporalDenoiseHq => "temporal_denoise_hq",
            Self::StrongDenoiseNlMeans => "strong_denoise_nlmeans",
            Self::AnimeClean => "anime_clean",
        }
    }

    pub fn from_id(id: &str) -> Self {
        match id {
            "subtle_deflicker" => Self::SubtleDeflicker,
            "temporal_denoise_hq" => Self::TemporalDenoiseHq,
            "strong_denoise_nlmeans" => Self::StrongDenoiseNlMeans,
            "anime_clean" => Self::AnimeClean,
            _ => Self::Off,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::SubtleDeflicker => "Subtle Deflicker",
            Self::TemporalDenoiseHq => "Temporal Denoise (HQ)",
            Self::StrongDenoiseNlMeans => "Strong Denoise (NLMeans)",
            Self::AnimeClean => "Anime Clean (De-ring)",
        }
    }

    pub fn tooltip(self) -> &'static str {
        match self {
            Self::Off => "Skip temporal cleanup and pass source frames directly into upscaling",
            Self::SubtleDeflicker => {
                "FFmpeg deflicker + gentle adaptive temporal averaging (atadenoise) — eliminates VAE luminance pumping without smearing motion"
            }
            Self::TemporalDenoiseHq => {
                "Balanced spatial-temporal denoising (atadenoise + hqdn3d) — cleans diffusion shimmer and boiling on realistic clips"
            }
            Self::StrongDenoiseNlMeans => {
                "Non-local means denoising (nlmeans) — heavy artifact cleanup for low-step/low-VRAM clips (slower)"
            }
            Self::AnimeClean => {
                "Edge-preserving light temporal/spatial denoise & de-ringing tuned for 2D cel animation and flat shading"
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TemporalCleanupConfig {
    pub mode: TemporalCleanupMode,
    /// Filter strength (`0.0..=1.0`, default `0.5`).
    pub strength: f32,
    /// Optional OpenCV optical-flow camera jitter stabilization.
    pub stabilize: bool,
    /// Stabilization trajectory smoothing strength (`0.0..=1.0`, default `0.5`).
    pub stabilize_smoothing: f32,
}

impl Default for TemporalCleanupConfig {
    fn default() -> Self {
        Self {
            mode: TemporalCleanupMode::Off,
            strength: 0.5,
            stabilize: false,
            stabilize_smoothing: 0.5,
        }
    }
}

/// Spatial super-resolution engine covering classical FFmpeg scalers, fast Spandrel CNN/SPAN
/// upscalers (realistic & anime), custom Spandrel weights, and Phase 2 temporal diffusion VSR.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UpscaleEngine {
    // Classical (zero model download)
    Lanczos,
    Spline36,
    FsrStyleCas,
    // Neural Spandrel — Realistic
    #[default]
    SpanClearReality,
    #[serde(rename = "real_esrgan_x2plus", alias = "real_esrgan_x2_plus")]
    RealEsrganX2Plus,
    #[serde(rename = "real_esrgan_x4plus", alias = "real_esrgan_x4_plus")]
    RealEsrganX4Plus,
    #[serde(rename = "ultra_sharp_4x", alias = "ultra_sharp4x")]
    UltraSharp4x,
    #[serde(rename = "nomos_8k_sc_4x", alias = "nomos8k_sc4x")]
    Nomos8kSc4x,
    // Neural Spandrel — Animated / 2D
    RealEsrganAnimeVideoV3,
    #[serde(rename = "real_esrgan_anime_6b", alias = "real_esrgan_anime6_b")]
    RealEsrganAnime6B,
    // Custom Spandrel weight (cached HF repo or local .safetensors/.pth)
    CustomSpandrel,
    // Phase 2 — Temporal Diffusion Video Super-Resolution
    SeedVr2,
    FlashVsr,
}

impl UpscaleEngine {
    pub const ALL: [UpscaleEngine; 13] = [
        Self::SpanClearReality,
        Self::RealEsrganX2Plus,
        Self::RealEsrganX4Plus,
        Self::UltraSharp4x,
        Self::Nomos8kSc4x,
        Self::RealEsrganAnimeVideoV3,
        Self::RealEsrganAnime6B,
        Self::SeedVr2,
        Self::FlashVsr,
        Self::CustomSpandrel,
        Self::FsrStyleCas,
        Self::Lanczos,
        Self::Spline36,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Self::Lanczos => "lanczos",
            Self::Spline36 => "spline36",
            Self::FsrStyleCas => "fsr_style_cas",
            Self::SpanClearReality => "span_clear_reality",
            Self::RealEsrganX2Plus => "real_esrgan_x2plus",
            Self::RealEsrganX4Plus => "real_esrgan_x4plus",
            Self::UltraSharp4x => "ultra_sharp_4x",
            Self::Nomos8kSc4x => "nomos_8k_sc_4x",
            Self::RealEsrganAnimeVideoV3 => "real_esrgan_anime_video_v3",
            Self::RealEsrganAnime6B => "real_esrgan_anime_6b",
            Self::CustomSpandrel => "custom_spandrel",
            Self::SeedVr2 => "seed_vr2",
            Self::FlashVsr => "flash_vsr",
        }
    }

    pub fn from_id(id: &str) -> Self {
        match id {
            "lanczos" => Self::Lanczos,
            "spline36" => Self::Spline36,
            "fsr_style_cas" => Self::FsrStyleCas,
            "span_clear_reality" => Self::SpanClearReality,
            "real_esrgan_x2plus" => Self::RealEsrganX2Plus,
            "real_esrgan_x4plus" => Self::RealEsrganX4Plus,
            "ultra_sharp_4x" => Self::UltraSharp4x,
            "nomos_8k_sc_4x" => Self::Nomos8kSc4x,
            "real_esrgan_anime_video_v3" => Self::RealEsrganAnimeVideoV3,
            "real_esrgan_anime_6b" => Self::RealEsrganAnime6B,
            "custom_spandrel" => Self::CustomSpandrel,
            "seed_vr2" => Self::SeedVr2,
            "flash_vsr" => Self::FlashVsr,
            _ => Self::SpanClearReality,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Lanczos => "Classical · Lanczos (Fast, No Download)",
            Self::Spline36 => "Classical · Spline36 (Smooth, No Download)",
            Self::FsrStyleCas => "Classical · FSR-Style (Lanczos + CAS)",
            Self::SpanClearReality => "Realistic · SPAN ClearReality (Fast 4×)",
            Self::RealEsrganX2Plus => "Realistic · Real-ESRGAN x2plus (Natural 2×)",
            Self::RealEsrganX4Plus => "Realistic · Real-ESRGAN x4plus (Sharp 4×)",
            Self::UltraSharp4x => "Realistic · 4x-UltraSharp (High Detail)",
            Self::Nomos8kSc4x => "Realistic · 4x-Nomos8kSC (Hero Photo)",
            Self::RealEsrganAnimeVideoV3 => "Anime · Real-ESRGAN AnimeVideo v3 (Fast)",
            Self::RealEsrganAnime6B => "Anime · Real-ESRGAN Anime 6B (Crisp Cel)",
            Self::CustomSpandrel => "Custom · Spandrel Checkpoint (.safetensors/.pth)",
            Self::SeedVr2 => "Experimental · SeedVR2 Diffusion VSR (Diffusers Repo)",
            Self::FlashVsr => "Experimental · FlashVSR Diffusion VSR (Diffusers Repo)",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Lanczos => "Lanczos",
            Self::Spline36 => "Spline36",
            Self::FsrStyleCas => "FSR-CAS",
            Self::SpanClearReality => "SPAN",
            Self::RealEsrganX2Plus => "ESRGAN 2×",
            Self::RealEsrganX4Plus => "ESRGAN 4×",
            Self::UltraSharp4x => "UltraSharp",
            Self::Nomos8kSc4x => "Nomos8k",
            Self::RealEsrganAnimeVideoV3 => "AnimeV3",
            Self::RealEsrganAnime6B => "Anime6B",
            Self::CustomSpandrel => "Custom SR",
            Self::SeedVr2 => "SeedVR2 (Exp.)",
            Self::FlashVsr => "FlashVSR (Exp.)",
        }
    }

    pub fn tooltip(self) -> &'static str {
        match self {
            Self::Lanczos => {
                "Classic high-quality Lanczos resampling. Zero downloads, instant CPU/FFmpeg execution."
            }
            Self::Spline36 => {
                "Smooth 36-tap spline scaler with minimal ringing. Ideal for subtle resizes or clean footage."
            }
            Self::FsrStyleCas => {
                "Lanczos upscale paired with Contrast Adaptive Sharpening (CAS). Crisp zero-download alternative."
            }
            Self::SpanClearReality => {
                "Modern SPAN architecture (~10 MB): 3–5× faster than RRDBNet ESRGAN with clean, non-crispy realistic textures."
            }
            Self::RealEsrganX2Plus => {
                "Native 2× Real-ESRGAN (~64 MB): balanced natural detail for 480p→960p or 720p→1440p realistic video."
            }
            Self::RealEsrganX4Plus => {
                "Classic 4× Real-ESRGAN (~64 MB): strong edge recovery and high-frequency detail for realistic scenes."
            }
            Self::UltraSharp4x => {
                "Community-favorite 4x-UltraSharp (~67 MB): razor-sharp textures for landscapes, architecture, and cinematic AI clips (try 80–90% Detail Blend on skin)."
            }
            Self::Nomos8kSc4x => {
                "4x-Nomos8kSC (~64 MB): photographic realism trained on clean 8K datasets; great for hero realistic shots."
            }
            Self::RealEsrganAnimeVideoV3 => {
                "Compact SRVGGNet (~2.5 MB) specifically trained for anime video temporal consistency. Blazing fast even on MPS/low VRAM."
            }
            Self::RealEsrganAnime6B => {
                "6-block RRDBNet (~17 MB) trained for crisp 2D cel lines, sharp anime eyes, and flat shading without photorealistic texture noise."
            }
            Self::CustomSpandrel => {
                "Load any Spandrel-compatible cached Hugging Face SR repo or local .safetensors/.pth weight (ESRGAN, HAT, DAT, SwinIR, SPAN, PLKSR, etc.)."
            }
            Self::SeedVr2 => {
                "Experimental: requires a Diffusers-compatible SeedVR2 repository (mainline model_index.json). Upstream ByteDance-Seed/SeedVR2-3B uses custom non-Diffusers scripts; prefer SPAN ClearReality or 4x-UltraSharp for reliable out-of-the-box upscaling."
            }
            Self::FlashVsr => {
                "Experimental: requires a Diffusers-compatible FlashVSR repository (mainline model_index.json). Upstream JunhaoZhuang/FlashVSR-v1.1 requires custom pipeline code; prefer SPAN ClearReality or 4x-UltraSharp for reliable out-of-the-box upscaling."
            }
        }
    }

    pub fn is_classical(self) -> bool {
        matches!(self, Self::Lanczos | Self::Spline36 | Self::FsrStyleCas)
    }

    pub fn is_spandrel(self) -> bool {
        matches!(
            self,
            Self::SpanClearReality
                | Self::RealEsrganX2Plus
                | Self::RealEsrganX4Plus
                | Self::UltraSharp4x
                | Self::Nomos8kSc4x
                | Self::RealEsrganAnimeVideoV3
                | Self::RealEsrganAnime6B
                | Self::CustomSpandrel
        )
    }

    pub fn is_diffusion_vsr(self) -> bool {
        matches!(self, Self::SeedVr2 | Self::FlashVsr)
    }

    /// Default Hugging Face repo ID for curated neural upscalers.
    pub fn default_hf_repo(self) -> Option<&'static str> {
        match self {
            Self::SpanClearReality => Some("skbhadra/ClearRealityV1"),
            Self::RealEsrganX2Plus | Self::RealEsrganX4Plus => Some("ai-forever/Real-ESRGAN"),
            Self::UltraSharp4x => Some("Kim2091/UltraSharp"),
            Self::Nomos8kSc4x => Some("Phips/4xNomos8kSC"),
            Self::RealEsrganAnimeVideoV3 => Some("nateraw/real-esrgan"),
            Self::RealEsrganAnime6B => Some("amd/realesrgan-x4plus-anime-6b"),
            Self::SeedVr2 => Some("ByteDance-Seed/SeedVR2-3B"),
            Self::FlashVsr => Some("JunhaoZhuang/FlashVSR-v1.1"),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UpscaleTargetMode {
    #[default]
    ScaleFactor,
    TargetResolution,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TileSizeMode {
    #[default]
    Auto,
    Px256,
    Px512,
    Px768,
    Off,
}

impl TileSizeMode {
    pub const ALL: [TileSizeMode; 5] =
        [Self::Auto, Self::Px256, Self::Px512, Self::Px768, Self::Off];

    pub fn id(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Px256 => "px256",
            Self::Px512 => "px512",
            Self::Px768 => "px768",
            Self::Off => "off",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Px256 => "256 px",
            Self::Px512 => "512 px",
            Self::Px768 => "768 px",
            Self::Off => "Off",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UpscaleConfig {
    pub enabled: bool,
    pub engine: UpscaleEngine,
    pub target_mode: UpscaleTargetMode,
    /// Relative scale multiplier (`1.5`, `2.0`, `3.0`, `4.0`) when `target_mode == ScaleFactor`.
    pub scale_factor: f32,
    /// Target shorter-or-standard vertical height (`720`, `1080`, `1440`, `2160`) when `target_mode == TargetResolution`.
    pub target_height: u32,
    /// Blend between Lanczos reference (`0.0`) and neural SR output (`1.0`).
    pub detail_blend: f32,
    pub tile_size: TileSizeMode,
    pub half_precision: bool,
    /// Optional custom HF repo ID or relative `.safetensors`/`.pth` path for `CustomSpandrel` / VSR override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_model_repo: Option<String>,
    /// Temporal chunk size (`4n+1`, default `21`) for Phase 2 diffusion VSR (`SeedVR2` / `FlashVSR`).
    pub diffusion_chunk_frames: u32,
    /// Denoising steps (`1..=4`, default `1`) for Phase 2 diffusion VSR.
    pub diffusion_steps: u32,
}

impl Default for UpscaleConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            engine: UpscaleEngine::SpanClearReality,
            target_mode: UpscaleTargetMode::ScaleFactor,
            scale_factor: 2.0,
            target_height: 1080,
            detail_blend: 1.0,
            tile_size: TileSizeMode::Auto,
            half_precision: true,
            custom_model_repo: None,
            diffusion_chunk_frames: 21,
            diffusion_steps: 1,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FaceRestoreEngine {
    #[default]
    Off,
    #[serde(rename = "codeformer", alias = "code_former")]
    CodeFormer,
    GfpganV14,
}

impl FaceRestoreEngine {
    pub const ALL: [FaceRestoreEngine; 3] = [Self::Off, Self::CodeFormer, Self::GfpganV14];

    pub fn id(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::CodeFormer => "codeformer",
            Self::GfpganV14 => "gfpgan_v14",
        }
    }

    pub fn from_id(id: &str) -> Self {
        match id {
            "codeformer" => Self::CodeFormer,
            "gfpgan_v14" => Self::GfpganV14,
            _ => Self::Off,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::CodeFormer => "CodeFormer (Identity-Balanced)",
            Self::GfpganV14 => "GFPGAN v1.4 (Fast Natural)",
        }
    }

    pub fn tooltip(self) -> &'static str {
        match self {
            Self::Off => "Skip face restoration (recommended for non-human scenes and 2D anime)",
            Self::CodeFormer => {
                "CodeFormer via Spandrel + OpenCV YuNet 5-point alignment. Adjustable fidelity slider keeps face identity steady across video frames."
            }
            Self::GfpganV14 => {
                "GFPGAN v1.4 clean architecture via Spandrel + OpenCV YuNet. Fast, crisp natural restoration for realistic portraits."
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FaceRestoreConfig {
    pub engine: FaceRestoreEngine,
    /// CodeFormer fidelity weight (`0.0` = max quality/hallucination, `1.0` = max source identity; `0.75` recommended for video).
    pub fidelity: f32,
    /// Soft feathered alpha blend strength (`0.0..=1.0`, default `0.80`).
    pub blend_strength: f32,
    /// Smooth 5-point facial landmarks across adjacent frames via EMA to prevent box jitter.
    pub temporal_smoothing: bool,
    /// Minimum detected face size in pixels to avoid restoring tiny background crowd artifacts.
    pub min_face_px: u32,
}

impl Default for FaceRestoreConfig {
    fn default() -> Self {
        Self {
            engine: FaceRestoreEngine::Off,
            fidelity: 0.75,
            blend_strength: 0.80,
            temporal_smoothing: true,
            min_face_px: 32,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VfiEngine {
    #[default]
    Off,
    #[serde(rename = "rife_425", alias = "rife425")]
    Rife425,
    #[serde(rename = "rife_426", alias = "rife426")]
    Rife426,
    #[serde(rename = "rife_422_lite", alias = "rife422_lite")]
    Rife422Lite,
    FfmpegMci,
    FfmpegBlend,
}

impl VfiEngine {
    pub const ALL: [VfiEngine; 6] = [
        Self::Off,
        Self::Rife425,
        Self::Rife426,
        Self::Rife422Lite,
        Self::FfmpegMci,
        Self::FfmpegBlend,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Rife425 => "rife_425",
            Self::Rife426 => "rife_426",
            Self::Rife422Lite => "rife_422_lite",
            Self::FfmpegMci => "ffmpeg_mci",
            Self::FfmpegBlend => "ffmpeg_blend",
        }
    }

    pub fn from_id(id: &str) -> Self {
        match id {
            "rife_425" => Self::Rife425,
            "rife_426" => Self::Rife426,
            "rife_422_lite" => Self::Rife422Lite,
            "ffmpeg_mci" => Self::FfmpegMci,
            "ffmpeg_blend" => Self::FfmpegBlend,
            _ => Self::Off,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Rife425 => "RIFE v4.25 (Balanced Gold Standard)",
            Self::Rife426 => "RIFE v4.26 (Complex Motion)",
            Self::Rife422Lite => "RIFE v4.22-lite (Fast / Low VRAM)",
            Self::FfmpegMci => "FFmpeg Optical Flow (No Download)",
            Self::FfmpegBlend => "FFmpeg Frame Blend (Instant)",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Rife425 => "RIFE 4.25",
            Self::Rife426 => "RIFE 4.26",
            Self::Rife422Lite => "RIFE-lite",
            Self::FfmpegMci => "MCI",
            Self::FfmpegBlend => "Blend",
        }
    }

    pub fn tooltip(self) -> &'static str {
        match self {
            Self::Off => "Keep original frame rate (unless Speed / Slow-Motion adjusts timestamps)",
            Self::Rife425 => {
                "Practical-RIFE v4.25 (~22 MB, pure PyTorch): best all-around stability for realistic and animated video."
            }
            Self::Rife426 => {
                "Practical-RIFE v4.26 (~22 MB): refined optical-flow estimation for fast/complex camera motion."
            }
            Self::Rife422Lite => {
                "Practical-RIFE v4.22-lite (~12 MB): fastest neural VFI, ideal for Apple Silicon MPS and 8 GB GPUs."
            }
            Self::FfmpegMci => {
                "Classical FFmpeg motion-compensated interpolation (minterpolate MCI). Zero model download; slower on CPU."
            }
            Self::FfmpegBlend => {
                "Instant FFmpeg frame-blending fallback. Zero model download; adds mild motion-blur feel."
            }
        }
    }

    pub fn is_rife(self) -> bool {
        matches!(self, Self::Rife425 | Self::Rife426 | Self::Rife422Lite)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VfiRateMode {
    Multiplier,
    #[default]
    TargetFps,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct InterpolationConfig {
    pub engine: VfiEngine,
    pub rate_mode: VfiRateMode,
    /// Frame multiplier (`2`, `3`, `4`) when `rate_mode == Multiplier`.
    pub multiplier: u32,
    /// Target FPS (`24`, `30`, `48`, `60`, `120`) when `rate_mode == TargetFps`.
    pub target_fps: u32,
    /// Playback speed factor (`0.25..=2.0`, default `1.0`). E.g. `0.5` = 2× slow-motion.
    pub speed_factor: f32,
    /// Hard scene-cut detection threshold (`0.0` = disabled, `0.30` = default). Skips morphing across cuts.
    pub scene_cut_threshold: f32,
    /// Bidirectional flow averaging (TTA) for higher RIFE quality on complex motion (2× VFI time).
    pub ensemble: bool,
    /// Deduplicate repeated static frames ("animated on twos/threes") before RIFE for smoother anime.
    pub anime_dedup: bool,
}

impl Default for InterpolationConfig {
    fn default() -> Self {
        Self {
            engine: VfiEngine::Off,
            rate_mode: VfiRateMode::TargetFps,
            multiplier: 2,
            target_fps: 48,
            speed_factor: 1.0,
            scene_cut_threshold: 0.30,
            ensemble: false,
            anime_dedup: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DebandMode {
    #[default]
    Off,
    Subtle,
    Medium,
    Strong,
}

impl DebandMode {
    pub const ALL: [DebandMode; 4] = [Self::Off, Self::Subtle, Self::Medium, Self::Strong];

    pub fn id(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Subtle => "subtle",
            Self::Medium => "medium",
            Self::Strong => "strong",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Subtle => "Subtle",
            Self::Medium => "Medium",
            Self::Strong => "Strong",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SharpenMode {
    #[default]
    Off,
    Cas,
    Unsharp,
}

impl SharpenMode {
    pub const ALL: [SharpenMode; 3] = [Self::Off, Self::Cas, Self::Unsharp];

    pub fn id(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Cas => "cas",
            Self::Unsharp => "unsharp",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Cas => "CAS (Adaptive)",
            Self::Unsharp => "Unsharp Mask",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColorLookPreset {
    #[default]
    None,
    CinematicTealOrange,
    WarmFilm,
    CoolMoody,
    VibrantAnime,
    HighContrastBw,
    SoftPastel,
}

impl ColorLookPreset {
    pub const ALL: [ColorLookPreset; 7] = [
        Self::None,
        Self::CinematicTealOrange,
        Self::WarmFilm,
        Self::CoolMoody,
        Self::VibrantAnime,
        Self::HighContrastBw,
        Self::SoftPastel,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::CinematicTealOrange => "cinematic_teal_orange",
            Self::WarmFilm => "warm_film",
            Self::CoolMoody => "cool_moody",
            Self::VibrantAnime => "vibrant_anime",
            Self::HighContrastBw => "high_contrast_bw",
            Self::SoftPastel => "soft_pastel",
        }
    }

    pub fn from_id(id: &str) -> Self {
        match id {
            "cinematic_teal_orange" => Self::CinematicTealOrange,
            "warm_film" => Self::WarmFilm,
            "cool_moody" => Self::CoolMoody,
            "vibrant_anime" => Self::VibrantAnime,
            "high_contrast_bw" => Self::HighContrastBw,
            "soft_pastel" => Self::SoftPastel,
            _ => Self::None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::None => "None (Neutral)",
            Self::CinematicTealOrange => "Cinematic Teal & Orange",
            Self::WarmFilm => "Warm Golden Film",
            Self::CoolMoody => "Cool Moody Slate",
            Self::VibrantAnime => "Vibrant / Anime Pop",
            Self::HighContrastBw => "High Contrast B&W",
            Self::SoftPastel => "Soft Pastel Dream",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FilmGrainPreset {
    #[default]
    Off,
    #[serde(rename = "fine_35mm", alias = "fine35mm")]
    Fine35mm,
    MediumFilm,
    #[serde(rename = "heavy_16mm", alias = "heavy16mm")]
    Heavy16mm,
}

impl FilmGrainPreset {
    pub const ALL: [FilmGrainPreset; 4] =
        [Self::Off, Self::Fine35mm, Self::MediumFilm, Self::Heavy16mm];

    pub fn id(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Fine35mm => "fine_35mm",
            Self::MediumFilm => "medium_film",
            Self::Heavy16mm => "heavy_16mm",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Fine35mm => "Fine 35mm",
            Self::MediumFilm => "Medium Film",
            Self::Heavy16mm => "Heavy 16mm",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LookPolishConfig {
    pub deband: DebandMode,
    pub sharpen_mode: SharpenMode,
    /// Sharpening strength (`0.0..=1.0`, default `0.25`).
    pub sharpen_strength: f32,
    pub color_preset: ColorLookPreset,
    /// Exposure/brightness offset (`-0.5..=0.5`, default `0.0`).
    pub brightness: f32,
    /// Contrast multiplier (`0.5..=1.5`, default `1.0`).
    pub contrast: f32,
    /// Color saturation multiplier (`0.0..=2.0`, default `1.0`).
    pub saturation: f32,
    /// Gamma adjustment (`0.5..=2.0`, default `1.0`).
    pub gamma: f32,
    /// Warm/cool temperature shift (`-1.0..=1.0`, default `0.0`).
    pub temperature: f32,
    /// Subtle edge vignette (`0.0..=1.0`, default `0.0`).
    pub vignette: f32,
    /// Optional project-relative `.cube` 3D LUT file inside `assets/`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lut_path: Option<String>,
    pub film_grain: FilmGrainPreset,
    /// Film grain intensity (`0.0..=1.0`, default `0.35`).
    pub film_grain_strength: f32,
}

impl Default for LookPolishConfig {
    fn default() -> Self {
        Self {
            deband: DebandMode::Off,
            sharpen_mode: SharpenMode::Off,
            sharpen_strength: 0.25,
            color_preset: ColorLookPreset::None,
            brightness: 0.0,
            contrast: 1.0,
            saturation: 1.0,
            gamma: 1.0,
            temperature: 0.0,
            vignette: 0.0,
            lut_path: None,
            film_grain: FilmGrainPreset::Off,
            film_grain_strength: 0.35,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoCodec {
    #[default]
    H264,
    H265,
    #[serde(rename = "prores_422_hq", alias = "pro_res422_hq")]
    ProRes422Hq,
    Vp9,
}

impl VideoCodec {
    pub const ALL: [VideoCodec; 4] = [Self::H264, Self::H265, Self::ProRes422Hq, Self::Vp9];

    pub fn id(self) -> &'static str {
        match self {
            Self::H264 => "h264",
            Self::H265 => "h265",
            Self::ProRes422Hq => "prores_422_hq",
            Self::Vp9 => "vp9",
        }
    }

    pub fn from_id(id: &str) -> Self {
        match id {
            "h265" => Self::H265,
            "prores_422_hq" => Self::ProRes422Hq,
            "vp9" => Self::Vp9,
            _ => Self::H264,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::H264 => "H.264 (.mp4 · Universal)",
            Self::H265 => "H.265 / HEVC (.mp4 · Compact 4K)",
            Self::ProRes422Hq => "ProRes 422 HQ (.mov · Editing)",
            Self::Vp9 => "VP9 (.webm · Web Open)",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::H264 => "H.264",
            Self::H265 => "H.265",
            Self::ProRes422Hq => "ProRes",
            Self::Vp9 => "VP9",
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            Self::H264 | Self::H265 => "mp4",
            Self::ProRes422Hq => "mov",
            Self::Vp9 => "webm",
        }
    }

    pub fn supports_10bit(self) -> bool {
        matches!(self, Self::H265 | Self::ProRes422Hq | Self::Vp9)
    }

    pub fn supports_crf(self) -> bool {
        !matches!(self, Self::ProRes422Hq)
    }

    /// Valid `(min, max)` CRF range for this codec.
    pub fn crf_range(self) -> (u32, u32) {
        match self {
            Self::H264 => (10, 30),
            Self::H265 => (12, 34),
            Self::Vp9 => (15, 45),
            Self::ProRes422Hq => (10, 30),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoQualityPreset {
    WebCompact,
    #[default]
    HighQuality,
    NearLossless,
    Custom,
}

impl VideoQualityPreset {
    pub const ALL: [VideoQualityPreset; 4] = [
        Self::WebCompact,
        Self::HighQuality,
        Self::NearLossless,
        Self::Custom,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Self::WebCompact => "web_compact",
            Self::HighQuality => "high_quality",
            Self::NearLossless => "near_lossless",
            Self::Custom => "custom",
        }
    }

    pub fn label_for(self, codec: VideoCodec) -> String {
        match self {
            Self::WebCompact => format!("Web (CRF {})", self.default_crf_for(codec)),
            Self::HighQuality => format!("High (CRF {})", self.default_crf_for(codec)),
            Self::NearLossless => format!("Archival (CRF {})", self.default_crf_for(codec)),
            Self::Custom => "Custom".to_owned(),
        }
    }

    pub fn default_crf_for(self, codec: VideoCodec) -> u32 {
        match (codec, self) {
            (VideoCodec::H264, Self::WebCompact) => 23,
            (VideoCodec::H264, Self::HighQuality | Self::Custom) => 18,
            (VideoCodec::H264, Self::NearLossless) => 14,
            (VideoCodec::H265, Self::WebCompact) => 26,
            (VideoCodec::H265, Self::HighQuality | Self::Custom) => 20,
            (VideoCodec::H265, Self::NearLossless) => 16,
            (VideoCodec::Vp9, Self::WebCompact) => 34,
            (VideoCodec::Vp9, Self::HighQuality | Self::Custom) => 28,
            (VideoCodec::Vp9, Self::NearLossless) => 22,
            (VideoCodec::ProRes422Hq, _) => 18,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PostProcessAudioMode {
    #[default]
    KeepOriginal,
    StripAudio,
}

impl PostProcessAudioMode {
    pub const ALL: [PostProcessAudioMode; 2] = [Self::KeepOriginal, Self::StripAudio];

    pub fn id(self) -> &'static str {
        match self {
            Self::KeepOriginal => "keep_original",
            Self::StripAudio => "strip_audio",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::KeepOriginal => "Keep Original Audio",
            Self::StripAudio => "Strip Audio (Silent)",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EncodingConfig {
    pub codec: VideoCodec,
    pub quality: VideoQualityPreset,
    /// Constant Rate Factor (`10..=30`, lower = higher quality).
    pub crf: u32,
    /// Use 10-bit pixel format (`yuv420p10le` / `yuv422p10le`) when codec supports it.
    pub bit_depth_10bit: bool,
    pub audio_mode: PostProcessAudioMode,
}

impl Default for EncodingConfig {
    fn default() -> Self {
        Self {
            codec: VideoCodec::H264,
            quality: VideoQualityPreset::HighQuality,
            crf: 18,
            bit_depth_10bit: false,
            audio_mode: PostProcessAudioMode::KeepOriginal,
        }
    }
}

/// Full video post-processing pipeline specification stored on `ModelTuning::post_process`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VideoPostProcessConfig {
    pub preset: PostProcessPreset,
    pub temporal_cleanup: TemporalCleanupConfig,
    pub upscale: UpscaleConfig,
    pub face_restore: FaceRestoreConfig,
    pub interpolation: InterpolationConfig,
    pub polish: LookPolishConfig,
    pub encoding: EncodingConfig,
}

impl VideoPostProcessConfig {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Populates a complete, well-tuned configuration for one of the curated quick-start presets.
    pub fn from_preset(preset: PostProcessPreset) -> Self {
        let mut cfg = Self {
            preset,
            ..Self::default()
        };
        match preset {
            PostProcessPreset::Custom => cfg,
            PostProcessPreset::RealisticCinemaUpscale => {
                cfg.temporal_cleanup.mode = TemporalCleanupMode::SubtleDeflicker;
                cfg.temporal_cleanup.strength = 0.4;
                cfg.upscale.enabled = true;
                cfg.upscale.engine = UpscaleEngine::SpanClearReality;
                cfg.upscale.target_mode = UpscaleTargetMode::ScaleFactor;
                cfg.upscale.scale_factor = 2.0;
                cfg.upscale.detail_blend = 0.90;
                cfg.polish.sharpen_mode = SharpenMode::Cas;
                cfg.polish.sharpen_strength = 0.25;
                cfg.polish.film_grain = FilmGrainPreset::Fine35mm;
                cfg.polish.film_grain_strength = 0.30;
                cfg
            }
            PostProcessPreset::Realistic4kSmooth60 => {
                cfg.temporal_cleanup.mode = TemporalCleanupMode::SubtleDeflicker;
                cfg.temporal_cleanup.strength = 0.4;
                cfg.upscale.enabled = true;
                cfg.upscale.engine = UpscaleEngine::UltraSharp4x;
                cfg.upscale.target_mode = UpscaleTargetMode::TargetResolution;
                cfg.upscale.target_height = 2160;
                cfg.upscale.detail_blend = 0.85;
                cfg.face_restore.engine = FaceRestoreEngine::CodeFormer;
                cfg.face_restore.fidelity = 0.75;
                cfg.face_restore.blend_strength = 0.80;
                cfg.interpolation.engine = VfiEngine::Rife425;
                cfg.interpolation.rate_mode = VfiRateMode::TargetFps;
                cfg.interpolation.target_fps = 60;
                cfg.polish.deband = DebandMode::Subtle;
                cfg.polish.film_grain = FilmGrainPreset::Fine35mm;
                cfg.polish.film_grain_strength = 0.25;
                cfg
            }
            PostProcessPreset::RealisticFacePolish => {
                cfg.temporal_cleanup.mode = TemporalCleanupMode::SubtleDeflicker;
                cfg.temporal_cleanup.strength = 0.35;
                cfg.upscale.enabled = true;
                cfg.upscale.engine = UpscaleEngine::SpanClearReality;
                cfg.upscale.target_mode = UpscaleTargetMode::ScaleFactor;
                cfg.upscale.scale_factor = 2.0;
                cfg.upscale.detail_blend = 0.90;
                cfg.face_restore.engine = FaceRestoreEngine::CodeFormer;
                cfg.face_restore.fidelity = 0.75;
                cfg.face_restore.blend_strength = 0.80;
                cfg.face_restore.temporal_smoothing = true;
                cfg.polish.sharpen_mode = SharpenMode::Cas;
                cfg.polish.sharpen_strength = 0.20;
                cfg
            }
            PostProcessPreset::RealisticDiffusionRestore => {
                cfg.upscale.enabled = true;
                cfg.upscale.engine = UpscaleEngine::SeedVr2;
                cfg.upscale.target_mode = UpscaleTargetMode::TargetResolution;
                cfg.upscale.target_height = 1080;
                cfg.upscale.detail_blend = 1.0;
                cfg.upscale.diffusion_chunk_frames = 21;
                cfg.upscale.diffusion_steps = 1;
                cfg.polish.deband = DebandMode::Subtle;
                cfg.polish.film_grain = FilmGrainPreset::Fine35mm;
                cfg.polish.film_grain_strength = 0.25;
                cfg
            }
            PostProcessPreset::AnimeCrisp1080p => {
                cfg.temporal_cleanup.mode = TemporalCleanupMode::AnimeClean;
                cfg.temporal_cleanup.strength = 0.45;
                cfg.upscale.enabled = true;
                cfg.upscale.engine = UpscaleEngine::RealEsrganAnimeVideoV3;
                cfg.upscale.target_mode = UpscaleTargetMode::TargetResolution;
                cfg.upscale.target_height = 1080;
                cfg.upscale.detail_blend = 1.0;
                cfg.polish.deband = DebandMode::Medium;
                cfg.polish.sharpen_mode = SharpenMode::Unsharp;
                cfg.polish.sharpen_strength = 0.20;
                cfg
            }
            PostProcessPreset::AnimeSmooth60 => {
                cfg.temporal_cleanup.mode = TemporalCleanupMode::AnimeClean;
                cfg.temporal_cleanup.strength = 0.40;
                cfg.upscale.enabled = true;
                cfg.upscale.engine = UpscaleEngine::RealEsrganAnime6B;
                cfg.upscale.target_mode = UpscaleTargetMode::TargetResolution;
                cfg.upscale.target_height = 1080;
                cfg.upscale.detail_blend = 1.0;
                cfg.interpolation.engine = VfiEngine::Rife425;
                cfg.interpolation.rate_mode = VfiRateMode::TargetFps;
                cfg.interpolation.target_fps = 60;
                cfg.interpolation.anime_dedup = true;
                cfg.polish.deband = DebandMode::Medium;
                cfg.polish.color_preset = ColorLookPreset::VibrantAnime;
                cfg
            }
            PostProcessPreset::SmoothSlowMotion => {
                cfg.temporal_cleanup.mode = TemporalCleanupMode::SubtleDeflicker;
                cfg.temporal_cleanup.strength = 0.35;
                cfg.interpolation.engine = VfiEngine::Rife425;
                cfg.interpolation.rate_mode = VfiRateMode::Multiplier;
                cfg.interpolation.multiplier = 2;
                cfg.interpolation.speed_factor = 0.5;
                cfg
            }
            PostProcessPreset::QuickFfmpegPolish => {
                cfg.temporal_cleanup.mode = TemporalCleanupMode::SubtleDeflicker;
                cfg.temporal_cleanup.strength = 0.40;
                cfg.upscale.enabled = true;
                cfg.upscale.engine = UpscaleEngine::FsrStyleCas;
                cfg.upscale.target_mode = UpscaleTargetMode::TargetResolution;
                cfg.upscale.target_height = 1080;
                cfg.polish.deband = DebandMode::Subtle;
                cfg.polish.film_grain = FilmGrainPreset::Fine35mm;
                cfg.polish.film_grain_strength = 0.30;
                cfg
            }
        }
    }

    pub fn needs_spandrel(&self) -> bool {
        (self.upscale.enabled && self.upscale.engine.is_spandrel())
            || self.face_restore.engine != FaceRestoreEngine::Off
    }

    pub fn needs_diffusion_vsr(&self) -> bool {
        self.upscale.enabled && self.upscale.engine.is_diffusion_vsr()
    }

    pub fn needs_rife(&self) -> bool {
        self.interpolation.engine.is_rife()
    }

    pub fn needs_opencv(&self) -> bool {
        self.temporal_cleanup.stabilize || self.face_restore.engine != FaceRestoreEngine::Off
    }

    pub fn needs_gpu(&self) -> bool {
        self.needs_spandrel() || self.needs_diffusion_vsr() || self.needs_rife()
    }

    /// True when untiled Spandrel upscaling is likely to OOM on `vram_gb` GPUs.
    /// Branches on `upscale.target_mode` so unused `target_height`/`scale_factor` fields
    /// never trigger false warnings.
    pub fn needs_tiling_hint(&self, vram_gb: f32) -> bool {
        if !self.upscale.enabled
            || !self.upscale.engine.is_spandrel()
            || self.upscale.tile_size != TileSizeMode::Off
            || vram_gb <= 0.0
            || vram_gb > 12.0
        {
            return false;
        }
        match self.upscale.target_mode {
            UpscaleTargetMode::TargetResolution => self.upscale.target_height >= 1440,
            UpscaleTargetMode::ScaleFactor => self.upscale.scale_factor >= 3.0,
        }
    }

    /// Clamps all numeric parameters to safe bounds, snaps Diffusion VSR chunk counts to `4n+1`,
    /// normalizes empty optional strings to `None`, clears 10-bit when unsupported by the codec,
    /// and reconciles `encoding.crf` with `encoding.quality` & `encoding.codec`.
    pub fn sanitize(&mut self) {
        self.temporal_cleanup.strength =
            sanitize_f32(self.temporal_cleanup.strength, UNIT_STRENGTH_RANGE, 0.5);
        self.temporal_cleanup.stabilize_smoothing = sanitize_f32(
            self.temporal_cleanup.stabilize_smoothing,
            UNIT_STRENGTH_RANGE,
            0.5,
        );

        self.upscale.scale_factor =
            sanitize_f32(self.upscale.scale_factor, SCALE_FACTOR_RANGE, 2.0);
        self.upscale.target_height = self
            .upscale
            .target_height
            .clamp(TARGET_HEIGHT_RANGE.0, TARGET_HEIGHT_RANGE.1);
        self.upscale.detail_blend =
            sanitize_f32(self.upscale.detail_blend, UNIT_STRENGTH_RANGE, 1.0);
        normalize_opt_string(&mut self.upscale.custom_model_repo);
        self.upscale.diffusion_chunk_frames =
            snap_diffusion_chunk_frames(self.upscale.diffusion_chunk_frames);
        self.upscale.diffusion_steps = self
            .upscale
            .diffusion_steps
            .clamp(DIFFUSION_STEPS_RANGE.0, DIFFUSION_STEPS_RANGE.1);

        self.face_restore.fidelity =
            sanitize_f32(self.face_restore.fidelity, UNIT_STRENGTH_RANGE, 0.75);
        self.face_restore.blend_strength =
            sanitize_f32(self.face_restore.blend_strength, UNIT_STRENGTH_RANGE, 0.80);
        self.face_restore.min_face_px = self
            .face_restore
            .min_face_px
            .clamp(MIN_FACE_PX_RANGE.0, MIN_FACE_PX_RANGE.1);

        self.interpolation.multiplier = self
            .interpolation
            .multiplier
            .clamp(VFI_MULTIPLIER_RANGE.0, VFI_MULTIPLIER_RANGE.1);
        self.interpolation.target_fps = self
            .interpolation
            .target_fps
            .clamp(VFI_TARGET_FPS_RANGE.0, VFI_TARGET_FPS_RANGE.1);
        self.interpolation.speed_factor =
            sanitize_f32(self.interpolation.speed_factor, SPEED_FACTOR_RANGE, 1.0);
        self.interpolation.scene_cut_threshold = sanitize_f32(
            self.interpolation.scene_cut_threshold,
            SCENE_CUT_RANGE,
            0.30,
        );

        self.polish.sharpen_strength =
            sanitize_f32(self.polish.sharpen_strength, UNIT_STRENGTH_RANGE, 0.25);
        self.polish.brightness = sanitize_f32(self.polish.brightness, BRIGHTNESS_RANGE, 0.0);
        self.polish.contrast = sanitize_f32(self.polish.contrast, CONTRAST_RANGE, 1.0);
        self.polish.saturation = sanitize_f32(self.polish.saturation, SATURATION_RANGE, 1.0);
        self.polish.gamma = sanitize_f32(self.polish.gamma, GAMMA_RANGE, 1.0);
        self.polish.temperature = sanitize_f32(self.polish.temperature, TEMPERATURE_RANGE, 0.0);
        self.polish.vignette = sanitize_f32(self.polish.vignette, UNIT_STRENGTH_RANGE, 0.0);
        normalize_opt_string(&mut self.polish.lut_path);
        self.polish.film_grain_strength =
            sanitize_f32(self.polish.film_grain_strength, UNIT_STRENGTH_RANGE, 0.35);

        if !self.encoding.codec.supports_10bit() {
            self.encoding.bit_depth_10bit = false;
        }
        let (crf_min, crf_max) = self.encoding.codec.crf_range();
        if self.encoding.quality == VideoQualityPreset::Custom {
            self.encoding.crf = self.encoding.crf.clamp(crf_min, crf_max);
        } else {
            self.encoding.crf = self.encoding.quality.default_crf_for(self.encoding.codec);
        }
    }

    /// Updates `self.preset` to the matching curated recipe (or `PostProcessPreset::Custom`
    /// if any parameter diverges from every recipe).
    pub fn sync_preset_match(&mut self) {
        let mut probe = self.clone();
        for recipe in PostProcessPreset::ALL_RECIPES {
            probe.preset = recipe;
            if probe == Self::from_preset(recipe) {
                self.preset = recipe;
                return;
            }
        }
        self.preset = PostProcessPreset::Custom;
    }

    /// Per-stage status badges used by collapsible Post-Process Tuning headers.
    pub fn upscale_status(&self) -> (bool, String) {
        if !self.upscale.enabled {
            return (false, "OFF".to_owned());
        }
        let tgt = match self.upscale.target_mode {
            UpscaleTargetMode::ScaleFactor => format!("{:.1}×", self.upscale.scale_factor),
            UpscaleTargetMode::TargetResolution => format!("{}p", self.upscale.target_height),
        };
        (
            true,
            format!("ON · {tgt} {}", self.upscale.engine.short_label()),
        )
    }

    pub fn vfi_status(&self) -> (bool, String) {
        let speed_changed = (self.interpolation.speed_factor - 1.0).abs() > 0.02;
        if self.interpolation.engine != VfiEngine::Off {
            let rate = match self.interpolation.rate_mode {
                VfiRateMode::Multiplier => format!("{}×", self.interpolation.multiplier),
                VfiRateMode::TargetFps => format!("{}fps", self.interpolation.target_fps),
            };
            let badge = if speed_changed {
                format!(
                    "ON · {rate} {} · {:.2}× spd",
                    self.interpolation.engine.short_label(),
                    self.interpolation.speed_factor
                )
            } else {
                format!("ON · {rate} {}", self.interpolation.engine.short_label())
            };
            (true, badge)
        } else if speed_changed {
            (
                true,
                format!("SPEED · {:.2}×", self.interpolation.speed_factor),
            )
        } else {
            (false, "OFF".to_owned())
        }
    }

    pub fn face_status(&self) -> (bool, String) {
        match self.face_restore.engine {
            FaceRestoreEngine::Off => (false, "OFF".to_owned()),
            FaceRestoreEngine::CodeFormer => (
                true,
                format!(
                    "ON · CodeFormer ({:.0}%)",
                    self.face_restore.blend_strength * 100.0
                ),
            ),
            FaceRestoreEngine::GfpganV14 => (
                true,
                format!(
                    "ON · GFPGAN ({:.0}%)",
                    self.face_restore.blend_strength * 100.0
                ),
            ),
        }
    }

    pub fn cleanup_status(&self) -> (bool, String) {
        match (
            self.temporal_cleanup.mode != TemporalCleanupMode::Off,
            self.temporal_cleanup.stabilize,
        ) {
            (true, true) => (
                true,
                format!("ON · {} + Stabilize", self.temporal_cleanup.mode.label()),
            ),
            (true, false) => (true, format!("ON · {}", self.temporal_cleanup.mode.label())),
            (false, true) => (true, "ON · Stabilize".to_owned()),
            (false, false) => (false, "OFF".to_owned()),
        }
    }

    pub fn polish_status(&self) -> (bool, String) {
        let active = self.polish.deband != DebandMode::Off
            || self.polish.sharpen_mode != SharpenMode::Off
            || self.polish.color_preset != ColorLookPreset::None
            || self.polish.film_grain != FilmGrainPreset::Off
            || self.polish.lut_path.is_some()
            || self.polish.brightness.abs() > 0.01
            || (self.polish.contrast - 1.0).abs() > 0.01
            || (self.polish.saturation - 1.0).abs() > 0.01
            || (self.polish.gamma - 1.0).abs() > 0.01
            || self.polish.temperature.abs() > 0.01
            || self.polish.vignette > 0.01;
        if !active {
            return (false, "OFF".to_owned());
        }
        let mut tags = Vec::new();
        if self.polish.deband != DebandMode::Off {
            tags.push("Deband");
        }
        match self.polish.sharpen_mode {
            SharpenMode::Cas => tags.push("CAS"),
            SharpenMode::Unsharp => tags.push("Unsharp"),
            SharpenMode::Off => {}
        }
        if self.polish.color_preset != ColorLookPreset::None || self.polish.lut_path.is_some() {
            tags.push("Grade");
        }
        if self.polish.film_grain != FilmGrainPreset::Off {
            tags.push("Grain");
        }
        if tags.is_empty() {
            (true, "ON · Custom Tone".to_owned())
        } else {
            (true, format!("ON · {}", tags.join(" + ")))
        }
    }

    pub fn encoding_status(&self) -> String {
        format!(
            "{} · {}",
            self.encoding.codec.short_label(),
            if self.encoding.codec.supports_crf() {
                format!("CRF {}", self.encoding.crf)
            } else {
                "422 HQ".to_owned()
            }
        )
    }

    /// Compact single-line summary for tree rows and Working Queue badges.
    pub fn compact_summary(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        if self.upscale.enabled {
            let tgt = match self.upscale.target_mode {
                UpscaleTargetMode::ScaleFactor => {
                    if (self.upscale.scale_factor - self.upscale.scale_factor.round()).abs() < 0.05
                    {
                        format!("{}×", self.upscale.scale_factor.round() as u32)
                    } else {
                        format!("{:.1}×", self.upscale.scale_factor)
                    }
                }
                UpscaleTargetMode::TargetResolution => format!("{}p", self.upscale.target_height),
            };
            parts.push(format!("{tgt} {}", self.upscale.engine.short_label()));
        }
        if self.face_restore.engine != FaceRestoreEngine::Off {
            parts.push(match self.face_restore.engine {
                FaceRestoreEngine::CodeFormer => "CodeFormer".to_owned(),
                FaceRestoreEngine::GfpganV14 => "GFPGAN".to_owned(),
                FaceRestoreEngine::Off => String::new(),
            });
        }
        if self.interpolation.engine != VfiEngine::Off {
            let rate = match self.interpolation.rate_mode {
                VfiRateMode::Multiplier => format!("{}×", self.interpolation.multiplier),
                VfiRateMode::TargetFps => format!("{}fps", self.interpolation.target_fps),
            };
            parts.push(format!(
                "{rate} {}",
                self.interpolation.engine.short_label()
            ));
        }
        if (self.interpolation.speed_factor - 1.0).abs() > 0.02 {
            parts.push(format!("{:.2}× spd", self.interpolation.speed_factor));
        }
        if self.temporal_cleanup.mode != TemporalCleanupMode::Off {
            parts.push("Clean".to_owned());
        }
        if self.temporal_cleanup.stabilize {
            parts.push("Stab".to_owned());
        }
        if self.polish.film_grain != FilmGrainPreset::Off {
            parts.push("Grain".to_owned());
        }
        if self.polish.color_preset != ColorLookPreset::None || self.polish.lut_path.is_some() {
            parts.push("Grade".to_owned());
        }
        if parts.is_empty() {
            parts.push(format!("Encode {}", self.encoding.codec.short_label()));
        }
        parts.join(" · ")
    }
}

/// Replaces a known video container extension (`.mp4`, `.mov`, `.webm`, `.mkv`, `.avi`, `.m4v`)
/// on the final filename segment of `output_path` with `codec.extension()`, or appends it if missing.
pub fn sync_video_output_extension(output_path: &str, codec: VideoCodec) -> String {
    let target_ext = codec.extension();
    let trimmed = output_path.trim();
    if trimmed.is_empty() {
        return format!("outputs/post-process.{target_ext}");
    }
    let last_sep = trimmed.rfind(['/', '\\']);
    let file_part = match last_sep {
        Some(idx) => &trimmed[idx + 1..],
        None => trimmed,
    };
    if let Some(dot_rel) = file_part.rfind('.') {
        let ext = &file_part[dot_rel + 1..];
        if VIDEO_EXTS.iter().any(|v| v.eq_ignore_ascii_case(ext)) {
            let dot_abs = last_sep.map_or(dot_rel, |idx| idx + 1 + dot_rel);
            return format!("{}.{target_ext}", &trimmed[..dot_abs]);
        }
    }
    format!("{trimmed}.{target_ext}")
}
