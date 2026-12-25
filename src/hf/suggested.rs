//! Hardware-aware catalog of open-weight, ungated Hugging Face models that require
//! no Hugging Face login to download.

use crate::hardware::{GpuBackend, HardwareTier};
use crate::hf::cache::ModelCategory;

/// Selection state for the Suggested Models section in the Hugging Face drawer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SuggestedTierFilter {
    /// Collapsed / no suggestions shown (default).
    #[default]
    None,
    /// Match the user's detected (or active LAN server) hardware tier automatically.
    Auto,
    /// Manually browse suggestions for a specific hardware tier.
    Tier(HardwareTier),
}

/// A curated, ungated (no HF login required) starter model suggestion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SuggestedModel {
    pub repo_id: &'static str,
    pub category: ModelCategory,
    pub summary: &'static str,
    pub size_hint: &'static str,
}

impl SuggestedModel {
    pub fn category_badge(self) -> &'static str {
        match self.category {
            ModelCategory::ImageGeneration => "Image",
            ModelCategory::LocalInference => "Text",
            ModelCategory::VideoGeneration => "Video",
            ModelCategory::AudioGeneration => "Audio",
            ModelCategory::PostProcessing => "Post-FX",
            ModelCategory::Lora => "LoRA",
            ModelCategory::Other => "Other",
        }
    }

    /// Suggested default quantization hint when inspecting GGUF repositories.
    pub fn preferred_quant(self) -> Option<&'static str> {
        if self.repo_id.to_ascii_lowercase().contains("gguf") {
            Some("Q4_K_M")
        } else {
            None
        }
    }
}

const UNSUPPORTED_SUGGESTIONS: &[SuggestedModel] = &[
    SuggestedModel {
        repo_id: "stable-diffusion-v1-5/stable-diffusion-v1-5",
        category: ModelCategory::ImageGeneration,
        summary: "SD 1.5 · lightweight 512px T2I",
        size_hint: "~4 GB",
    },
    SuggestedModel {
        repo_id: "Qwen/Qwen3-1.7B-GGUF",
        category: ModelCategory::LocalInference,
        summary: "Qwen3 1.7B GGUF · fast CPU prompt expansion",
        size_hint: "~1.3 GB",
    },
    SuggestedModel {
        repo_id: "facebook/musicgen-small",
        category: ModelCategory::AudioGeneration,
        summary: "MusicGen Small · 300M lightweight music generation",
        size_hint: "~1.5 GB",
    },
];

const LOW_VRAM_SUGGESTIONS: &[SuggestedModel] = &[
    SuggestedModel {
        repo_id: "stabilityai/stable-diffusion-xl-base-1.0",
        category: ModelCategory::ImageGeneration,
        summary: "SDXL 1.0 · 1024px T2I & img2img",
        size_hint: "~6.5 GB",
    },
    SuggestedModel {
        repo_id: "black-forest-labs/FLUX.2-klein-4B",
        category: ModelCategory::ImageGeneration,
        summary: "FLUX.2-klein 4B · 4-step T2I & edit (offload)",
        size_hint: "~8 GB",
    },
    SuggestedModel {
        repo_id: "Qwen/Qwen3-4B-GGUF",
        category: ModelCategory::LocalInference,
        summary: "Qwen3 4B GGUF · lightweight prompt expansion",
        size_hint: "~2.5 GB",
    },
    SuggestedModel {
        repo_id: "cvssp/audioldm2",
        category: ModelCategory::AudioGeneration,
        summary: "AudioLDM 2 · open SFX, ambience & audio",
        size_hint: "~3 GB",
    },
    SuggestedModel {
        repo_id: "facebook/musicgen-small",
        category: ModelCategory::AudioGeneration,
        summary: "MusicGen Small · fast instrumental scores",
        size_hint: "~1.5 GB",
    },
];

const MID_VRAM_SUGGESTIONS: &[SuggestedModel] = &[
    SuggestedModel {
        repo_id: "black-forest-labs/FLUX.2-klein-4B",
        category: ModelCategory::ImageGeneration,
        summary: "FLUX.2-klein 4B · fast 4-step T2I & edit",
        size_hint: "~8 GB",
    },
    SuggestedModel {
        repo_id: "Tongyi-MAI/Z-Image-Turbo",
        category: ModelCategory::ImageGeneration,
        summary: "Z-Image-Turbo 6B · 8-step photoreal & text",
        size_hint: "~12 GB",
    },
    SuggestedModel {
        repo_id: "Qwen/Qwen3-8B-GGUF",
        category: ModelCategory::LocalInference,
        summary: "Qwen3 8B GGUF · balanced prompt expansion",
        size_hint: "~5 GB",
    },
    SuggestedModel {
        repo_id: "Qwen/Qwen2.5-VL-7B-Instruct-GGUF",
        category: ModelCategory::LocalInference,
        summary: "Qwen2.5-VL 7B GGUF · Vision I2T reference captions",
        size_hint: "~6 GB",
    },
    SuggestedModel {
        repo_id: "Lightricks/LTX-Video",
        category: ModelCategory::VideoGeneration,
        summary: "LTX-Video 2B · fast 8n+1 T2V/I2V video",
        size_hint: "~5 GB",
    },
    SuggestedModel {
        repo_id: "zai-org/CogVideoX-2b",
        category: ModelCategory::VideoGeneration,
        summary: "CogVideoX 2B · consumer-GPU T2V video",
        size_hint: "~6 GB",
    },
    SuggestedModel {
        repo_id: "cvssp/audioldm2-large",
        category: ModelCategory::AudioGeneration,
        summary: "AudioLDM 2 Large · rich SFX, Foley & ambience",
        size_hint: "~5 GB",
    },
    SuggestedModel {
        repo_id: "facebook/musicgen-stereo-medium",
        category: ModelCategory::AudioGeneration,
        summary: "MusicGen Stereo Medium · 32 kHz stereo scores",
        size_hint: "~3.5 GB",
    },
    SuggestedModel {
        repo_id: "hkchengrex/MMAudio",
        category: ModelCategory::AudioGeneration,
        summary: "MMAudio · frame-synced Video-to-Audio Foley",
        size_hint: "~2.5 GB",
    },
    SuggestedModel {
        repo_id: "skbhadra/ClearRealityV1",
        category: ModelCategory::PostProcessing,
        summary: "SPAN ClearReality 4× · fast realistic video upscaler",
        size_hint: "~10 MB",
    },
    SuggestedModel {
        repo_id: "nateraw/real-esrgan",
        category: ModelCategory::PostProcessing,
        summary: "Real-ESRGAN AnimeVideo v3 · fast anime video upscaler",
        size_hint: "~3 MB",
    },
    SuggestedModel {
        repo_id: "Kim2091/UltraSharp",
        category: ModelCategory::PostProcessing,
        summary: "4x-UltraSharp · high-detail realistic video upscaler",
        size_hint: "~67 MB",
    },
];

const HIGH_VRAM_SUGGESTIONS: &[SuggestedModel] = &[
    SuggestedModel {
        repo_id: "Tongyi-MAI/Z-Image-Turbo",
        category: ModelCategory::ImageGeneration,
        summary: "Z-Image-Turbo 6B · 8-step photoreal & text",
        size_hint: "~12 GB",
    },
    SuggestedModel {
        repo_id: "black-forest-labs/FLUX.1-schnell",
        category: ModelCategory::ImageGeneration,
        summary: "FLUX.1-schnell 12B · 4-step open T2I",
        size_hint: "~24 GB",
    },
    SuggestedModel {
        repo_id: "Qwen/Qwen3-14B-GGUF",
        category: ModelCategory::LocalInference,
        summary: "Qwen3 14B GGUF · rich prompt expansion",
        size_hint: "~9 GB",
    },
    SuggestedModel {
        repo_id: "Qwen/Qwen2.5-VL-7B-Instruct-GGUF",
        category: ModelCategory::LocalInference,
        summary: "Qwen2.5-VL 7B GGUF · Vision I2T reference captions",
        size_hint: "~6 GB",
    },
    SuggestedModel {
        repo_id: "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        category: ModelCategory::VideoGeneration,
        summary: "Wan 2.2 TI2V 5B · 720p T2V/I2V video",
        size_hint: "~11 GB",
    },
    SuggestedModel {
        repo_id: "Lightricks/LTX-Video",
        category: ModelCategory::VideoGeneration,
        summary: "LTX-Video 2B · fast 8n+1 T2V/I2V video",
        size_hint: "~5 GB",
    },
    SuggestedModel {
        repo_id: "facebook/musicgen-stereo-large",
        category: ModelCategory::AudioGeneration,
        summary: "MusicGen Stereo Large · flagship 3.3B stereo music",
        size_hint: "~7 GB",
    },
    SuggestedModel {
        repo_id: "hkchengrex/MMAudio",
        category: ModelCategory::AudioGeneration,
        summary: "MMAudio · frame-synced Video-to-Audio Foley",
        size_hint: "~2.5 GB",
    },
    SuggestedModel {
        repo_id: "Kim2091/UltraSharp",
        category: ModelCategory::PostProcessing,
        summary: "4x-UltraSharp · high-detail realistic video upscaler",
        size_hint: "~67 MB",
    },
    SuggestedModel {
        repo_id: "amd/realesrgan-x4plus-anime-6b",
        category: ModelCategory::PostProcessing,
        summary: "Real-ESRGAN Anime 6B · crisp 2D cel animation upscaler",
        size_hint: "~18 MB",
    },
];

const WORKSTATION_SUGGESTIONS: &[SuggestedModel] = &[
    SuggestedModel {
        repo_id: "black-forest-labs/FLUX.1-schnell",
        category: ModelCategory::ImageGeneration,
        summary: "FLUX.1-schnell 12B · 4-step open T2I",
        size_hint: "~24 GB",
    },
    SuggestedModel {
        repo_id: "Qwen/Qwen-Image-2512",
        category: ModelCategory::ImageGeneration,
        summary: "Qwen-Image 2512 · 20B T2I & typography",
        size_hint: "~40 GB",
    },
    SuggestedModel {
        repo_id: "Qwen/Qwen3-32B-GGUF",
        category: ModelCategory::LocalInference,
        summary: "Qwen3 32B GGUF · flagship prompt expansion",
        size_hint: "~19 GB",
    },
    SuggestedModel {
        repo_id: "Qwen/Qwen2.5-VL-7B-Instruct-GGUF",
        category: ModelCategory::LocalInference,
        summary: "Qwen2.5-VL 7B GGUF · Vision I2T reference captions",
        size_hint: "~6 GB",
    },
    SuggestedModel {
        repo_id: "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        category: ModelCategory::VideoGeneration,
        summary: "Wan 2.2 TI2V 5B · 720p T2V/I2V video",
        size_hint: "~11 GB",
    },
    SuggestedModel {
        repo_id: "facebook/musicgen-stereo-large",
        category: ModelCategory::AudioGeneration,
        summary: "MusicGen Stereo Large · flagship 3.3B stereo music",
        size_hint: "~7 GB",
    },
    SuggestedModel {
        repo_id: "hkchengrex/MMAudio",
        category: ModelCategory::AudioGeneration,
        summary: "MMAudio · frame-synced Video-to-Audio Foley",
        size_hint: "~2.5 GB",
    },
    SuggestedModel {
        repo_id: "declare-lab/TangoFlux",
        category: ModelCategory::AudioGeneration,
        summary: "TangoFlux · fast 44.1 kHz rectified-flow SFX",
        size_hint: "~2.5 GB",
    },
    SuggestedModel {
        repo_id: "Kim2091/UltraSharp",
        category: ModelCategory::PostProcessing,
        summary: "4x-UltraSharp · high-detail realistic video upscaler",
        size_hint: "~67 MB",
    },
    SuggestedModel {
        repo_id: "amd/realesrgan-x4plus-anime-6b",
        category: ModelCategory::PostProcessing,
        summary: "Real-ESRGAN Anime 6B · crisp 2D cel animation upscaler",
        size_hint: "~18 MB",
    },
];

const APPLE_LOW_VRAM_SUGGESTIONS: &[SuggestedModel] = &[
    SuggestedModel {
        repo_id: "mflux-community/FLUX.2-klein-4B-mlx-4bit",
        category: ModelCategory::ImageGeneration,
        summary: "FLUX.2-klein 4B MLX (4-bit) · fast native Apple Silicon T2I & edit",
        size_hint: "~3 GB",
    },
    SuggestedModel {
        repo_id: "mflux-community/Z-Image-Turbo-mlx-4bit",
        category: ModelCategory::ImageGeneration,
        summary: "Z-Image-Turbo 6B MLX (4-bit) · 8-step photoreal & text",
        size_hint: "~4.5 GB",
    },
    SuggestedModel {
        repo_id: "Qwen/Qwen3-4B-GGUF",
        category: ModelCategory::LocalInference,
        summary: "Qwen3 4B GGUF · fast Metal prompt expansion",
        size_hint: "~2.5 GB",
    },
    SuggestedModel {
        repo_id: "mlx-community/Kokoro-82M-bf16",
        category: ModelCategory::AudioGeneration,
        summary: "Kokoro 82M MLX · ultra-fast native Apple Silicon TTS",
        size_hint: "~330 MB",
    },
    SuggestedModel {
        repo_id: "mlx-community/stable-audio-3-small-sfx",
        category: ModelCategory::AudioGeneration,
        summary: "Stable Audio Small MLX · native Apple Silicon SFX & ambience",
        size_hint: "~1.5 GB",
    },
];

const APPLE_MID_VRAM_SUGGESTIONS: &[SuggestedModel] = &[
    SuggestedModel {
        repo_id: "mflux-community/FLUX.2-klein-4B-mlx-8bit",
        category: ModelCategory::ImageGeneration,
        summary: "FLUX.2-klein 4B MLX (8-bit) · crisp native 4-step T2I & edit",
        size_hint: "~5 GB",
    },
    SuggestedModel {
        repo_id: "mflux-community/FLUX.1-schnell-mlx-4bit",
        category: ModelCategory::ImageGeneration,
        summary: "FLUX.1-schnell 12B MLX (4-bit) · fast native 4-step T2I",
        size_hint: "~7 GB",
    },
    SuggestedModel {
        repo_id: "mflux-community/Z-Image-Turbo-mlx-8bit",
        category: ModelCategory::ImageGeneration,
        summary: "Z-Image-Turbo 6B MLX (8-bit) · 8-step photoreal & text",
        size_hint: "~7 GB",
    },
    SuggestedModel {
        repo_id: "Qwen/Qwen3-8B-GGUF",
        category: ModelCategory::LocalInference,
        summary: "Qwen3 8B GGUF · balanced Metal prompt expansion",
        size_hint: "~5 GB",
    },
    SuggestedModel {
        repo_id: "Qwen/Qwen2.5-VL-7B-Instruct-GGUF",
        category: ModelCategory::LocalInference,
        summary: "Qwen2.5-VL 7B GGUF · Vision I2T reference captions",
        size_hint: "~6 GB",
    },
    SuggestedModel {
        repo_id: "Lightricks/LTX-Video",
        category: ModelCategory::VideoGeneration,
        summary: "LTX-Video 2B · fast 8n+1 T2V/I2V video",
        size_hint: "~5 GB",
    },
    SuggestedModel {
        repo_id: "mlx-community/Kokoro-82M-bf16",
        category: ModelCategory::AudioGeneration,
        summary: "Kokoro 82M MLX · fast native Apple Silicon speech",
        size_hint: "~330 MB",
    },
    SuggestedModel {
        repo_id: "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit",
        category: ModelCategory::AudioGeneration,
        summary: "Qwen3-TTS MLX (8-bit) · expressive voices & cloning",
        size_hint: "~1.2 GB",
    },
    SuggestedModel {
        repo_id: "skbhadra/ClearRealityV1",
        category: ModelCategory::PostProcessing,
        summary: "SPAN ClearReality 4× · fast realistic video upscaler",
        size_hint: "~10 MB",
    },
];

const APPLE_HIGH_VRAM_SUGGESTIONS: &[SuggestedModel] = &[
    SuggestedModel {
        repo_id: "mflux-community/FLUX.2-klein-9B-mlx-8bit",
        category: ModelCategory::ImageGeneration,
        summary: "FLUX.2-klein 9B MLX (8-bit) · flagship fast T2I & edit",
        size_hint: "~11 GB",
    },
    SuggestedModel {
        repo_id: "mflux-community/FLUX.1-schnell-mlx-8bit",
        category: ModelCategory::ImageGeneration,
        summary: "FLUX.1-schnell 12B MLX (8-bit) · native 4-step open T2I",
        size_hint: "~13 GB",
    },
    SuggestedModel {
        repo_id: "mflux-community/Z-Image-Turbo-mlx-8bit",
        category: ModelCategory::ImageGeneration,
        summary: "Z-Image-Turbo 6B MLX (8-bit) · 8-step photoreal & typography",
        size_hint: "~7 GB",
    },
    SuggestedModel {
        repo_id: "Qwen/Qwen3-14B-GGUF",
        category: ModelCategory::LocalInference,
        summary: "Qwen3 14B GGUF · rich Metal prompt expansion",
        size_hint: "~9 GB",
    },
    SuggestedModel {
        repo_id: "Qwen/Qwen2.5-VL-7B-Instruct-GGUF",
        category: ModelCategory::LocalInference,
        summary: "Qwen2.5-VL 7B GGUF · Vision I2T reference captions",
        size_hint: "~6 GB",
    },
    SuggestedModel {
        repo_id: "mlx-community/LTX-2-dev-4bit",
        category: ModelCategory::VideoGeneration,
        summary: "LTX-2 MLX (4-bit) · synchronized video + stereo audio",
        size_hint: "~12 GB",
    },
    SuggestedModel {
        repo_id: "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        category: ModelCategory::VideoGeneration,
        summary: "Wan 2.2 TI2V 5B · 720p T2V/I2V video (MPS)",
        size_hint: "~11 GB",
    },
    SuggestedModel {
        repo_id: "mlx-community/Kokoro-82M-bf16",
        category: ModelCategory::AudioGeneration,
        summary: "Kokoro 82M MLX · fast native Apple Silicon speech",
        size_hint: "~330 MB",
    },
    SuggestedModel {
        repo_id: "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit",
        category: ModelCategory::AudioGeneration,
        summary: "Qwen3-TTS MLX (8-bit) · expressive voices & cloning",
        size_hint: "~1.2 GB",
    },
    SuggestedModel {
        repo_id: "Kim2091/UltraSharp",
        category: ModelCategory::PostProcessing,
        summary: "4x-UltraSharp · high-detail realistic video upscaler",
        size_hint: "~67 MB",
    },
];

const APPLE_WORKSTATION_SUGGESTIONS: &[SuggestedModel] = &[
    SuggestedModel {
        repo_id: "mflux-community/FLUX.2-klein-9B-mlx-8bit",
        category: ModelCategory::ImageGeneration,
        summary: "FLUX.2-klein 9B MLX (8-bit) · ultra-fast native T2I & edit",
        size_hint: "~11 GB",
    },
    SuggestedModel {
        repo_id: "mflux-community/Qwen-Image-2512-mlx-8bit",
        category: ModelCategory::ImageGeneration,
        summary: "Qwen-Image 2512 MLX (8-bit) · 20B T2I & typography",
        size_hint: "~22 GB",
    },
    SuggestedModel {
        repo_id: "Qwen/Qwen-Image-2.1",
        category: ModelCategory::ImageGeneration,
        summary: "Qwen-Image 2.1 · unified T2I & multi-ref edit (BF16 / MLX)",
        size_hint: "~24 GB",
    },
    SuggestedModel {
        repo_id: "Qwen/Qwen3-32B-GGUF",
        category: ModelCategory::LocalInference,
        summary: "Qwen3 32B GGUF · flagship Metal prompt expansion",
        size_hint: "~19 GB",
    },
    SuggestedModel {
        repo_id: "Qwen/Qwen2.5-VL-7B-Instruct-GGUF",
        category: ModelCategory::LocalInference,
        summary: "Qwen2.5-VL 7B GGUF · Vision I2T reference captions",
        size_hint: "~6 GB",
    },
    SuggestedModel {
        repo_id: "mlx-community/LTX-2-dev-bf16",
        category: ModelCategory::VideoGeneration,
        summary: "LTX-2 MLX (BF16) · native synchronized video + audio",
        size_hint: "~32 GB",
    },
    SuggestedModel {
        repo_id: "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        category: ModelCategory::VideoGeneration,
        summary: "Wan 2.2 TI2V 5B · 720p T2V/I2V video",
        size_hint: "~11 GB",
    },
    SuggestedModel {
        repo_id: "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit",
        category: ModelCategory::AudioGeneration,
        summary: "Qwen3-TTS MLX (8-bit) · expressive speech & voice cloning",
        size_hint: "~1.2 GB",
    },
    SuggestedModel {
        repo_id: "mlx-community/stable-audio-3-small-sfx",
        category: ModelCategory::AudioGeneration,
        summary: "Stable Audio MLX · native SFX & ambience",
        size_hint: "~1.5 GB",
    },
    SuggestedModel {
        repo_id: "ByteDance-Seed/SeedVR2-3B",
        category: ModelCategory::PostProcessing,
        summary: "SeedVR2 3B · native MLX diffusion video upscaler (`mflux`)",
        size_hint: "~6 GB",
    },
    SuggestedModel {
        repo_id: "Kim2091/UltraSharp",
        category: ModelCategory::PostProcessing,
        summary: "4x-UltraSharp · high-detail realistic video upscaler",
        size_hint: "~67 MB",
    },
];

/// Returns curated, ungated (no HF login required) model suggestions for `tier` tailored to `backend`.
/// On Apple Silicon (`GpuBackend::Mps`), prioritizes native MLX quantized image, video, audio, and
/// SeedVR2 checkpoints alongside unified-memory-friendly picks.
pub fn suggested_models_for_hardware(
    tier: HardwareTier,
    backend: GpuBackend,
) -> &'static [SuggestedModel] {
    if backend == GpuBackend::Mps {
        return match tier {
            HardwareTier::Unsupported => UNSUPPORTED_SUGGESTIONS,
            HardwareTier::LowVram => APPLE_LOW_VRAM_SUGGESTIONS,
            HardwareTier::MidVram => APPLE_MID_VRAM_SUGGESTIONS,
            HardwareTier::HighVram => APPLE_HIGH_VRAM_SUGGESTIONS,
            HardwareTier::Workstation => APPLE_WORKSTATION_SUGGESTIONS,
        };
    }
    suggested_models_for_tier(tier)
}

/// Returns curated, ungated (no HF login required) model suggestions for `tier`.
/// Every tier includes at least one Image Generation model and one Text (Local Inference) model.
pub fn suggested_models_for_tier(tier: HardwareTier) -> &'static [SuggestedModel] {
    match tier {
        HardwareTier::Unsupported => UNSUPPORTED_SUGGESTIONS,
        HardwareTier::LowVram => LOW_VRAM_SUGGESTIONS,
        HardwareTier::MidVram => MID_VRAM_SUGGESTIONS,
        HardwareTier::HighVram => HIGH_VRAM_SUGGESTIONS,
        HardwareTier::Workstation => WORKSTATION_SUGGESTIONS,
    }
}

/// Resolves which `HardwareTier` to display given the active filter and optional detected tier.
pub fn resolve_suggested_tier(
    filter: SuggestedTierFilter,
    detected: Option<HardwareTier>,
) -> Option<HardwareTier> {
    match filter {
        SuggestedTierFilter::None => None,
        SuggestedTierFilter::Auto => Some(detected.unwrap_or(HardwareTier::Unsupported)),
        SuggestedTierFilter::Tier(tier) => Some(tier),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hf::cache::classify_model;

    #[test]
    fn every_tier_suggests_at_least_one_image_and_one_text_ungated_model() {
        let all_tiers = [
            HardwareTier::Unsupported,
            HardwareTier::LowVram,
            HardwareTier::MidVram,
            HardwareTier::HighVram,
            HardwareTier::Workstation,
        ];

        for backend in [GpuBackend::Cuda, GpuBackend::Mps] {
            for tier in all_tiers {
                let models = suggested_models_for_hardware(tier, backend);
                assert!(
                    models
                        .iter()
                        .any(|m| m.category == ModelCategory::ImageGeneration),
                    "tier {tier:?} ({backend:?}) must include at least 1 image model"
                );
                assert!(
                    models
                        .iter()
                        .any(|m| m.category == ModelCategory::LocalInference),
                    "tier {tier:?} ({backend:?}) must include at least 1 text model"
                );
                assert!(
                    models
                        .iter()
                        .any(|m| m.category == ModelCategory::AudioGeneration),
                    "tier {tier:?} ({backend:?}) must include at least 1 audio model"
                );
                for m in models {
                    assert_eq!(
                        classify_model(m.repo_id, &[]),
                        m.category,
                        "cache classifier should agree with suggested category for `{}`",
                        m.repo_id
                    );
                    assert!(
                        crate::models::detect_supported_repo_id(m.repo_id).is_some()
                            || m.category == ModelCategory::LocalInference,
                        "suggested model `{}` should be recognized as supported",
                        m.repo_id
                    );
                }
            }
        }
    }

    #[test]
    fn default_filter_is_none_and_auto_tracks_detected_tier() {
        assert_eq!(SuggestedTierFilter::default(), SuggestedTierFilter::None);
        assert_eq!(
            resolve_suggested_tier(SuggestedTierFilter::None, Some(HardwareTier::MidVram)),
            None
        );
        assert_eq!(
            resolve_suggested_tier(SuggestedTierFilter::Auto, Some(HardwareTier::HighVram)),
            Some(HardwareTier::HighVram)
        );
        assert_eq!(
            resolve_suggested_tier(SuggestedTierFilter::Auto, None),
            Some(HardwareTier::Unsupported)
        );
        assert_eq!(
            resolve_suggested_tier(
                SuggestedTierFilter::Tier(HardwareTier::LowVram),
                Some(HardwareTier::Workstation),
            ),
            Some(HardwareTier::LowVram)
        );
    }
}
