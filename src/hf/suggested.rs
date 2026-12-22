//! Hardware-aware catalog of open-weight, ungated Hugging Face models that require
//! no Hugging Face login to download.

use crate::hardware::HardwareTier;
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
    SuggestedModel {
        repo_id: "ByteDance-Seed/SeedVR2-3B",
        category: ModelCategory::PostProcessing,
        summary: "SeedVR2-3B · temporal diffusion video super-resolution",
        size_hint: "~6 GB",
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
        repo_id: "ByteDance-Seed/SeedVR2-3B",
        category: ModelCategory::PostProcessing,
        summary: "SeedVR2-3B · temporal diffusion video super-resolution",
        size_hint: "~6 GB",
    },
    SuggestedModel {
        repo_id: "JunhaoZhuang/FlashVSR-v1.1",
        category: ModelCategory::PostProcessing,
        summary: "FlashVSR v1.1 · streaming 1-step diffusion VSR",
        size_hint: "~4 GB",
    },
    SuggestedModel {
        repo_id: "Kim2091/UltraSharp",
        category: ModelCategory::PostProcessing,
        summary: "4x-UltraSharp · high-detail realistic video upscaler",
        size_hint: "~67 MB",
    },
];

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

        for tier in all_tiers {
            let models = suggested_models_for_tier(tier);
            assert!(
                models
                    .iter()
                    .any(|m| m.category == ModelCategory::ImageGeneration),
                "tier {tier:?} must include at least 1 image model"
            );
            assert!(
                models
                    .iter()
                    .any(|m| m.category == ModelCategory::LocalInference),
                "tier {tier:?} must include at least 1 text model"
            );
            assert!(
                models
                    .iter()
                    .any(|m| m.category == ModelCategory::AudioGeneration),
                "tier {tier:?} must include at least 1 audio model"
            );
            for m in models {
                assert_eq!(
                    classify_model(m.repo_id, &[]),
                    m.category,
                    "cache classifier should agree with suggested category for `{}`",
                    m.repo_id
                );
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
