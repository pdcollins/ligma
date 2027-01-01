//! Work item schema, model adapter capabilities, tuning parameters, and queue snapshots.

use super::sanitize_name_for_output;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkItemKind {
    ImageGenerate,
    VideoGenerate,
    AudioGenerate,
    VideoConcat,
    LoraTrain,
    CharacterDataset,
    Story,
}

impl WorkItemKind {
    pub fn badge(self) -> &'static str {
        match self {
            WorkItemKind::ImageGenerate => "IMG",
            WorkItemKind::VideoGenerate => "VID",
            WorkItemKind::AudioGenerate => "AUD",
            WorkItemKind::VideoConcat => "CAT",
            WorkItemKind::LoraTrain => "LORA",
            WorkItemKind::CharacterDataset => "CHAR",
            WorkItemKind::Story => "STORY",
        }
    }

    pub fn default_output_ext(self) -> &'static str {
        match self {
            WorkItemKind::ImageGenerate | WorkItemKind::CharacterDataset => "png",
            WorkItemKind::AudioGenerate => "wav",
            WorkItemKind::VideoGenerate | WorkItemKind::VideoConcat => "mp4",
            WorkItemKind::LoraTrain => "safetensors",
            WorkItemKind::Story => "json",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelAdapter {
    Flux3Klein,
    Flux2KleinKv,
    Flux2Dev,
    Flux1,
    Ideogram46,
    QwenImageEdit,
    QwenImage,
    ZImage,
    Sdxl,
    Sd35,
    Sd15,
    #[serde(rename = "hidream_i1", alias = "hi_dream_i1")]
    HiDreamI1,
    Wan22,
    #[serde(rename = "minimax_h3", alias = "mini_max_h3")]
    MiniMaxH3,
    LtxVideo,
    HunyuanVideo,
    #[serde(rename = "cogvideox", alias = "cog_video_x")]
    CogVideoX,
    StableAudio,
    #[serde(rename = "audioldm2", alias = "audio_ldm2")]
    AudioLdm2,
    #[serde(rename = "musicgen", alias = "music_gen")]
    MusicGen,
    #[serde(rename = "mmaudio", alias = "mm_audio")]
    MmAudio,
    HunyuanFoley,
    #[serde(rename = "tangoflux", alias = "tango_flux")]
    TangoFlux,
    Bark,
    MlxAudio,
    VideoConcat,
    VideoPostProcess,
    LoraTrain,
    Story,
    Mock,
}

/// Describes which parameters a specific model adapter actually uses so Simple mode and
/// the workspace tree only surface controls relevant to that model/generation kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelCapabilities {
    pub uses_prompt: bool,
    pub uses_negative_prompt: bool,
    pub uses_prompt_format: bool,
    pub uses_seed_steps_size: bool,
    pub uses_steps: bool,
    pub uses_guidance_scale: bool,
    pub uses_guidance_scale_2: bool,
    pub uses_true_cfg_scale: bool,
    pub uses_flow_shift: bool,
    pub uses_scheduler: bool,
    pub uses_strength: bool,
    pub uses_video_timing: bool,
    pub uses_drop_first_frame: bool,
    pub uses_num_images: bool,
    pub uses_gguf_file: bool,
    pub uses_lora_weights: bool,
    pub uses_max_reference_dim: bool,
    pub is_audio_model: bool,
    pub is_video_conditioned_audio: bool,
    pub uses_audio_temperature: bool,
    pub uses_audio_top_k: bool,
    pub uses_voice_preset: bool,
    pub uses_post_process: bool,
    pub uses_lora_train: bool,
}

impl ModelCapabilities {
    const fn base() -> Self {
        Self {
            uses_prompt: false,
            uses_negative_prompt: false,
            uses_prompt_format: false,
            uses_seed_steps_size: false,
            uses_steps: false,
            uses_guidance_scale: false,
            uses_guidance_scale_2: false,
            uses_true_cfg_scale: false,
            uses_flow_shift: false,
            uses_scheduler: false,
            uses_strength: false,
            uses_video_timing: false,
            uses_drop_first_frame: false,
            uses_num_images: false,
            uses_gguf_file: false,
            uses_lora_weights: false,
            uses_max_reference_dim: false,
            is_audio_model: false,
            is_video_conditioned_audio: false,
            uses_audio_temperature: false,
            uses_audio_top_k: false,
            uses_voice_preset: false,
            uses_post_process: false,
            uses_lora_train: false,
        }
    }
}

impl ModelAdapter {
    /// Returns true if this adapter is compatible with `kind` (so persisted `detected_adapter`
    /// values for custom-named fine-tunes are preserved at execution time instead of clobbered).
    pub fn is_valid_for_kind(self, kind: WorkItemKind) -> bool {
        if self == ModelAdapter::Mock {
            return true;
        }
        match kind {
            WorkItemKind::VideoConcat => self == ModelAdapter::VideoConcat,
            WorkItemKind::LoraTrain => self == ModelAdapter::LoraTrain,
            WorkItemKind::Story => self == ModelAdapter::Story,
            WorkItemKind::VideoGenerate => matches!(
                self,
                ModelAdapter::Wan22
                    | ModelAdapter::MiniMaxH3
                    | ModelAdapter::LtxVideo
                    | ModelAdapter::HunyuanVideo
                    | ModelAdapter::CogVideoX
                    | ModelAdapter::VideoPostProcess
            ),
            WorkItemKind::AudioGenerate => matches!(
                self,
                ModelAdapter::StableAudio
                    | ModelAdapter::AudioLdm2
                    | ModelAdapter::MusicGen
                    | ModelAdapter::MmAudio
                    | ModelAdapter::HunyuanFoley
                    | ModelAdapter::TangoFlux
                    | ModelAdapter::Bark
                    | ModelAdapter::MlxAudio
            ),
            WorkItemKind::ImageGenerate | WorkItemKind::CharacterDataset => matches!(
                self,
                ModelAdapter::Flux3Klein
                    | ModelAdapter::Flux2KleinKv
                    | ModelAdapter::Flux2Dev
                    | ModelAdapter::Flux1
                    | ModelAdapter::Ideogram46
                    | ModelAdapter::QwenImageEdit
                    | ModelAdapter::QwenImage
                    | ModelAdapter::ZImage
                    | ModelAdapter::Sdxl
                    | ModelAdapter::Sd35
                    | ModelAdapter::Sd15
                    | ModelAdapter::HiDreamI1
            ),
        }
    }

    pub fn id(self) -> &'static str {
        match self {
            ModelAdapter::Flux3Klein => "flux3_klein",
            ModelAdapter::Flux2KleinKv => "flux2_klein_kv",
            ModelAdapter::Flux2Dev => "flux2_dev",
            ModelAdapter::Flux1 => "flux1",
            ModelAdapter::Ideogram46 => "ideogram46",
            ModelAdapter::QwenImageEdit => "qwen_image_edit",
            ModelAdapter::QwenImage => "qwen_image",
            ModelAdapter::ZImage => "z_image",
            ModelAdapter::Sdxl => "sdxl",
            ModelAdapter::Sd35 => "sd35",
            ModelAdapter::Sd15 => "sd15",
            ModelAdapter::HiDreamI1 => "hidream_i1",
            ModelAdapter::Wan22 => "wan22",
            ModelAdapter::MiniMaxH3 => "minimax_h3",
            ModelAdapter::LtxVideo => "ltx_video",
            ModelAdapter::HunyuanVideo => "hunyuan_video",
            ModelAdapter::CogVideoX => "cogvideox",
            ModelAdapter::StableAudio => "stable_audio",
            ModelAdapter::AudioLdm2 => "audioldm2",
            ModelAdapter::MusicGen => "musicgen",
            ModelAdapter::MmAudio => "mmaudio",
            ModelAdapter::HunyuanFoley => "hunyuan_foley",
            ModelAdapter::TangoFlux => "tangoflux",
            ModelAdapter::Bark => "bark",
            ModelAdapter::MlxAudio => "mlx_audio",
            ModelAdapter::VideoConcat => "video_concat",
            ModelAdapter::VideoPostProcess => "video_post_process",
            ModelAdapter::LoraTrain => "lora_train",
            ModelAdapter::Story => "story",
            ModelAdapter::Mock => "mock",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            ModelAdapter::Flux3Klein => "FLUX.3 Image Klein",
            ModelAdapter::Flux2KleinKv => "FLUX.2-klein",
            ModelAdapter::Flux2Dev => "FLUX.2-dev",
            ModelAdapter::Flux1 => "FLUX.1 / Kontext",
            ModelAdapter::Ideogram46 => "Ideogram 4.6",
            ModelAdapter::QwenImageEdit => "Qwen-Image-Edit",
            ModelAdapter::QwenImage => "Qwen-Image / 2.1",
            ModelAdapter::ZImage => "Z-Image / Turbo",
            ModelAdapter::Sdxl => "Stable Diffusion XL",
            ModelAdapter::Sd35 => "Stable Diffusion 3.5",
            ModelAdapter::Sd15 => "Stable Diffusion 1.5",
            ModelAdapter::HiDreamI1 => "HiDream-I1",
            ModelAdapter::Wan22 => "Wan 2.2 / 2.1 Video",
            ModelAdapter::MiniMaxH3 => "MiniMax-H3 (Video + Audio)",
            ModelAdapter::LtxVideo => "LTX-2 / LTX-Video",
            ModelAdapter::HunyuanVideo => "HunyuanVideo",
            ModelAdapter::CogVideoX => "CogVideoX",
            ModelAdapter::StableAudio => "Stable Audio Open",
            ModelAdapter::AudioLdm2 => "AudioLDM 2 / MusicLDM",
            ModelAdapter::MusicGen => "MusicGen",
            ModelAdapter::MmAudio => "MMAudio (V2A)",
            ModelAdapter::HunyuanFoley => "HunyuanVideo-Foley",
            ModelAdapter::TangoFlux => "TangoFlux",
            ModelAdapter::Bark => "Suno Bark",
            ModelAdapter::MlxAudio => "MLX Audio (Apple Silicon)",
            ModelAdapter::VideoConcat => "Video Concat (ffmpeg)",
            ModelAdapter::VideoPostProcess => "Video Post-Process",
            ModelAdapter::LoraTrain => "LoRA Trainer",
            ModelAdapter::Story => "Story Director (LLM)",
            ModelAdapter::Mock => "Mock (Test)",
        }
    }

    /// All media categories this adapter can serve (multi-function models like `MiniMax-H3`
    /// and `LTX-2.x` return both `VideoGeneration` and `AudioGeneration` so they appear in
    /// every applicable work item dropdown).
    pub fn supported_categories(self, model_id: &str) -> Vec<crate::hf::cache::ModelCategory> {
        use crate::hf::cache::ModelCategory;
        let lower = model_id.to_ascii_lowercase();
        match self {
            ModelAdapter::Flux3Klein
            | ModelAdapter::Flux2KleinKv
            | ModelAdapter::Flux2Dev
            | ModelAdapter::Flux1
            | ModelAdapter::Ideogram46
            | ModelAdapter::QwenImageEdit
            | ModelAdapter::QwenImage
            | ModelAdapter::ZImage
            | ModelAdapter::Sdxl
            | ModelAdapter::Sd35
            | ModelAdapter::Sd15
            | ModelAdapter::HiDreamI1 => vec![ModelCategory::ImageGeneration],
            ModelAdapter::MiniMaxH3 => vec![
                ModelCategory::VideoGeneration,
                ModelCategory::AudioGeneration,
            ],
            ModelAdapter::LtxVideo => {
                if lower.contains("ltx-2") || lower.contains("ltx2") || lower.contains("ltx_2") {
                    vec![
                        ModelCategory::VideoGeneration,
                        ModelCategory::AudioGeneration,
                    ]
                } else {
                    vec![ModelCategory::VideoGeneration]
                }
            }
            ModelAdapter::Wan22
            | ModelAdapter::HunyuanVideo
            | ModelAdapter::CogVideoX
            | ModelAdapter::VideoConcat => vec![ModelCategory::VideoGeneration],
            ModelAdapter::VideoPostProcess => vec![ModelCategory::PostProcessing],
            ModelAdapter::LoraTrain => vec![ModelCategory::ImageGeneration],
            ModelAdapter::Story => Vec::new(),
            ModelAdapter::StableAudio
            | ModelAdapter::AudioLdm2
            | ModelAdapter::MusicGen
            | ModelAdapter::MmAudio
            | ModelAdapter::HunyuanFoley
            | ModelAdapter::TangoFlux
            | ModelAdapter::Bark
            | ModelAdapter::MlxAudio => vec![ModelCategory::AudioGeneration],
            ModelAdapter::Mock => vec![
                ModelCategory::ImageGeneration,
                ModelCategory::VideoGeneration,
                ModelCategory::AudioGeneration,
            ],
        }
    }

    /// Infers the best audio adapter for a Hugging Face audio (or multi-modal audio-video) repo ID.
    pub fn infer_for_audio_model(model_id: &str) -> ModelAdapter {
        crate::models::infer_audio_adapter(model_id)
    }

    /// Infers the best adapter for a Hugging Face repo ID within a work item kind.
    pub fn infer_for_model(kind: WorkItemKind, model_id: &str) -> ModelAdapter {
        crate::models::infer_adapter_for_kind(kind, model_id)
    }

    pub fn capabilities(self, model_id: &str) -> ModelCapabilities {
        let lower = model_id.to_ascii_lowercase();
        let is_gguf = lower.contains("gguf");
        let is_dual_wan = lower.contains("a14b") || lower.contains("14b");
        let is_turbo = lower.contains("turbo") || lower.contains("schnell");
        let is_kontext = lower.contains("kontext");
        let is_qwen21 = lower.contains("2.1") || lower.contains("2_1");
        let is_hidream_distilled = lower.contains("dev") || lower.contains("fast");
        match self {
            ModelAdapter::Flux3Klein => {
                let is_base = lower.contains("base");
                ModelCapabilities {
                    uses_prompt: true,
                    uses_negative_prompt: is_base,
                    uses_seed_steps_size: true,
                    uses_steps: true,
                    uses_guidance_scale: is_base,
                    uses_num_images: true,
                    uses_gguf_file: is_gguf,
                    uses_lora_weights: true,
                    uses_max_reference_dim: true,
                    ..ModelCapabilities::base()
                }
            }
            ModelAdapter::Flux2KleinKv => {
                let is_base = lower.contains("base") && !lower.contains("kv");
                ModelCapabilities {
                    uses_prompt: true,
                    uses_negative_prompt: is_base,
                    uses_seed_steps_size: true,
                    uses_steps: true,
                    uses_guidance_scale: is_base,
                    uses_num_images: true,
                    uses_lora_weights: true,
                    uses_max_reference_dim: true,
                    ..ModelCapabilities::base()
                }
            }
            ModelAdapter::Flux2Dev => ModelCapabilities {
                uses_prompt: true,
                uses_seed_steps_size: true,
                uses_steps: true,
                uses_guidance_scale: true,
                uses_num_images: true,
                uses_lora_weights: true,
                uses_max_reference_dim: true,
                ..ModelCapabilities::base()
            },
            ModelAdapter::Flux1 => ModelCapabilities {
                uses_prompt: true,
                uses_seed_steps_size: true,
                uses_steps: true,
                uses_guidance_scale: !is_turbo,
                uses_strength: !is_kontext,
                uses_num_images: true,
                uses_gguf_file: is_gguf,
                uses_lora_weights: true,
                uses_max_reference_dim: true,
                ..ModelCapabilities::base()
            },
            ModelAdapter::Ideogram46 => ModelCapabilities {
                uses_prompt: true,
                uses_prompt_format: true,
                uses_seed_steps_size: true,
                uses_steps: true,
                uses_guidance_scale: true,
                uses_num_images: true,
                uses_lora_weights: true,
                uses_max_reference_dim: true,
                ..ModelCapabilities::base()
            },
            ModelAdapter::QwenImageEdit => ModelCapabilities {
                uses_prompt: true,
                uses_negative_prompt: true,
                uses_seed_steps_size: true,
                uses_steps: true,
                uses_true_cfg_scale: true,
                uses_gguf_file: is_gguf,
                uses_lora_weights: true,
                uses_max_reference_dim: true,
                ..ModelCapabilities::base()
            },
            ModelAdapter::QwenImage => ModelCapabilities {
                uses_prompt: true,
                uses_negative_prompt: !is_qwen21,
                uses_seed_steps_size: true,
                uses_steps: true,
                uses_true_cfg_scale: !is_qwen21,
                uses_num_images: true,
                uses_gguf_file: is_gguf && !is_qwen21,
                uses_lora_weights: true,
                uses_max_reference_dim: is_qwen21,
                ..ModelCapabilities::base()
            },
            ModelAdapter::ZImage => ModelCapabilities {
                uses_prompt: true,
                uses_negative_prompt: !is_turbo,
                uses_seed_steps_size: true,
                uses_steps: true,
                uses_guidance_scale: !is_turbo,
                uses_strength: true,
                uses_num_images: true,
                uses_lora_weights: true,
                uses_max_reference_dim: true,
                ..ModelCapabilities::base()
            },
            ModelAdapter::Sdxl | ModelAdapter::Sd15 => ModelCapabilities {
                uses_prompt: true,
                uses_negative_prompt: !is_turbo,
                uses_seed_steps_size: true,
                uses_steps: true,
                uses_guidance_scale: !is_turbo,
                uses_scheduler: true,
                uses_strength: true,
                uses_num_images: true,
                uses_lora_weights: true,
                uses_max_reference_dim: true,
                ..ModelCapabilities::base()
            },
            ModelAdapter::Sd35 => ModelCapabilities {
                uses_prompt: true,
                uses_negative_prompt: !is_turbo,
                uses_seed_steps_size: true,
                uses_steps: true,
                uses_guidance_scale: !is_turbo,
                uses_flow_shift: true,
                uses_strength: true,
                uses_num_images: true,
                uses_gguf_file: is_gguf,
                uses_lora_weights: true,
                uses_max_reference_dim: true,
                ..ModelCapabilities::base()
            },
            ModelAdapter::HiDreamI1 => ModelCapabilities {
                uses_prompt: true,
                uses_negative_prompt: !is_hidream_distilled,
                uses_seed_steps_size: true,
                uses_steps: true,
                uses_guidance_scale: !is_hidream_distilled,
                uses_num_images: true,
                uses_lora_weights: true,
                ..ModelCapabilities::base()
            },
            ModelAdapter::Wan22 => ModelCapabilities {
                uses_prompt: true,
                uses_negative_prompt: true,
                uses_seed_steps_size: true,
                uses_steps: true,
                uses_guidance_scale: true,
                uses_guidance_scale_2: is_dual_wan,
                uses_flow_shift: true,
                uses_scheduler: true,
                uses_video_timing: true,
                uses_drop_first_frame: true,
                uses_gguf_file: is_gguf,
                uses_lora_weights: true,
                ..ModelCapabilities::base()
            },
            ModelAdapter::MiniMaxH3 => ModelCapabilities {
                uses_prompt: true,
                uses_seed_steps_size: true,
                uses_steps: true,
                uses_video_timing: true,
                uses_drop_first_frame: true,
                uses_lora_weights: true,
                is_audio_model: true,
                is_video_conditioned_audio: true,
                ..ModelCapabilities::base()
            },
            ModelAdapter::LtxVideo => {
                let is_ltx2 =
                    lower.contains("ltx-2") || lower.contains("ltx2") || lower.contains("ltx_2");
                ModelCapabilities {
                    uses_prompt: true,
                    uses_negative_prompt: true,
                    uses_seed_steps_size: true,
                    uses_steps: true,
                    uses_guidance_scale: true,
                    uses_video_timing: true,
                    uses_drop_first_frame: true,
                    uses_lora_weights: true,
                    is_audio_model: is_ltx2,
                    is_video_conditioned_audio: is_ltx2,
                    ..ModelCapabilities::base()
                }
            }
            ModelAdapter::HunyuanVideo => {
                let is_15 = lower.contains("1.5") || lower.contains("1_5");
                ModelCapabilities {
                    uses_prompt: true,
                    uses_negative_prompt: is_15,
                    uses_seed_steps_size: true,
                    uses_steps: true,
                    uses_guidance_scale: !is_15,
                    uses_video_timing: true,
                    uses_drop_first_frame: true,
                    uses_lora_weights: !is_15,
                    ..ModelCapabilities::base()
                }
            }
            ModelAdapter::CogVideoX => ModelCapabilities {
                uses_prompt: true,
                uses_negative_prompt: true,
                uses_seed_steps_size: true,
                uses_steps: true,
                uses_guidance_scale: true,
                uses_video_timing: true,
                uses_drop_first_frame: true,
                uses_lora_weights: true,
                ..ModelCapabilities::base()
            },
            ModelAdapter::StableAudio => ModelCapabilities {
                uses_prompt: true,
                uses_negative_prompt: true,
                uses_steps: true,
                uses_guidance_scale: true,
                is_audio_model: true,
                ..ModelCapabilities::base()
            },
            ModelAdapter::AudioLdm2 => ModelCapabilities {
                uses_prompt: true,
                uses_negative_prompt: true,
                uses_steps: true,
                uses_guidance_scale: true,
                is_audio_model: true,
                ..ModelCapabilities::base()
            },
            ModelAdapter::MusicGen => ModelCapabilities {
                uses_prompt: true,
                uses_guidance_scale: true,
                is_audio_model: true,
                uses_audio_temperature: true,
                uses_audio_top_k: true,
                ..ModelCapabilities::base()
            },
            ModelAdapter::MmAudio | ModelAdapter::HunyuanFoley => ModelCapabilities {
                uses_prompt: true,
                uses_negative_prompt: true,
                uses_steps: true,
                uses_guidance_scale: true,
                is_audio_model: true,
                is_video_conditioned_audio: true,
                ..ModelCapabilities::base()
            },
            ModelAdapter::TangoFlux => ModelCapabilities {
                uses_prompt: true,
                uses_steps: true,
                uses_guidance_scale: true,
                is_audio_model: true,
                ..ModelCapabilities::base()
            },
            ModelAdapter::Bark => ModelCapabilities {
                uses_prompt: true,
                is_audio_model: true,
                uses_audio_temperature: true,
                uses_voice_preset: true,
                ..ModelCapabilities::base()
            },
            ModelAdapter::MlxAudio => {
                let is_music = lower.contains("music");
                ModelCapabilities {
                    uses_prompt: true,
                    is_audio_model: true,
                    uses_audio_temperature: true,
                    uses_voice_preset: !is_music,
                    ..ModelCapabilities::base()
                }
            }
            ModelAdapter::VideoConcat => ModelCapabilities::base(),
            ModelAdapter::VideoPostProcess => ModelCapabilities {
                uses_post_process: true,
                ..ModelCapabilities::base()
            },
            ModelAdapter::LoraTrain => ModelCapabilities {
                uses_lora_train: true,
                ..ModelCapabilities::base()
            },
            ModelAdapter::Story => ModelCapabilities::base(),
            ModelAdapter::Mock => ModelCapabilities {
                uses_prompt: true,
                uses_seed_steps_size: true,
                uses_steps: true,
                ..ModelCapabilities::base()
            },
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptFormat {
    #[default]
    Plain,
    IdeogramJson,
}

impl PromptFormat {
    pub fn label(self) -> &'static str {
        match self {
            PromptFormat::Plain => "Plain Text",
            PromptFormat::IdeogramJson => "Ideogram JSON",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputRole {
    #[default]
    Reference,
    Anchor,
    FirstFrame,
    LastFrame,
    VideoClip,
    AudioReference,
    TrainingSample,
    Lora,
}

impl InputRole {
    pub fn label(self) -> &'static str {
        match self {
            InputRole::Reference => "Reference",
            InputRole::Anchor => "Anchor",
            InputRole::FirstFrame => "First Frame",
            InputRole::LastFrame => "Last Frame",
            InputRole::VideoClip => "Video Clip",
            InputRole::AudioReference => "Audio Ref",
            InputRole::TrainingSample => "Training Image",
            InputRole::Lora => "LoRA",
        }
    }
}

/// How generated audio combines with any audio already present in the rendered video (e.g. LTX-2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioMixMode {
    #[default]
    Replace,
    Mix,
}

impl AudioMixMode {
    pub fn label(self) -> &'static str {
        match self {
            AudioMixMode::Replace => "Replace Video Audio",
            AudioMixMode::Mix => "Mix with Video Audio",
        }
    }
}

/// Audio-model-specific tuning parameters. Video-derivable parameters (duration, fps, resolution)
/// are intentionally omitted from Simple Tuning and inferred automatically from the rendered video.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AudioTuning {
    pub seed: u64,
    pub steps: u32,
    pub guidance_scale: Option<f32>,
    pub temperature: Option<f32>,
    pub top_k: Option<u32>,
    pub audio_strength: Option<f32>,
    pub voice_preset: Option<String>,
    pub mix_mode: AudioMixMode,
    pub gain_db: f32,
    /// Optional power-user override (Advanced JSON only); `None` auto-matches the rendered video duration.
    pub duration_override_s: Option<f32>,
    pub extra: BTreeMap<String, serde_json::Value>,
}

impl Default for AudioTuning {
    fn default() -> Self {
        Self {
            seed: 42,
            steps: 100,
            guidance_scale: Some(3.5),
            temperature: None,
            top_k: None,
            audio_strength: None,
            voice_preset: None,
            mix_mode: AudioMixMode::Replace,
            gain_db: 0.0,
            duration_override_s: None,
            extra: BTreeMap::new(),
        }
    }
}

/// Post-video audio generation configuration embedded inside a `VideoGenerate` `WorkItem`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VideoAudioConfig {
    pub enabled: bool,
    pub adapter: ModelAdapter,
    pub model_id: String,
    pub prompt: String,
    pub negative_prompt: String,
    pub expanded_prompt: Option<String>,
    pub expanded_negative_prompt: Option<String>,
    pub expanded_source_hash: Option<String>,
    pub expand_prompt: bool,
    pub expand_negative_prompt: bool,
    pub inputs: Vec<WorkInput>,
    pub input_descriptions: Vec<String>,
    pub input_description_hashes: Vec<String>,
    pub tuning: AudioTuning,
}

impl Default for VideoAudioConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            adapter: ModelAdapter::AudioLdm2,
            model_id: "cvssp/audioldm2-large".to_owned(),
            prompt: String::new(),
            negative_prompt: "low quality, muffled, distortion, static noise".to_owned(),
            expanded_prompt: None,
            expanded_negative_prompt: None,
            expanded_source_hash: None,
            expand_prompt: false,
            expand_negative_prompt: true,
            inputs: Vec::new(),
            input_descriptions: Vec::new(),
            input_description_hashes: Vec::new(),
            tuning: AudioTuning::default(),
        }
    }
}

impl VideoAudioConfig {
    /// Returns true when an audio model has been explicitly selected for this audio sub-item.
    pub fn has_model_selected(&self) -> bool {
        !self.model_id.trim().is_empty()
    }

    /// Returns the active audio adapter, preserving a valid persisted adapter (including
    /// `detected_adapter` for custom-named fine-tunes) and only re-inferring from `model_id`
    /// if the persisted adapter is not audio-capable.
    pub fn effective_adapter(&self) -> ModelAdapter {
        if self.adapter == ModelAdapter::Mock
            || self.adapter.capabilities(&self.model_id).is_audio_model
        {
            self.adapter
        } else {
            ModelAdapter::infer_for_audio_model(&self.model_id)
        }
    }

    pub fn capabilities(&self) -> ModelCapabilities {
        self.effective_adapter().capabilities(&self.model_id)
    }

    pub fn input_description(&self, idx: usize) -> &str {
        self.input_descriptions
            .get(idx)
            .map(String::as_str)
            .unwrap_or("")
    }

    pub fn set_input_description(&mut self, idx: usize, desc: String) {
        self.set_input_description_with_hash(idx, desc, String::new());
    }

    pub fn set_input_description_with_hash(
        &mut self,
        idx: usize,
        desc: String,
        source_hash: String,
    ) {
        if idx >= self.inputs.len() {
            return;
        }
        if self.input_descriptions.len() <= idx {
            self.input_descriptions.resize(idx + 1, String::new());
        }
        if self.input_description_hashes.len() <= idx {
            self.input_description_hashes.resize(idx + 1, String::new());
        }
        self.input_description_hashes[idx] = source_hash;
        if self.input_descriptions[idx] != desc {
            self.input_descriptions[idx] = desc;
            self.expanded_prompt = None;
            self.expanded_negative_prompt = None;
            self.expanded_source_hash = None;
        }
    }

    pub fn remove_input(&mut self, idx: usize) {
        if idx < self.inputs.len() {
            self.inputs.remove(idx);
            if idx < self.input_descriptions.len() {
                self.input_descriptions.remove(idx);
            }
            if idx < self.input_description_hashes.len() {
                self.input_description_hashes.remove(idx);
            }
            self.expanded_prompt = None;
            self.expanded_negative_prompt = None;
            self.expanded_source_hash = None;
        }
    }

    pub fn composite_prompt(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        for idx in 0..self.inputs.len() {
            let d = self.input_description(idx).trim();
            if !d.is_empty() {
                parts.push(d.to_owned());
            }
        }
        let base = self.prompt.trim();
        if !base.is_empty() {
            parts.push(base.to_owned());
        }
        parts.join("\n\n")
    }

    /// Returns whether CFG is actively evaluating `negative_prompt` for this audio config.
    pub fn effective_supports_negative(&self) -> bool {
        let eff = self.effective_adapter();
        let caps = eff.capabilities(&self.model_id);
        if !caps.uses_negative_prompt {
            return false;
        }
        if !caps.uses_guidance_scale {
            return true;
        }
        self.tuning.guidance_scale.unwrap_or(3.5) > 1.0
    }

    pub fn expansion_fingerprint(&self, video_prompt: &str, llm_model_id: &str) -> String {
        let mut h: u64 = super::FNV1A_64_OFFSET_BASIS;
        let mix = super::fnv1a_64_mix_field;
        let eff = self.effective_adapter();
        mix(&mut h, b"audio");
        mix(&mut h, video_prompt.trim().as_bytes());
        mix(&mut h, self.composite_prompt().as_bytes());
        mix(&mut h, self.negative_prompt.as_bytes());
        for inp in &self.inputs {
            match inp {
                WorkInput::AssetFile { path, role } => {
                    mix(&mut h, b"asset");
                    mix(&mut h, path.as_bytes());
                    mix(&mut h, role.label().as_bytes());
                }
                WorkInput::WorkItemOutput { work_item_id, role } => {
                    mix(&mut h, b"upstream");
                    mix(&mut h, work_item_id.as_bytes());
                    mix(&mut h, role.label().as_bytes());
                }
                WorkInput::OutputRef { output_id, role } => {
                    mix(&mut h, b"output_ref");
                    mix(&mut h, output_id.as_bytes());
                    mix(&mut h, role.label().as_bytes());
                }
            }
        }
        mix(&mut h, self.model_id.as_bytes());
        mix(&mut h, eff.id().as_bytes());
        mix(
            &mut h,
            if self.effective_supports_negative() {
                b"neg_active:1"
            } else {
                b"neg_active:0"
            },
        );
        if let Some(dur) = self.tuning.duration_override_s.filter(|&d| d > 0.2) {
            let tenths = (dur * 10.0).round() as u32;
            mix(&mut h, b"dur:");
            mix(&mut h, &tenths.to_le_bytes());
        }
        if let Some(vp) = self
            .tuning
            .voice_preset
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            mix(&mut h, b"voice:");
            mix(&mut h, vp.as_bytes());
        }
        mix(&mut h, b"mix:");
        mix(&mut h, self.tuning.mix_mode.label().as_bytes());
        mix(
            &mut h,
            if self.expand_negative_prompt {
                b"1"
            } else {
                b"0"
            },
        );
        mix(&mut h, llm_model_id.as_bytes());
        format!("{h:016x}")
    }

    pub fn needs_prompt_expansion(&self, video_prompt: &str, llm_model_id: &str) -> bool {
        if !self.enabled || !self.expand_prompt {
            return false;
        }
        let Some(existing) = self.expanded_prompt.as_deref() else {
            return true;
        };
        if existing.trim().is_empty() {
            return true;
        }
        let fp = self.expansion_fingerprint(video_prompt, llm_model_id);
        self.expanded_source_hash.as_deref() != Some(fp.as_str())
    }

    /// Updates `model_id`, resolves `adapter`, and resets step/guidance defaults to match the model
    /// (including intra-adapter variant switches such as `stable-audio-open-1.0` <-> `-small`).
    #[cfg(test)]
    pub fn select_model(&mut self, model_id: String) {
        self.select_model_with_adapter(model_id, None);
    }

    pub fn select_model_with_adapter(
        &mut self,
        model_id: String,
        detected_adapter: Option<ModelAdapter>,
    ) {
        let next_adapter = detected_adapter
            .filter(|a| *a == ModelAdapter::Mock || a.capabilities(&model_id).is_audio_model)
            .unwrap_or_else(|| ModelAdapter::infer_for_audio_model(&model_id));
        let model_changed = self.model_id != model_id || self.adapter != next_adapter;
        let lower = model_id.to_ascii_lowercase();
        self.model_id = model_id;
        self.adapter = next_adapter;
        if model_changed {
            self.tuning = AudioTuning::default();
            let (_, _, default_audio_steps) =
                crate::workspace::audio_steps_range(next_adapter, &self.model_id);
            self.tuning.steps = default_audio_steps;
            match next_adapter {
                ModelAdapter::StableAudio => {
                    self.tuning.guidance_scale = Some(7.0);
                }
                ModelAdapter::AudioLdm2 => {
                    self.tuning.guidance_scale =
                        Some(if lower.contains("musicldm") { 2.0 } else { 3.5 });
                }
                ModelAdapter::MusicGen => {
                    self.tuning.guidance_scale = Some(3.0);
                    self.tuning.temperature = Some(1.0);
                    self.tuning.top_k = Some(250);
                }
                ModelAdapter::MmAudio | ModelAdapter::TangoFlux => {
                    self.tuning.guidance_scale = Some(4.5);
                }
                ModelAdapter::HunyuanFoley => {
                    self.tuning.guidance_scale = Some(4.5);
                }
                ModelAdapter::MiniMaxH3 => {
                    self.tuning.guidance_scale = None;
                }
                ModelAdapter::LtxVideo => {
                    self.tuning.guidance_scale = Some(3.0);
                }
                ModelAdapter::Bark => {
                    self.tuning.guidance_scale = None;
                    self.tuning.temperature = Some(0.7);
                }
                ModelAdapter::MlxAudio => {
                    self.tuning.guidance_scale = None;
                    self.tuning.temperature = Some(0.7);
                }
                ModelAdapter::Mock => {
                    self.tuning.guidance_scale = None;
                }
                _ => {}
            }
            self.expanded_prompt = None;
            self.expanded_negative_prompt = None;
            self.expanded_source_hash = None;
        }
    }

    pub fn matches_prior_run(&self, prior: &VideoAudioConfig) -> bool {
        if !self.enabled && !prior.enabled {
            return true;
        }
        self.enabled == prior.enabled
            && self.adapter == prior.adapter
            && self.model_id == prior.model_id
            && self.prompt == prior.prompt
            && self.negative_prompt == prior.negative_prompt
            && self.expand_prompt == prior.expand_prompt
            && self.expand_negative_prompt == prior.expand_negative_prompt
            && self.inputs == prior.inputs
            && self.input_descriptions == prior.input_descriptions
            && self.tuning == prior.tuning
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "source", rename_all = "snake_case")]
pub enum WorkInput {
    AssetFile {
        path: String,
        role: InputRole,
    },
    WorkItemOutput {
        work_item_id: String,
        role: InputRole,
    },
    /// Anchors directly to a specific historical `OutputRecord` by its immutable UUID so
    /// renaming that output file never breaks downstream work item inputs.
    OutputRef {
        output_id: String,
        role: InputRole,
    },
}

impl WorkInput {
    pub fn role(&self) -> InputRole {
        match self {
            WorkInput::AssetFile { role, .. }
            | WorkInput::WorkItemOutput { role, .. }
            | WorkInput::OutputRef { role, .. } => *role,
        }
    }

    pub fn with_role(&self, new_role: InputRole) -> Self {
        match self {
            WorkInput::AssetFile { path, .. } => WorkInput::AssetFile {
                path: path.clone(),
                role: new_role,
            },
            WorkInput::WorkItemOutput { work_item_id, .. } => WorkInput::WorkItemOutput {
                work_item_id: work_item_id.clone(),
                role: new_role,
            },
            WorkInput::OutputRef { output_id, .. } => WorkInput::OutputRef {
                output_id: output_id.clone(),
                role: new_role,
            },
        }
    }
}

fn default_lora_scale() -> f32 {
    1.0
}

fn default_auto_apply_trigger() -> bool {
    true
}

/// Structured LoRA adapter attachment for a work item (supports multi-LoRA stacking,
/// weight-file selection, per-LoRA strength scaling, Wan 2.2 dual-transformer targeting,
/// and unquoted trigger-word preservation/injection).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LoraConfig {
    /// Hugging Face repo ID or local `.safetensors` path.
    pub repo_id: String,
    /// Optional relative `.safetensors` / `.bin` filename inside the LoRA repo.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight_name: Option<String>,
    /// Adapter weight multiplier (`0.0`..=`2.0`, default `1.0`).
    #[serde(default = "default_lora_scale")]
    pub scale: f32,
    /// Optional target transformer for dual-transformer models (Wan 2.2 A14B:
    /// `"transformer"` high-noise or `"transformer_2"` low-noise).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    /// Optional unquoted trigger phrase (e.g. `wtrclr style`, `ohwx woman`) preserved during
    /// prompt expansion and automatically prepended at inference time when `auto_apply_trigger` is true.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trigger_word: Option<String>,
    /// When true, `trigger_word` is preserved verbatim (unquoted) during Local LLM prompt expansion
    /// and automatically prepended before generation if not already present in the prompt.
    #[serde(default = "default_auto_apply_trigger")]
    pub auto_apply_trigger: bool,
    /// Optional secondary concept trigger phrases discovered from `.safetensors` metadata
    /// (e.g. `wearing zqv9k boots` from Character Studio concept tags).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub secondary_triggers: Vec<String>,
    /// Subset of `secondary_triggers` explicitly toggled ON for this work item (prepended at
    /// inference time and preserved verbatim during Prompt Expansion).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub active_secondary_triggers: Vec<String>,
}

impl LoraConfig {
    pub fn new(repo_id: impl Into<String>) -> Self {
        Self {
            repo_id: repo_id.into(),
            weight_name: None,
            scale: 1.0,
            target: None,
            trigger_word: None,
            auto_apply_trigger: true,
            secondary_triggers: Vec::new(),
            active_secondary_triggers: Vec::new(),
        }
    }
}

/// Per-work-item model tuning parameters (seeds, steps, guidance, resolution, video timing).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelTuning {
    pub seed: u64,
    pub steps: u32,
    pub width: u32,
    pub height: u32,
    pub resize_output: Option<[u32; 2]>,
    pub guidance_scale: Option<f32>,
    pub guidance_scale_2: Option<f32>,
    pub true_cfg_scale: Option<f32>,
    pub flow_shift: Option<f32>,
    pub scheduler: Option<String>,
    #[serde(default)]
    pub strength: Option<f32>,
    pub num_frames: Option<u32>,
    pub fps: Option<u32>,
    pub drop_first_frame: bool,
    pub num_images_per_prompt: u32,
    pub gguf_file: Option<String>,
    /// Legacy single LoRA repo/path field (kept for backwards compatibility with older projects).
    pub lora_weights: Option<String>,
    /// Stacked LoRA adapter attachments (preferred over legacy `lora_weights`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub loras: Vec<LoraConfig>,
    pub max_reference_dim: Option<u32>,
    /// Standalone audio duration in seconds (`WorkItemKind::AudioGenerate`).
    #[serde(default)]
    pub duration_s: Option<f32>,
    /// Standalone audio sampling temperature (MusicGen / Bark).
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Standalone audio top-K token sampling (MusicGen).
    #[serde(default)]
    pub top_k: Option<u32>,
    /// Standalone audio reference conditioning strength (Stable Audio / MusicGen-Melody).
    #[serde(default)]
    pub audio_strength: Option<f32>,
    /// Standalone audio speaker voice preset (Suno Bark).
    #[serde(default)]
    pub voice_preset: Option<String>,
    /// Standalone video post-processing configuration (`ModelAdapter::VideoPostProcess`).
    #[serde(
        default,
        skip_serializing_if = "super::VideoPostProcessConfig::is_default"
    )]
    pub post_process: super::VideoPostProcessConfig,
    /// Multi-clip concatenation, transitions, and AI seam-stitching configuration
    /// (used by both `WorkItemKind::VideoConcat` and multi-clip `ModelAdapter::VideoPostProcess`).
    #[serde(default, skip_serializing_if = "super::ConcatConfig::is_default")]
    pub concat: super::ConcatConfig,
    /// Generalized LoRA training configuration (`WorkItemKind::LoraTrain`).
    #[serde(default, skip_serializing_if = "super::LoraTrainConfig::is_default")]
    pub lora_train: super::LoraTrainConfig,
    /// Character Consistency & LoRA Dataset Studio configuration (`WorkItemKind::CharacterDataset`).
    #[serde(
        default,
        skip_serializing_if = "super::CharacterDatasetConfig::is_default"
    )]
    pub character_dataset: super::CharacterDatasetConfig,
    /// Story Director prose & character synthesis configuration (`WorkItemKind::Story`).
    #[serde(default, skip_serializing_if = "super::StoryConfig::is_default")]
    pub story: super::StoryConfig,
    pub extra: BTreeMap<String, serde_json::Value>,
}

impl ModelTuning {
    /// Returns the active list of LoRA attachments, falling back cleanly to legacy
    /// `lora_weights` if `loras` is empty.
    pub fn effective_loras(&self) -> Vec<LoraConfig> {
        if !self.loras.is_empty() {
            return self.loras.clone();
        }
        if let Some(lw) = self
            .lora_weights
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return vec![LoraConfig::new(lw)];
        }
        Vec::new()
    }

    /// Returns active, non-empty, deduplicated unquoted LoRA trigger phrases whose
    /// `auto_apply_trigger` flag is enabled.
    pub fn active_lora_triggers(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for lora in self.effective_loras() {
            if lora.auto_apply_trigger
                && let Some(raw) = lora.trigger_word.as_deref()
            {
                let trimmed = raw.trim();
                if !trimmed.is_empty()
                    && !out
                        .iter()
                        .any(|existing| existing.eq_ignore_ascii_case(trimmed))
                {
                    out.push(trimmed.to_owned());
                }
            }
            for raw_sec in &lora.active_secondary_triggers {
                let trimmed = raw_sec.trim();
                if !trimmed.is_empty()
                    && !out
                        .iter()
                        .any(|existing| existing.eq_ignore_ascii_case(trimmed))
                {
                    out.push(trimmed.to_owned());
                }
            }
        }
        out
    }

    /// Returns all active LoRA triggers PLUS any known `secondary_triggers` that the user
    /// manually typed into `raw_prompt` (so Local LLM Prompt Expansion never drops or rewrites
    /// secondary accessory triggers even when their toggle chip is left off).
    pub fn preserved_lora_triggers_for_prompt(&self, raw_prompt: &str) -> Vec<String> {
        let mut out = self.active_lora_triggers();
        let lower_prompt = raw_prompt.to_ascii_lowercase();
        if lower_prompt.is_empty() {
            return out;
        }
        for lora in self.effective_loras() {
            for raw_sec in &lora.secondary_triggers {
                let trimmed = raw_sec.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let lower_sec = trimmed.to_ascii_lowercase();
                if lower_prompt.contains(&lower_sec)
                    && !out
                        .iter()
                        .any(|existing| existing.eq_ignore_ascii_case(trimmed))
                {
                    out.push(trimmed.to_owned());
                }
            }
        }
        out
    }
}

impl Default for ModelTuning {
    fn default() -> Self {
        Self {
            seed: 42,
            steps: 8,
            width: 1024,
            height: 1024,
            resize_output: None,
            guidance_scale: None,
            guidance_scale_2: None,
            true_cfg_scale: None,
            flow_shift: None,
            scheduler: None,
            strength: None,
            num_frames: None,
            fps: None,
            drop_first_frame: false,
            num_images_per_prompt: 1,
            gguf_file: None,
            lora_weights: None,
            loras: Vec::new(),
            max_reference_dim: None,
            duration_s: None,
            temperature: None,
            top_k: None,
            audio_strength: None,
            voice_preset: None,
            post_process: super::VideoPostProcessConfig::default(),
            concat: super::ConcatConfig::default(),
            lora_train: super::LoraTrainConfig::default(),
            character_dataset: super::CharacterDatasetConfig::default(),
            story: super::StoryConfig::default(),
            extra: BTreeMap::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WorkItem {
    pub id: String,
    pub name: String,
    pub description: String,
    pub kind: WorkItemKind,
    pub adapter: ModelAdapter,
    pub model_id: String,
    pub prompt: String,
    pub negative_prompt: String,
    pub expanded_prompt: Option<String>,
    pub expanded_negative_prompt: Option<String>,
    #[serde(default)]
    pub expanded_source_hash: Option<String>,
    pub prompt_format: PromptFormat,
    pub prompt_file: Option<String>,
    pub expand_prompt: bool,
    pub expand_negative_prompt: bool,
    pub inputs: Vec<WorkInput>,
    #[serde(default)]
    pub input_descriptions: Vec<String>,
    #[serde(default)]
    pub input_description_hashes: Vec<String>,
    pub tuning: ModelTuning,
    #[serde(default)]
    pub audio: VideoAudioConfig,
    pub output_path: String,
}

impl Default for WorkItem {
    fn default() -> Self {
        Self::new_image("wi-001", "Image 1")
    }
}

impl WorkItem {
    /// Returns true when this video work item is configured in Video Post-Process mode.
    pub fn is_video_post_process(&self) -> bool {
        self.kind == WorkItemKind::VideoGenerate && self.adapter == ModelAdapter::VideoPostProcess
    }

    /// Short tree pill badge (`IMG`, `VID`, `POST`, `AUD`, `CAT`).
    pub fn badge(&self) -> &'static str {
        if self.is_video_post_process() {
            "POST"
        } else {
            self.kind.badge()
        }
    }

    /// Returns true when a model is selected (or the item is a model-free `VideoConcat`, `Story`, or `VideoPostProcess`).
    pub fn has_model_selected(&self) -> bool {
        matches!(self.kind, WorkItemKind::VideoConcat | WorkItemKind::Story)
            || self.is_video_post_process()
            || !self.model_id.trim().is_empty()
    }

    /// Updates `model_id` and `adapter` cleanly, resetting all tuning parameters to the new
    /// model's defaults (seed, steps, resolution, video timing, guidance/CFG/flow-shift,
    /// scheduler, LoRA, GGUF file, Ideogram JSON format, and cached prompt expansions) so
    /// switching models never leaves stale or cross-model parameters behind.
    pub fn select_model(&mut self, model_id: String, detected_adapter: Option<ModelAdapter>) {
        let next_adapter = detected_adapter
            .filter(|a| a.is_valid_for_kind(self.kind))
            .unwrap_or_else(|| ModelAdapter::infer_for_model(self.kind, &model_id));
        let was_post_process = self.adapter == ModelAdapter::VideoPostProcess;
        let model_changed = self.model_id != model_id || self.adapter != next_adapter;
        let lower = model_id.to_ascii_lowercase();
        self.model_id = model_id;
        self.adapter = next_adapter;
        if !model_changed {
            return;
        }

        // Start from clean defaults so no previous model's overrides leak across switches.
        // Preserve `lora_train` / `character_dataset` parameters when switching models.
        let preserved_lora_train = if self.kind == WorkItemKind::LoraTrain {
            Some(self.tuning.lora_train.clone())
        } else {
            None
        };
        let preserved_character = if self.kind == WorkItemKind::CharacterDataset {
            Some(self.tuning.character_dataset.clone())
        } else {
            None
        };
        let preserved_story = if self.kind == WorkItemKind::Story {
            Some(self.tuning.story.clone())
        } else {
            None
        };
        let preserved_seed = self.tuning.seed;
        self.tuning = ModelTuning::default();

        match self.kind {
            WorkItemKind::AudioGenerate => {
                let (_, _, default_audio_steps) =
                    crate::workspace::audio_steps_range(next_adapter, &self.model_id);
                let (_, _, d_def) =
                    crate::workspace::audio_duration_range(next_adapter, &self.model_id);
                self.tuning.steps = default_audio_steps;
                self.tuning.duration_s = Some(d_def);
                match next_adapter {
                    ModelAdapter::StableAudio => {
                        self.tuning.guidance_scale = Some(7.0);
                    }
                    ModelAdapter::AudioLdm2 => {
                        self.tuning.guidance_scale =
                            Some(if lower.contains("musicldm") { 2.0 } else { 3.5 });
                    }
                    ModelAdapter::MusicGen => {
                        self.tuning.guidance_scale = Some(3.0);
                        self.tuning.temperature = Some(1.0);
                        self.tuning.top_k = Some(250);
                    }
                    ModelAdapter::MmAudio
                    | ModelAdapter::TangoFlux
                    | ModelAdapter::HunyuanFoley => {
                        self.tuning.guidance_scale = Some(4.5);
                    }
                    ModelAdapter::Bark | ModelAdapter::MlxAudio => {
                        self.tuning.temperature = Some(0.7);
                    }
                    _ => {}
                }
            }
            WorkItemKind::VideoGenerate => {
                if next_adapter == ModelAdapter::VideoPostProcess {
                    self.tuning.steps = 1;
                    self.tuning.post_process = super::VideoPostProcessConfig::from_preset(
                        super::PostProcessPreset::RealisticCinemaUpscale,
                    );
                    self.output_path = super::sync_video_output_extension(
                        &self.output_path,
                        self.tuning.post_process.encoding.codec,
                    );
                } else {
                    if was_post_process {
                        // Leaving Video Post-Process mode: restore `.mp4` container extension and
                        // drop post-process-only `VideoClip` inputs that generative adapters reject.
                        self.output_path = super::sync_video_output_extension(
                            &self.output_path,
                            super::VideoCodec::H264,
                        );
                        let mut kept_inputs = Vec::with_capacity(self.inputs.len());
                        let mut kept_descs = Vec::with_capacity(self.input_descriptions.len());
                        let mut kept_hashes =
                            Vec::with_capacity(self.input_description_hashes.len());
                        for (idx, inp) in self.inputs.drain(..).enumerate() {
                            if inp.role() != InputRole::VideoClip {
                                kept_inputs.push(inp);
                                if let Some(d) = self.input_descriptions.get(idx) {
                                    kept_descs.push(d.clone());
                                }
                                if let Some(h) = self.input_description_hashes.get(idx) {
                                    kept_hashes.push(h.clone());
                                }
                            }
                        }
                        self.inputs = kept_inputs;
                        self.input_descriptions = kept_descs;
                        self.input_description_hashes = kept_hashes;
                    }
                    let timing =
                        crate::workspace::video_timing_spec_for_model(next_adapter, &self.model_id);
                    let (_, _, default_steps) =
                        crate::workspace::steps_range_for_model(next_adapter, &self.model_id);
                    self.tuning.steps = default_steps;
                    self.tuning.num_frames = Some(timing.default_frames);
                    self.tuning.fps = Some(timing.default_fps);
                    match next_adapter {
                        ModelAdapter::Wan22 => {
                            // Standardize Wan 2.2 (TI2V-5B, I2V-A14B, Wan 2.1) to 1:1 Square
                            // matching the default image-model orientation for seamless I2V chaining.
                            self.tuning.width = 704;
                            self.tuning.height = 704;
                            self.tuning.guidance_scale = Some(3.5);
                            if lower.contains("a14b") || lower.contains("14b") {
                                self.tuning.guidance_scale_2 = Some(3.5);
                            }
                            let (_, _, default_shift) =
                                crate::workspace::flow_shift_range_for_model(
                                    next_adapter,
                                    &self.model_id,
                                    self.tuning.width,
                                    self.tuning.height,
                                );
                            self.tuning.flow_shift = Some(default_shift);
                            self.tuning.scheduler = Some("unipc".to_owned());
                        }
                        ModelAdapter::MiniMaxH3 => {
                            self.tuning.width = 1024;
                            self.tuning.height = 576;
                        }
                        ModelAdapter::LtxVideo => {
                            self.tuning.width = 832;
                            self.tuning.height = 480;
                            self.tuning.guidance_scale = Some(3.0);
                        }
                        ModelAdapter::HunyuanVideo => {
                            self.tuning.width = 848;
                            self.tuning.height = 480;
                        }
                        ModelAdapter::CogVideoX => {
                            self.tuning.width = 720;
                            self.tuning.height = 480;
                        }
                        _ => {
                            let (pw, ph) = crate::workspace::dimensions_for_preset(
                                next_adapter,
                                crate::workspace::AspectPreset::Landscape16x9,
                                crate::workspace::SizePreset::Medium,
                            );
                            self.tuning.width = pw;
                            self.tuning.height = ph;
                        }
                    }
                    if let Some(f) = self.tuning.num_frames {
                        self.tuning.num_frames =
                            Some(crate::models::snap_video_frames(next_adapter, f));
                    }
                    self.tuning.width =
                        crate::models::snap_dimension_to_grid(next_adapter, self.tuning.width);
                    self.tuning.height =
                        crate::models::snap_dimension_to_grid(next_adapter, self.tuning.height);
                }
            }
            WorkItemKind::ImageGenerate => {
                let (_, _, default_steps) =
                    crate::workspace::steps_range_for_model(next_adapter, &self.model_id);
                self.tuning.steps = default_steps;
                if next_adapter == ModelAdapter::Sd15 {
                    self.tuning.width = 512;
                    self.tuning.height = 512;
                } else {
                    self.tuning.width = 1024;
                    self.tuning.height = 1024;
                }
                self.tuning.width =
                    crate::models::snap_dimension_to_grid(next_adapter, self.tuning.width);
                self.tuning.height =
                    crate::models::snap_dimension_to_grid(next_adapter, self.tuning.height);
                let caps = next_adapter.capabilities(&self.model_id);
                if caps.uses_guidance_scale && next_adapter != ModelAdapter::Ideogram46 {
                    let (_, _, g_def) =
                        crate::workspace::guidance_range_for_model(next_adapter, &self.model_id);
                    self.tuning.guidance_scale = Some(g_def);
                }
                if caps.uses_true_cfg_scale {
                    self.tuning.true_cfg_scale = Some(crate::workspace::true_cfg_range().2);
                }
                if caps.uses_flow_shift {
                    let (_, _, fs_def) = crate::workspace::flow_shift_range_for_model(
                        next_adapter,
                        &self.model_id,
                        self.tuning.width,
                        self.tuning.height,
                    );
                    self.tuning.flow_shift = Some(fs_def);
                }
            }
            WorkItemKind::VideoConcat => {
                self.tuning.steps = 1;
                self.tuning.fps = Some(24);
            }
            WorkItemKind::Story => {
                let mut st = preserved_story.unwrap_or_default();
                st.sanitize();
                self.tuning.steps = 1;
                self.tuning.story = st;
            }
            WorkItemKind::LoraTrain => {
                self.tuning.seed = preserved_seed;
                let mut lt = preserved_lora_train.unwrap_or_default();
                let is_distilled =
                    lower.contains("kv") || lower.contains("schnell") || lower.contains("turbo");
                lt.sample_steps = if is_distilled { 4 } else { 20 };
                lt.sanitize();
                self.tuning.steps = lt.steps;
                self.tuning.lora_train = lt;
            }
            WorkItemKind::CharacterDataset => {
                self.tuning.seed = preserved_seed;
                let mut ch = preserved_character.unwrap_or_default();
                ch.sanitize();
                let profile =
                    super::CharacterModelProfile::resolve(next_adapter, &self.model_id, ch.domain);
                self.tuning.steps = profile.default_steps;
                self.tuning.guidance_scale = profile.default_guidance;
                self.tuning.true_cfg_scale = profile.default_true_cfg;
                self.tuning.max_reference_dim = Some(profile.default_max_ref_dim);
                self.tuning.character_dataset = ch;
            }
        }

        self.prompt_format = PromptFormat::Plain;
        self.expanded_prompt = None;
        self.expanded_negative_prompt = None;
        self.expanded_source_hash = None;
    }

    pub fn new_image(id: impl Into<String>, name: impl Into<String>) -> Self {
        let id = id.into();
        let name = name.into();
        let slug = sanitize_name_for_output(&name, &id);
        Self {
            id,
            name,
            description: String::new(),
            kind: WorkItemKind::ImageGenerate,
            adapter: ModelAdapter::Flux2KleinKv,
            model_id: "black-forest-labs/FLUX.2-klein-9b-kv".to_owned(),
            prompt: "Editorial portrait with natural lighting and crisp texture.".to_owned(),
            negative_prompt: String::new(),
            expanded_prompt: None,
            expanded_negative_prompt: None,
            expanded_source_hash: None,
            prompt_format: PromptFormat::Plain,
            prompt_file: None,
            expand_prompt: false,
            expand_negative_prompt: true,
            inputs: Vec::new(),
            input_descriptions: Vec::new(),
            input_description_hashes: Vec::new(),
            tuning: ModelTuning {
                seed: 42,
                steps: 4,
                width: 1024,
                height: 1024,
                ..ModelTuning::default()
            },
            audio: VideoAudioConfig::default(),
            output_path: format!("outputs/{slug}.png"),
        }
    }

    pub fn new_video(id: impl Into<String>, name: impl Into<String>) -> Self {
        let id = id.into();
        let name = name.into();
        let slug = sanitize_name_for_output(&name, &id);
        Self {
            id,
            name,
            description: String::new(),
            kind: WorkItemKind::VideoGenerate,
            adapter: ModelAdapter::Wan22,
            model_id: "Wan-AI/Wan2.2-TI2V-5B-Diffusers".to_owned(),
            prompt: "Subject breathes gently and blinks naturally. Locked-off static camera, zero camera movement. Natural lighting, realistic skin texture.".to_owned(),
            negative_prompt: "camera movement, zoom, pan, tilt, morphing outfit, CGI, plastic skin, blurry".to_owned(),
            expanded_prompt: None,
            expanded_negative_prompt: None,
            expanded_source_hash: None,
            prompt_format: PromptFormat::Plain,
            prompt_file: None,
            expand_prompt: false,
            expand_negative_prompt: true,
            inputs: Vec::new(),
            input_descriptions: Vec::new(),
            input_description_hashes: Vec::new(),
            tuning: ModelTuning {
                seed: 42,
                steps: 30,
                width: 704,
                height: 704,
                guidance_scale: Some(3.5),
                flow_shift: Some(3.5),
                scheduler: Some("unipc".to_owned()),
                num_frames: Some(121),
                fps: Some(24),
                ..ModelTuning::default()
            },
            audio: VideoAudioConfig::default(),
            output_path: format!("outputs/{slug}.mp4"),
        }
    }

    pub fn new_audio(id: impl Into<String>, name: impl Into<String>) -> Self {
        let id = id.into();
        let name = name.into();
        let slug = sanitize_name_for_output(&name, &id);
        Self {
            id,
            name,
            description: String::new(),
            kind: WorkItemKind::AudioGenerate,
            adapter: ModelAdapter::AudioLdm2,
            model_id: "cvssp/audioldm2-large".to_owned(),
            prompt: "Warm acoustic guitar strumming beside a softly crackling fireplace, intimate studio recording, natural room acoustics.".to_owned(),
            negative_prompt: "low quality, distortion, harsh clipping, metallic artifacts".to_owned(),
            expanded_prompt: None,
            expanded_negative_prompt: None,
            expanded_source_hash: None,
            prompt_format: PromptFormat::Plain,
            prompt_file: None,
            expand_prompt: false,
            expand_negative_prompt: true,
            inputs: Vec::new(),
            input_descriptions: Vec::new(),
            input_description_hashes: Vec::new(),
            tuning: ModelTuning {
                seed: 42,
                steps: 100,
                guidance_scale: Some(3.5),
                duration_s: Some(10.0),
                ..ModelTuning::default()
            },
            audio: VideoAudioConfig::default(),
            output_path: format!("outputs/{slug}.wav"),
        }
    }

    pub fn new_video_post_process(id: impl Into<String>, name: impl Into<String>) -> Self {
        let id = id.into();
        let name = name.into();
        let slug = sanitize_name_for_output(&name, &id);
        let post_process = super::VideoPostProcessConfig::from_preset(
            super::PostProcessPreset::RealisticCinemaUpscale,
        );
        let ext = post_process.encoding.codec.extension();
        Self {
            id,
            name,
            description: "Standalone video post-processing (upscale, interpolate, restore, polish)"
                .to_owned(),
            kind: WorkItemKind::VideoGenerate,
            adapter: ModelAdapter::VideoPostProcess,
            model_id: super::VIDEO_POST_PROCESS_MODEL_ID.to_owned(),
            prompt: String::new(),
            negative_prompt: String::new(),
            expand_negative_prompt: false,
            tuning: ModelTuning {
                steps: 1,
                post_process,
                ..ModelTuning::default()
            },
            output_path: format!("outputs/{slug}.{ext}"),
            ..Self::default()
        }
    }

    pub fn new_concat(id: impl Into<String>, name: impl Into<String>) -> Self {
        let id = id.into();
        let name = name.into();
        let slug = sanitize_name_for_output(&name, &id);
        Self {
            id,
            name,
            description: "Lossless ffmpeg concatenation of prior video clips".to_owned(),
            kind: WorkItemKind::VideoConcat,
            adapter: ModelAdapter::VideoConcat,
            model_id: "ffmpeg-concat".to_owned(),
            prompt: String::new(),
            negative_prompt: String::new(),
            expanded_prompt: None,
            expanded_negative_prompt: None,
            expanded_source_hash: None,
            prompt_format: PromptFormat::Plain,
            prompt_file: None,
            expand_prompt: false,
            expand_negative_prompt: false,
            inputs: Vec::new(),
            input_descriptions: Vec::new(),
            input_description_hashes: Vec::new(),
            tuning: ModelTuning {
                steps: 1,
                fps: Some(24),
                ..ModelTuning::default()
            },
            audio: VideoAudioConfig::default(),
            output_path: format!("outputs/{slug}.mp4"),
        }
    }

    pub fn new_character_dataset(id: impl Into<String>, name: impl Into<String>) -> Self {
        let id = id.into();
        let name = name.into();
        let slug = sanitize_name_for_output(&name, &id);
        let character_dataset = super::CharacterDatasetConfig::new_with_presets(
            name.clone(),
            super::CharacterDomainPreset::Photorealistic,
            super::CharacterPackSize::Standard20,
        );
        Self {
            id,
            name,
            description: "Synthesize a consistent multi-angle character dataset for LoRA training"
                .to_owned(),
            kind: WorkItemKind::CharacterDataset,
            adapter: ModelAdapter::Flux2KleinKv,
            model_id: String::new(),
            prompt: String::new(),
            negative_prompt: String::new(),
            expanded_prompt: None,
            expanded_negative_prompt: None,
            expanded_source_hash: None,
            prompt_format: PromptFormat::Plain,
            prompt_file: None,
            expand_prompt: false,
            expand_negative_prompt: false,
            inputs: Vec::new(),
            input_descriptions: Vec::new(),
            input_description_hashes: Vec::new(),
            tuning: ModelTuning {
                seed: 42,
                steps: 4,
                width: 1024,
                height: 1024,
                character_dataset,
                ..ModelTuning::default()
            },
            audio: VideoAudioConfig::default(),
            output_path: format!("outputs/{slug}.png"),
        }
    }

    pub fn new_story(id: impl Into<String>, name: impl Into<String>) -> Self {
        let id = id.into();
        let name = name.into();
        let slug = sanitize_name_for_output(&name, &id);
        Self {
            id,
            name,
            description:
                "Author rich story prose to synthesize a tailored Character Dataset via Local LLM"
                    .to_owned(),
            kind: WorkItemKind::Story,
            adapter: ModelAdapter::Story,
            model_id: String::new(),
            prompt: String::new(),
            negative_prompt: String::new(),
            expanded_prompt: None,
            expanded_negative_prompt: None,
            expanded_source_hash: None,
            prompt_format: PromptFormat::Plain,
            prompt_file: None,
            expand_prompt: false,
            expand_negative_prompt: false,
            inputs: Vec::new(),
            input_descriptions: Vec::new(),
            input_description_hashes: Vec::new(),
            tuning: ModelTuning {
                steps: 1,
                story: super::StoryConfig::default(),
                ..ModelTuning::default()
            },
            audio: VideoAudioConfig::default(),
            output_path: format!("outputs/{slug}.json"),
        }
    }

    pub fn new_lora_train(id: impl Into<String>, name: impl Into<String>) -> Self {
        let id = id.into();
        let name = name.into();
        let slug = sanitize_name_for_output(&name, &id);
        let lora_train = super::LoraTrainConfig::default();
        Self {
            id,
            name,
            description: "Train a custom LoRA adapter (.safetensors) from image inputs".to_owned(),
            kind: WorkItemKind::LoraTrain,
            adapter: ModelAdapter::LoraTrain,
            model_id: String::new(),
            prompt: String::new(),
            negative_prompt: String::new(),
            expanded_prompt: None,
            expanded_negative_prompt: None,
            expanded_source_hash: None,
            prompt_format: PromptFormat::Plain,
            prompt_file: None,
            expand_prompt: false,
            expand_negative_prompt: false,
            inputs: Vec::new(),
            input_descriptions: Vec::new(),
            input_description_hashes: Vec::new(),
            tuning: ModelTuning {
                seed: 42,
                steps: lora_train.steps,
                lora_train,
                ..ModelTuning::default()
            },
            audio: VideoAudioConfig::default(),
            output_path: format!("outputs/{slug}.safetensors"),
        }
    }
    /// Swaps two attached inputs along with their parallel Vision I2T descriptions and hashes.
    pub fn swap_inputs(&mut self, a: usize, b: usize) {
        if a == b || a >= self.inputs.len() || b >= self.inputs.len() {
            return;
        }
        let max_idx = a.max(b);
        if self.input_descriptions.len() <= max_idx {
            self.input_descriptions.resize(max_idx + 1, String::new());
        }
        if self.input_description_hashes.len() <= max_idx {
            self.input_description_hashes
                .resize(max_idx + 1, String::new());
        }
        self.inputs.swap(a, b);
        self.input_descriptions.swap(a, b);
        self.input_description_hashes.swap(a, b);
        self.expanded_prompt = None;
        self.expanded_negative_prompt = None;
        self.expanded_source_hash = None;
    }

    /// Updates an attached input's role (`FirstFrame`, `LastFrame`, `Reference`, etc.) and clears
    /// stale cached prompt expansions.
    pub fn set_input_role(&mut self, idx: usize, new_role: InputRole) {
        if let Some(inp) = self.inputs.get_mut(idx) {
            match inp {
                WorkInput::AssetFile { role, .. }
                | WorkInput::WorkItemOutput { role, .. }
                | WorkInput::OutputRef { role, .. } => {
                    if *role != new_role {
                        *role = new_role;
                        if idx < self.input_description_hashes.len() {
                            self.input_description_hashes[idx].clear();
                        }
                        self.expanded_prompt = None;
                        self.expanded_negative_prompt = None;
                        self.expanded_source_hash = None;
                    }
                }
            }
        }
    }

    pub fn input_description(&self, idx: usize) -> &str {
        self.input_descriptions
            .get(idx)
            .map(String::as_str)
            .unwrap_or("")
    }

    pub fn input_description_hash(&self, idx: usize) -> &str {
        self.input_description_hashes
            .get(idx)
            .map(String::as_str)
            .unwrap_or("")
    }

    pub fn set_input_description(&mut self, idx: usize, desc: String) {
        self.set_input_description_with_hash(idx, desc, String::new());
    }

    pub fn set_input_description_with_hash(
        &mut self,
        idx: usize,
        desc: String,
        source_hash: String,
    ) {
        if idx >= self.inputs.len() {
            return;
        }
        if self.input_descriptions.len() <= idx {
            self.input_descriptions.resize(idx + 1, String::new());
        }
        if self.input_description_hashes.len() <= idx {
            self.input_description_hashes.resize(idx + 1, String::new());
        }
        self.input_description_hashes[idx] = source_hash;
        if self.input_descriptions[idx] != desc {
            self.input_descriptions[idx] = desc;
            self.expanded_prompt = None;
            self.expanded_negative_prompt = None;
            self.expanded_source_hash = None;
        }
    }

    pub fn remove_input(&mut self, idx: usize) {
        if idx < self.inputs.len() {
            self.inputs.remove(idx);
            if idx < self.input_descriptions.len() {
                self.input_descriptions.remove(idx);
            }
            if idx < self.input_description_hashes.len() {
                self.input_description_hashes.remove(idx);
            }
            self.tuning
                .concat
                .prune_overrides_for_clip_count(self.inputs.len());
            self.expanded_prompt = None;
            self.expanded_negative_prompt = None;
            self.expanded_source_hash = None;
        }
    }

    pub fn move_input(&mut self, idx: usize, delta: isize) -> bool {
        let len = self.inputs.len();
        if idx >= len || len < 2 {
            return false;
        }
        let target = idx as isize + delta;
        if target < 0 || target as usize >= len {
            return false;
        }
        let dest = target as usize;
        self.inputs.swap(idx, dest);
        if self.input_descriptions.len() < len {
            self.input_descriptions.resize(len, String::new());
        }
        self.input_descriptions.swap(idx, dest);
        if self.input_description_hashes.len() < len {
            self.input_description_hashes.resize(len, String::new());
        }
        self.input_description_hashes.swap(idx, dest);
        self.expanded_prompt = None;
        self.expanded_negative_prompt = None;
        self.expanded_source_hash = None;
        true
    }

    /// Deterministic content fingerprint for Vision LLM reference description caching.
    /// Hashes the actual image bytes plus role, target adapter, and vision model ID so
    /// client and remote server produce identical hashes and implicitly skip unchanged inputs.
    pub fn reference_description_fingerprint(
        image_bytes: &[u8],
        role_label: &str,
        adapter: ModelAdapter,
        vision_model_id: &str,
    ) -> String {
        let mut h: u64 = super::FNV1A_64_OFFSET_BASIS;
        let mix = super::fnv1a_64_mix_field;
        mix(&mut h, image_bytes);
        mix(&mut h, role_label.as_bytes());
        mix(&mut h, adapter.id().as_bytes());
        mix(&mut h, vision_model_id.as_bytes());
        format!("{h:016x}")
    }

    /// Returns true if reference `idx` needs Vision LLM description generation:
    /// - Always true if the description is currently empty.
    /// - False (implicit skip) if a manual description exists (empty hash) or the stored
    ///   hash matches `source_hash`.
    /// - True if a previously auto-generated description's source image/role/model changed.
    pub fn needs_reference_description(&self, idx: usize, source_hash: &str) -> bool {
        if self.input_description(idx).trim().is_empty() {
            return true;
        }
        let stored = self.input_description_hash(idx);
        if stored.is_empty() {
            return false;
        }
        stored != source_hash
    }

    /// Returns whether Classifier-Free Guidance is actively evaluating `negative_prompt`
    /// at runtime for this work item's selected model and tuning settings.
    pub fn effective_supports_negative(&self) -> bool {
        let effective_adapter = if self.adapter.is_valid_for_kind(self.kind) {
            self.adapter
        } else {
            ModelAdapter::infer_for_model(self.kind, &self.model_id)
        };
        let caps = effective_adapter.capabilities(&self.model_id);
        if !caps.uses_negative_prompt {
            return false;
        }
        if !caps.uses_guidance_scale && !caps.uses_true_cfg_scale && !caps.uses_guidance_scale_2 {
            // Models like HunyuanVideo-1.5 evaluate `negative_prompt` without a CFG slider.
            return true;
        }
        match effective_adapter {
            ModelAdapter::QwenImageEdit | ModelAdapter::QwenImage => {
                self.tuning.true_cfg_scale.unwrap_or(4.0) > 1.0
            }
            ModelAdapter::Wan22 if caps.uses_guidance_scale_2 => {
                self.tuning.guidance_scale.unwrap_or(3.5) > 1.0
                    || self.tuning.guidance_scale_2.unwrap_or(0.0) > 1.0
            }
            _ => self.tuning.guidance_scale.unwrap_or(3.5) > 1.0,
        }
    }

    /// Deterministic fingerprint of all inputs to Local LLM prompt expansion.
    /// Used to auto-skip Phase 1 expansion when the prompt, negative prompt,
    /// reference images/descriptions, and prompt-affecting model settings have not changed.
    ///
    /// Tuning values are normalized to prompt-semantic buckets (aspect orientation, normalized
    /// video timing defaults, active-CFG vs. CFG-free/Lightning regime, distilled <=8 step
    /// regime) so minor slider tweaks (e.g. `steps 30 -> 25`, `CFG 3.5 -> 4.0`, `Some(default)`
    /// vs `None`, or scaling `480p -> 720p` within the same aspect ratio) do not spuriously
    /// discard and re-expand an already-expanded prompt.
    pub fn expansion_fingerprint(&self, llm_model_id: &str) -> String {
        let mut h: u64 = super::FNV1A_64_OFFSET_BASIS;
        let mix = super::fnv1a_64_mix_field;
        let effective_adapter = if self.adapter.is_valid_for_kind(self.kind) {
            self.adapter
        } else {
            ModelAdapter::infer_for_model(self.kind, &self.model_id)
        };
        let caps = effective_adapter.capabilities(&self.model_id);
        mix(&mut h, self.composite_prompt().as_bytes());
        mix(&mut h, self.negative_prompt.as_bytes());
        mix(&mut h, self.description.trim().as_bytes());
        if let Some(pf) = self
            .prompt_file
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            mix(&mut h, pf.as_bytes());
        }
        mix(
            &mut h,
            match self.prompt_format {
                PromptFormat::Plain => b"plain",
                PromptFormat::IdeogramJson => b"ideogram_json",
            },
        );
        let orientation: &[u8] = if self.tuning.width > self.tuning.height {
            b"landscape"
        } else if self.tuning.height > self.tuning.width {
            b"portrait"
        } else {
            b"square"
        };
        mix(&mut h, orientation);
        let low_step_regime = caps.uses_steps && self.tuning.steps > 0 && self.tuning.steps <= 8;
        mix(
            &mut h,
            if low_step_regime {
                b"steps_fast"
            } else {
                b"steps_std"
            },
        );
        if self.kind == WorkItemKind::VideoGenerate {
            let timing =
                crate::workspace::video_timing_spec_for_model(effective_adapter, &self.model_id);
            let frames = self.tuning.num_frames.unwrap_or(timing.default_frames);
            let fps = self.tuning.fps.unwrap_or(timing.default_fps);
            mix(&mut h, &frames.to_le_bytes());
            mix(&mut h, &fps.to_le_bytes());
        } else if self.kind == WorkItemKind::AudioGenerate {
            let (_, _, def_dur) =
                crate::workspace::audio_duration_range(effective_adapter, &self.model_id);
            let dur_tenths = (self.tuning.duration_s.unwrap_or(def_dur) * 10.0).round() as u32;
            mix(&mut h, b"adur:");
            mix(&mut h, &dur_tenths.to_le_bytes());
        }
        mix(
            &mut h,
            if self.effective_supports_negative() {
                b"neg_active:1"
            } else {
                b"neg_active:0"
            },
        );
        if !self.inputs.is_empty() && caps.uses_strength {
            let st_tenths = (self.tuning.strength.unwrap_or(0.75) * 10.0).round() as u32;
            mix(&mut h, b"strength:");
            mix(&mut h, &st_tenths.to_le_bytes());
        }
        for inp in &self.inputs {
            match inp {
                WorkInput::AssetFile { path, role } => {
                    mix(&mut h, b"asset");
                    mix(&mut h, path.as_bytes());
                    mix(&mut h, role.label().as_bytes());
                }
                WorkInput::WorkItemOutput { work_item_id, role } => {
                    mix(&mut h, b"upstream");
                    mix(&mut h, work_item_id.as_bytes());
                    mix(&mut h, role.label().as_bytes());
                }
                WorkInput::OutputRef { output_id, role } => {
                    mix(&mut h, b"output_ref");
                    mix(&mut h, output_id.as_bytes());
                    mix(&mut h, role.label().as_bytes());
                }
            }
        }
        mix(&mut h, self.model_id.as_bytes());
        mix(&mut h, effective_adapter.id().as_bytes());
        for trig in self.tuning.active_lora_triggers() {
            mix(&mut h, b"lora_trigger:");
            mix(&mut h, trig.as_bytes());
        }
        mix(
            &mut h,
            if self.expand_negative_prompt {
                b"1"
            } else {
                b"0"
            },
        );
        mix(&mut h, llm_model_id.as_bytes());
        format!("{h:016x}")
    }

    /// Returns true if this work item still needs Local LLM expansion (either never
    /// expanded or its source prompt/negative prompt/references/model/regime changed).
    pub fn needs_prompt_expansion(&self, llm_model_id: &str) -> bool {
        if !self.expand_prompt {
            return false;
        }
        let Some(existing) = self.expanded_prompt.as_deref() else {
            return true;
        };
        if existing.trim().is_empty() {
            return true;
        }
        let fp = self.expansion_fingerprint(llm_model_id);
        self.expanded_source_hash.as_deref() != Some(fp.as_str())
    }

    /// Concatenates all non-empty per-reference descriptions (in reference order `0..N`)
    /// ahead of the base `prompt` so both diffusion generation and Local LLM expansion
    /// receive the complete composite prompt (#5).
    pub fn composite_prompt(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        for idx in 0..self.inputs.len() {
            let d = self.input_description(idx).trim();
            if !d.is_empty() {
                parts.push(d.to_owned());
            }
        }
        let base = self.prompt.trim();
        if !base.is_empty() {
            parts.push(base.to_owned());
        }
        parts.join("\n\n")
    }

    /// Returns `true` if `self` and `prior` have identical generation-affecting settings
    /// (kind, adapter, model, prompts, prompt format/file, expansion toggle, inputs, and tuning).
    /// Non-output metadata like display `name`, `description`, and versioned `output_path`
    /// are intentionally ignored.
    pub fn matches_prior_run(&self, prior: &WorkItem) -> bool {
        self.kind == prior.kind
            && self.adapter == prior.adapter
            && self.model_id == prior.model_id
            && self.prompt == prior.prompt
            && self.negative_prompt == prior.negative_prompt
            && self.prompt_format == prior.prompt_format
            && self.prompt_file == prior.prompt_file
            && self.expand_prompt == prior.expand_prompt
            && self.expand_negative_prompt == prior.expand_negative_prompt
            && self.inputs == prior.inputs
            && self.input_descriptions == prior.input_descriptions
            && self.tuning == prior.tuning
            && self.audio.matches_prior_run(&prior.audio)
    }

    /// Returns whether this video item's selected model natively generates synchronized audio
    /// (currently Lightricks LTX-2 / 2.3 / 2.5).
    pub fn has_builtin_video_audio(&self) -> bool {
        if self.kind != WorkItemKind::VideoGenerate {
            return false;
        }
        let lower = self.model_id.to_ascii_lowercase();
        self.adapter == ModelAdapter::MiniMaxH3
            || (self.adapter == ModelAdapter::LtxVideo
                && (lower.contains("ltx-2") || lower.contains("ltx2") || lower.contains("ltx_2")))
    }
}

/// An immutable, self-contained snapshot of a work item added to the project queue via `+`.
/// Subsequent edits or deletions to `Project::work_items` never alter a queued entry.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct QueuedWorkItem {
    /// Unique immutable queue entry ID (UUID v4) used as the execution step ID so multiple
    /// queued snapshots of the same source work item never collide.
    pub id: String,
    /// Original `WorkItem::id` in `Project::work_items` at enqueue time (used for output
    /// history attribution, disk-usage accounting, and live UI badges).
    pub source_work_item_id: String,
    /// Full deep-cloned frozen snapshot of the work item's parameters at enqueue time.
    pub item: WorkItem,
    /// Frozen transitive upstream `WorkItem` snapshots captured at enqueue time so editing
    /// or deleting upstream work items never mutates a queued downstream run.
    #[serde(default)]
    pub upstream_snapshots: Vec<WorkItem>,
    /// Maps original upstream `work_item_id` -> already-queued `QueuedWorkItem::id` when
    /// that upstream item was already waiting in `queued_items` at enqueue time.
    #[serde(default)]
    pub linked_queue_deps: BTreeMap<String, String>,
    /// When this queued entry was created by **Generate Variations...**, holds the base
    /// `WorkItem::id` so Vision I2T / Local LLM expansion deduplicate across the batch and
    /// `skip_existing_outputs` never skips variations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variation_of: Option<String>,
    /// Shared batch UUID across variations generated together so `plan_queued_items_with_history`
    /// deduplicates any shared frozen `upstream_snapshots` into a single upstream step while
    /// keeping every individual queued entry self-contained if others are removed with `-`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variation_batch_id: Option<String>,
    /// 1-based `(index, total)` position inside a **Generate Variations...** batch so the
    /// Working Queue displays clean variation labels without mutating `item.name`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variation_index: Option<(usize, usize)>,
    /// When this queued entry was expanded from a `WorkItemKind::CharacterDataset` shot, holds
    /// the target `CharacterShotSpec::id` (or `"__turnaround_grid__"` for Stage 1 2x2 sheets)
    /// so completed outputs automatically attach back to the shot and trigger identity scoring.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub character_shot_id: Option<String>,
}

impl WorkItem {
    /// Concise single-line discriminator for the Working Queue list (shared by pre-run
    /// `QueuedWorkItem` snapshots and live/completed `QueuedJobItemSummary` rows).
    pub fn queue_summary_subtitle(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        if self.kind == WorkItemKind::VideoConcat {
            parts.push(self.tuning.concat.compact_summary(self.inputs.len()));
        } else if self.kind == WorkItemKind::LoraTrain {
            let model_short = if self.model_id.trim().is_empty() {
                "no model"
            } else {
                self.model_id
                    .rsplit('/')
                    .next()
                    .unwrap_or(self.model_id.as_str())
            };
            parts.push(model_short.to_owned());
            parts.push(self.tuning.lora_train.compact_summary(self.inputs.len()));
        } else if self.kind == WorkItemKind::CharacterDataset {
            let model_short = if self.model_id.trim().is_empty() {
                "no model"
            } else {
                self.model_id
                    .rsplit('/')
                    .next()
                    .unwrap_or(self.model_id.as_str())
            };
            parts.push(model_short.to_owned());
            parts.push(self.tuning.character_dataset.compact_summary());
        } else if self.is_video_post_process() {
            if self.inputs.len() >= 2 {
                parts.push(self.tuning.concat.compact_summary(self.inputs.len()));
            }
            parts.push(self.tuning.post_process.compact_summary());
            if self.audio.enabled {
                parts.push("+audio".to_owned());
            }
        } else {
            let model_short = if self.model_id.trim().is_empty() {
                "no model"
            } else {
                self.model_id
                    .rsplit('/')
                    .next()
                    .unwrap_or(self.model_id.as_str())
            };
            parts.push(model_short.to_owned());
            parts.push(format!("seed {}", self.tuning.seed));
            match self.kind {
                WorkItemKind::ImageGenerate => {
                    parts.push(format!("{}×{}", self.tuning.width, self.tuning.height));
                }
                WorkItemKind::VideoGenerate => {
                    if let Some(frames) = self.tuning.num_frames {
                        parts.push(format!("{frames}f"));
                    }
                    if self.audio.enabled {
                        parts.push("+audio".to_owned());
                    }
                }
                WorkItemKind::AudioGenerate => {
                    if let Some(dur) = self.tuning.duration_s {
                        parts.push(format!("{dur:.1}s"));
                    }
                }
                WorkItemKind::VideoConcat
                | WorkItemKind::LoraTrain
                | WorkItemKind::CharacterDataset
                | WorkItemKind::Story => {}
            }
        }
        if !matches!(
            self.kind,
            WorkItemKind::VideoConcat
                | WorkItemKind::LoraTrain
                | WorkItemKind::CharacterDataset
                | WorkItemKind::Story
        ) && !self.is_video_post_process()
        {
            let prompt_clean: String = self.prompt.split_whitespace().collect::<Vec<_>>().join(" ");
            if !prompt_clean.is_empty() {
                let snippet = if prompt_clean.chars().count() > 42 {
                    let s: String = prompt_clean.chars().take(41).collect();
                    format!("\"{s}…\"")
                } else {
                    format!("\"{prompt_clean}\"")
                };
                parts.push(snippet);
            }
        }
        parts.join(" · ")
    }
}

impl QueuedWorkItem {
    /// Detailed multi-line hover tooltip exposing the frozen parameters of this queued snapshot.
    pub fn detail_tooltip(&self) -> String {
        let mut lines = vec![format!(
            "{} [{}] (immutable snapshot)",
            self.item.name,
            self.item.badge()
        )];
        if self.item.is_video_post_process() {
            if self.item.inputs.len() >= 2 {
                lines.push(format!(
                    "Stitch: {}",
                    self.item
                        .tuning
                        .concat
                        .compact_summary(self.item.inputs.len())
                ));
            }
            lines.push(format!(
                "Post-Process: {}",
                self.item.tuning.post_process.compact_summary()
            ));
            lines.push(format!(
                "Codec: {} · Audio: {}",
                self.item.tuning.post_process.encoding.codec.label(),
                self.item.tuning.post_process.encoding.audio_mode.label()
            ));
            if self.item.audio.enabled {
                lines.push(format!(
                    "Post Audio: {}",
                    if self.item.audio.model_id.trim().is_empty() {
                        "<none>"
                    } else {
                        self.item.audio.model_id.as_str()
                    }
                ));
            }
        } else if self.item.kind == WorkItemKind::VideoConcat {
            lines.push(format!(
                "Concat: {}",
                self.item
                    .tuning
                    .concat
                    .compact_summary(self.item.inputs.len())
            ));
            lines.push(format!(
                "Encoding: {} · Audio: {}",
                self.item.tuning.concat.encoding.codec.label(),
                self.item.tuning.concat.encoding.audio_mode.label()
            ));
        } else if self.item.kind == WorkItemKind::LoraTrain {
            let model = if self.item.model_id.trim().is_empty() {
                "<none selected>"
            } else {
                self.item.model_id.as_str()
            };
            let lt = &self.item.tuning.lora_train;
            lines.push(format!("Base Model: {model}"));
            lines.push(format!(
                "LoRA Train: {}",
                lt.compact_summary(self.item.inputs.len())
            ));
            lines.push(format!(
                "Rank: {} (α={}) · LR: {:.1e} ({}) · Optimizer: {}",
                lt.rank,
                lt.alpha,
                lt.learning_rate,
                lt.lr_scheduler.label(),
                lt.optimizer.label()
            ));
        } else if self.item.kind == WorkItemKind::CharacterDataset {
            let model = if self.item.model_id.trim().is_empty() {
                "<none selected>"
            } else {
                self.item.model_id.as_str()
            };
            lines.push(format!("Reference Model: {model}"));
            lines.push(format!(
                "Character Dataset: {}",
                self.item.tuning.character_dataset.compact_summary()
            ));
        } else if self.item.kind == WorkItemKind::Story {
            lines.push(format!(
                "Story: {}",
                self.item.tuning.story.compact_summary()
            ));
        } else {
            let model = if self.item.model_id.trim().is_empty() {
                "<none selected>"
            } else {
                self.item.model_id.as_str()
            };
            lines.push(format!("Model: {model}"));
            match self.item.kind {
                WorkItemKind::ImageGenerate => {
                    lines.push(format!(
                        "Seed: {} · Steps: {} · Size: {}×{}",
                        self.item.tuning.seed,
                        self.item.tuning.steps,
                        self.item.tuning.width,
                        self.item.tuning.height
                    ));
                }
                WorkItemKind::VideoGenerate => {
                    let frames = self.item.tuning.num_frames.unwrap_or(0);
                    let fps = self.item.tuning.fps.unwrap_or(24);
                    lines.push(format!(
                        "Seed: {} · Steps: {} · {}×{} · {frames}f @ {fps}fps",
                        self.item.tuning.seed,
                        self.item.tuning.steps,
                        self.item.tuning.width,
                        self.item.tuning.height
                    ));
                    if self.item.audio.enabled {
                        lines.push(format!(
                            "Audio: {} (seed {})",
                            if self.item.audio.model_id.trim().is_empty() {
                                "<none>"
                            } else {
                                self.item.audio.model_id.as_str()
                            },
                            self.item.audio.tuning.seed
                        ));
                    }
                }
                WorkItemKind::AudioGenerate => {
                    let dur = self.item.tuning.duration_s.unwrap_or(0.0);
                    lines.push(format!(
                        "Seed: {} · Steps: {} · Duration: {dur:.1}s",
                        self.item.tuning.seed, self.item.tuning.steps
                    ));
                }
                WorkItemKind::VideoConcat
                | WorkItemKind::LoraTrain
                | WorkItemKind::CharacterDataset
                | WorkItemKind::Story => {}
            }
        }
        if !matches!(
            self.item.kind,
            WorkItemKind::VideoConcat
                | WorkItemKind::LoraTrain
                | WorkItemKind::CharacterDataset
                | WorkItemKind::Story
        ) && !self.item.is_video_post_process()
        {
            let prompt_clean: String = self
                .item
                .prompt
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            if !prompt_clean.is_empty() {
                let excerpt = if prompt_clean.chars().count() > 140 {
                    let s: String = prompt_clean.chars().take(139).collect();
                    format!("{s}…")
                } else {
                    prompt_clean
                };
                lines.push(format!("Prompt: {excerpt}"));
            }
        }
        lines.join("\n")
    }
}
