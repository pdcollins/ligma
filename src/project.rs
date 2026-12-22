//! Portable, self-contained `Project` schema (`project.json`) and atomic disk I/O.
//! Separates project-level hardware/offload `SystemConfig` from per-`WorkItem` creative
//! prompts, inputs (including output-to-input chaining), models, and tuning parameters.

use serde::{Deserialize, Serialize};
use std::collections::hash_map::RandomState;
use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::fs;
use std::hash::{BuildHasher, Hasher};
use std::io;
use std::path::{Component, Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

pub const PROJECT_FILE: &str = "project.json";
pub const PROJECT_SCHEMA_VERSION: u32 = 6;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);
static UUID_COUNTER: AtomicU64 = AtomicU64::new(1);
static PROVENANCE_LOCK: Mutex<()> = Mutex::new(());
static PROVENANCE_EPOCH: AtomicU64 = AtomicU64::new(0);
static PROJECT_DISK_LOCK: Mutex<()> = Mutex::new(());

/// Returns the monotonic `.provenance/` mutation epoch used to abort stale background GC passes.
pub fn current_provenance_epoch() -> u64 {
    PROVENANCE_EPOCH.load(Ordering::SeqCst)
}

/// Advances the `.provenance/` epoch so any older in-flight background GC pass aborts cleanly.
pub fn bump_provenance_epoch() {
    PROVENANCE_EPOCH.fetch_add(1, Ordering::SeqCst);
}

/// Generates an opaque, immutable RFC 4122 UUID v4 string (`xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx`)
/// without external crates or `unsafe` code.
pub fn new_uuid_v4() -> String {
    fn splitmix64(mut x: u64) -> u64 {
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }
    let seq = UUID_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let mut h1 = RandomState::new().build_hasher();
    h1.write_u64(nanos);
    h1.write_u64(seq);
    let mut h2 = RandomState::new().build_hasher();
    h2.write_u32(std::process::id());
    h2.write_u64(seq.wrapping_mul(0x517c_c1b7_2722_0a95));

    let hi = splitmix64(h1.finish() ^ nanos);
    let lo = splitmix64(h2.finish() ^ seq);
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&hi.to_be_bytes());
    bytes[8..].copy_from_slice(&lo.to_be_bytes());
    // Set RFC 4122 version 4 and variant 10xx bits.
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;

    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        bytes[0],
        bytes[1],
        bytes[2],
        bytes[3],
        bytes[4],
        bytes[5],
        bytes[6],
        bytes[7],
        bytes[8],
        bytes[9],
        bytes[10],
        bytes[11],
        bytes[12],
        bytes[13],
        bytes[14],
        bytes[15],
    )
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProjectPrompts {
    pub positive: String,
    pub negative: String,
    pub expand_prompt: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProjectModels {
    pub image_model: Option<String>,
    pub video_model: Option<String>,
    pub audio_model: Option<String>,
    pub llm_model: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WorkflowRef {
    pub name: String,
    pub kind: String,
    pub config: serde_json::Value,
}

impl Default for WorkflowRef {
    fn default() -> Self {
        Self {
            name: String::new(),
            kind: "image".to_owned(),
            config: serde_json::Value::Object(serde_json::Map::new()),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceMode {
    #[default]
    Auto,
    Cuda,
    Mps,
    Cpu,
}

impl DeviceMode {
    pub fn label(self) -> &'static str {
        match self {
            DeviceMode::Auto => "Auto",
            DeviceMode::Cuda => "CUDA",
            DeviceMode::Mps => "MPS (Apple Silicon)",
            DeviceMode::Cpu => "CPU",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DTypeMode {
    #[default]
    Bfloat16,
    Float16,
    Float32,
}

impl DTypeMode {
    pub fn label(self) -> &'static str {
        match self {
            DTypeMode::Bfloat16 => "bfloat16",
            DTypeMode::Float16 => "float16",
            DTypeMode::Float32 => "float32",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OffloadMode {
    None,
    ModelCpu,
    #[default]
    SequentialCpu,
    GroupLeaf,
}

impl OffloadMode {
    pub fn label(self) -> &'static str {
        match self {
            OffloadMode::None => "None (Full GPU)",
            OffloadMode::ModelCpu => "Model CPU Offload",
            OffloadMode::SequentialCpu => "Sequential CPU Offload",
            OffloadMode::GroupLeaf => "Group Leaf Offload",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantizationMode {
    #[default]
    None,
    BnbNf4,
    Gguf,
}

impl QuantizationMode {
    pub fn label(self) -> &'static str {
        match self {
            QuantizationMode::None => "None",
            QuantizationMode::BnbNf4 => "4-bit NF4 (bitsandbytes)",
            QuantizationMode::Gguf => "GGUF",
        }
    }
}

/// Project-level local LLM configuration (`llama-server`) used to expand queued work item
/// prompts before image/video generation starts, then shut down to free GPU VRAM.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LocalLlmConfig {
    pub enabled: bool,
    pub server_bin: String,
    pub model_id: String,
    pub gguf_file: Option<String>,
    pub ctx_size: u32,
    pub gpu_layers: String,
    pub temperature: f32,
    pub max_tokens: u32,
    pub startup_timeout_secs: u64,
    pub request_timeout_secs: u64,
    pub extra_args: Vec<String>,
}

impl Default for LocalLlmConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            server_bin: "llama-server".to_owned(),
            model_id: String::new(),
            gguf_file: None,
            ctx_size: 8192,
            gpu_layers: "auto".to_owned(),
            temperature: 0.4,
            max_tokens: 2048,
            startup_timeout_secs: 120,
            request_timeout_secs: 180,
            extra_args: Vec::new(),
        }
    }
}

/// Project-level vision (image-to-text) local LLM configuration (`llama-server` + `--mmproj`)
/// used to analyze reference images and generate model-tailored reference description prompts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VisionLlmConfig {
    pub enabled: bool,
    pub auto_generate_on_queue: bool,
    pub server_bin: String,
    pub model_id: String,
    pub gguf_file: Option<String>,
    pub mmproj_file: Option<String>,
    pub ctx_size: u32,
    pub gpu_layers: String,
    pub temperature: f32,
    pub max_tokens: u32,
    pub startup_timeout_secs: u64,
    pub request_timeout_secs: u64,
    pub extra_args: Vec<String>,
}

impl Default for VisionLlmConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            auto_generate_on_queue: false,
            server_bin: "llama-server".to_owned(),
            model_id: String::new(),
            gguf_file: None,
            mmproj_file: None,
            ctx_size: 8192,
            gpu_layers: "auto".to_owned(),
            temperature: 0.3,
            max_tokens: 512,
            startup_timeout_secs: 120,
            request_timeout_secs: 180,
            extra_args: Vec::new(),
        }
    }
}

impl VisionLlmConfig {
    pub fn as_local_llm_config(&self) -> LocalLlmConfig {
        LocalLlmConfig {
            enabled: self.enabled,
            server_bin: self.server_bin.clone(),
            model_id: self.model_id.clone(),
            gguf_file: self.gguf_file.clone(),
            ctx_size: self.ctx_size,
            gpu_layers: self.gpu_layers.clone(),
            temperature: self.temperature,
            max_tokens: self.max_tokens,
            startup_timeout_secs: self.startup_timeout_secs,
            request_timeout_secs: self.request_timeout_secs,
            extra_args: self.extra_args.clone(),
        }
    }
}

/// Project-level hardware, Python runtime, VRAM offload, remote execution target, and local LLM settings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SystemConfig {
    /// Optional ID of a remembered LAN `ligma` server to execute this project on (`None` = Local Machine).
    pub execution_server_id: Option<String>,
    pub python_bin: String,
    pub device: DeviceMode,
    pub dtype: DTypeMode,
    pub cuda_alloc_conf: String,
    pub cuda_memory_fraction: Option<f32>,
    pub allow_tf32: bool,
    pub offload_mode: OffloadMode,
    pub group_offload_non_blocking: bool,
    pub group_offload_use_stream: bool,
    pub quantization: QuantizationMode,
    pub bnb_skip_modules: Vec<String>,
    pub vae_tiling: bool,
    pub vae_slicing: bool,
    pub reuse_pipeline_across_items: bool,
    pub precompute_and_unload_text_encoder: bool,
    pub skip_existing_outputs: bool,
    pub max_reference_dim: u32,
    pub local_llm: LocalLlmConfig,
    #[serde(default)]
    pub vision_llm: VisionLlmConfig,
}

impl Default for SystemConfig {
    fn default() -> Self {
        #[cfg(target_os = "windows")]
        let default_py = ".venv/Scripts/python.exe".to_owned();
        #[cfg(not(target_os = "windows"))]
        let default_py = ".venv/bin/python".to_owned();
        Self {
            execution_server_id: None,
            python_bin: default_py,
            device: DeviceMode::Auto,
            dtype: DTypeMode::Bfloat16,
            cuda_alloc_conf: "expandable_segments:True".to_owned(),
            cuda_memory_fraction: Some(0.92),
            allow_tf32: true,
            offload_mode: OffloadMode::SequentialCpu,
            group_offload_non_blocking: true,
            group_offload_use_stream: false,
            quantization: QuantizationMode::None,
            bnb_skip_modules: vec!["adaln_modulation".to_owned()],
            vae_tiling: true,
            vae_slicing: true,
            reuse_pipeline_across_items: true,
            precompute_and_unload_text_encoder: true,
            skip_existing_outputs: false,
            max_reference_dim: 768,
            local_llm: LocalLlmConfig::default(),
            vision_llm: VisionLlmConfig::default(),
        }
    }
}

impl SystemConfig {
    /// Resets untrusted executable binary paths and arbitrary extra CLI arguments when
    /// accepting a `SystemConfig` from an imported `.ligma-bundle` or remote LAN client.
    pub fn sanitize_untrusted_binaries(&mut self) {
        #[cfg(target_os = "windows")]
        let default_py = ".venv/Scripts/python.exe";
        #[cfg(not(target_os = "windows"))]
        let default_py = ".venv/bin/python";
        self.python_bin = default_py.to_owned();
        self.local_llm.server_bin = "llama-server".to_owned();
        self.local_llm.extra_args.clear();
        self.vision_llm.server_bin = "llama-server".to_owned();
        self.vision_llm.extra_args.clear();
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkItemKind {
    ImageGenerate,
    VideoGenerate,
    AudioGenerate,
    VideoConcat,
}

impl WorkItemKind {
    pub fn badge(self) -> &'static str {
        match self {
            WorkItemKind::ImageGenerate => "IMG",
            WorkItemKind::VideoGenerate => "VID",
            WorkItemKind::AudioGenerate => "AUD",
            WorkItemKind::VideoConcat => "CAT",
        }
    }

    pub fn default_output_ext(self) -> &'static str {
        match self {
            WorkItemKind::ImageGenerate => "png",
            WorkItemKind::AudioGenerate => "wav",
            WorkItemKind::VideoGenerate | WorkItemKind::VideoConcat => "mp4",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelAdapter {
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
    VideoConcat,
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
            WorkItemKind::VideoGenerate => matches!(
                self,
                ModelAdapter::Wan22
                    | ModelAdapter::MiniMaxH3
                    | ModelAdapter::LtxVideo
                    | ModelAdapter::HunyuanVideo
                    | ModelAdapter::CogVideoX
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
            ),
            WorkItemKind::ImageGenerate => matches!(
                self,
                ModelAdapter::Flux2KleinKv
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
            ModelAdapter::VideoConcat => "video_concat",
            ModelAdapter::Mock => "mock",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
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
            ModelAdapter::VideoConcat => "Video Concat (ffmpeg)",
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
            ModelAdapter::Flux2KleinKv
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
            ModelAdapter::StableAudio
            | ModelAdapter::AudioLdm2
            | ModelAdapter::MusicGen
            | ModelAdapter::MmAudio
            | ModelAdapter::HunyuanFoley
            | ModelAdapter::TangoFlux
            | ModelAdapter::Bark => vec![ModelCategory::AudioGeneration],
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
            ModelAdapter::Flux2KleinKv => {
                let is_base = lower.contains("base");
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
            ModelAdapter::VideoConcat => ModelCapabilities::base(),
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
    FirstFrame,
    LastFrame,
    VideoClip,
    AudioReference,
}

impl InputRole {
    pub fn label(self) -> &'static str {
        match self {
            InputRole::Reference => "Reference",
            InputRole::FirstFrame => "First Frame",
            InputRole::LastFrame => "Last Frame",
            InputRole::VideoClip => "Video Clip",
            InputRole::AudioReference => "Audio Ref",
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

    pub fn expansion_fingerprint(&self, video_prompt: &str, llm_model_id: &str) -> String {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= b as u64;
                *h = h.wrapping_mul(0x0100_0000_01b3);
            }
            *h ^= 0xff;
            *h = h.wrapping_mul(0x0100_0000_01b3);
        };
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
        let eff = self.effective_adapter();
        if self.expand_negative_prompt
            && eff.capabilities(&self.model_id).uses_negative_prompt
            && self
                .expanded_negative_prompt
                .as_deref()
                .is_none_or(|s| s.trim().is_empty())
        {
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
            if !lora.auto_apply_trigger {
                continue;
            }
            if let Some(raw) = lora.trigger_word.as_deref() {
                let trimmed = raw.trim();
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
    /// Returns true when a model is selected (or the item is a model-free `VideoConcat`).
    pub fn has_model_selected(&self) -> bool {
        self.kind == WorkItemKind::VideoConcat || !self.model_id.trim().is_empty()
    }

    /// Updates `model_id` and `adapter` cleanly, resetting all tuning parameters to the new
    /// model's defaults (seed, steps, resolution, video timing, guidance/CFG/flow-shift,
    /// scheduler, LoRA, GGUF file, Ideogram JSON format, and cached prompt expansions) so
    /// switching models never leaves stale or cross-model parameters behind.
    pub fn select_model(&mut self, model_id: String, detected_adapter: Option<ModelAdapter>) {
        let next_adapter = detected_adapter
            .filter(|a| a.is_valid_for_kind(self.kind))
            .unwrap_or_else(|| ModelAdapter::infer_for_model(self.kind, &model_id));
        let model_changed = self.model_id != model_id || self.adapter != next_adapter;
        let lower = model_id.to_ascii_lowercase();
        self.model_id = model_id;
        self.adapter = next_adapter;
        if !model_changed {
            return;
        }

        // Start from clean defaults so no previous model's overrides leak across switches.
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
                    ModelAdapter::Bark => {
                        self.tuning.temperature = Some(0.7);
                    }
                    _ => {}
                }
            }
            WorkItemKind::VideoGenerate => {
                let timing = crate::workspace::video_timing_spec(next_adapter);
                let (_, _, default_steps) =
                    crate::workspace::steps_range_for_model(next_adapter, &self.model_id);
                self.tuning.steps = default_steps;
                self.tuning.num_frames = Some(timing.default_frames);
                self.tuning.fps = Some(timing.default_fps);
                match next_adapter {
                    ModelAdapter::Wan22 => {
                        if lower.contains("a14b") || lower.contains("1.3b") {
                            self.tuning.width = 832;
                            self.tuning.height = 480;
                            self.tuning.num_frames = Some(81);
                            self.tuning.fps = Some(16);
                        } else {
                            self.tuning.width = 704;
                            self.tuning.height = 1280;
                        }
                        self.tuning.guidance_scale = Some(3.5);
                        self.tuning.flow_shift = Some(3.5);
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
            }
            WorkItemKind::VideoConcat => {
                self.tuning.steps = 1;
                self.tuning.fps = Some(24);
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
                height: 1280,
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
            self.expanded_prompt = None;
            self.expanded_negative_prompt = None;
            self.expanded_source_hash = None;
        }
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
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= b as u64;
                *h = h.wrapping_mul(0x0100_0000_01b3);
            }
            *h ^= 0xff;
            *h = h.wrapping_mul(0x0100_0000_01b3);
        };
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

    /// Deterministic fingerprint of all inputs to Local LLM prompt expansion.
    /// Used to auto-skip Phase 1 expansion when the prompt, negative prompt,
    /// reference images/descriptions, and target model/LLM have not changed.
    pub fn expansion_fingerprint(&self, llm_model_id: &str) -> String {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= b as u64;
                *h = h.wrapping_mul(0x0100_0000_01b3);
            }
            *h ^= 0xff;
            *h = h.wrapping_mul(0x0100_0000_01b3);
        };
        let effective_adapter = if self.adapter.is_valid_for_kind(self.kind) {
            self.adapter
        } else {
            ModelAdapter::infer_for_model(self.kind, &self.model_id)
        };
        mix(&mut h, self.composite_prompt().as_bytes());
        mix(&mut h, self.negative_prompt.as_bytes());
        mix(&mut h, self.description.trim().as_bytes());
        if let Some(pf) = &self.prompt_file {
            mix(&mut h, pf.as_bytes());
        }
        mix(
            &mut h,
            match self.prompt_format {
                PromptFormat::Plain => b"plain",
                PromptFormat::IdeogramJson => b"ideogram_json",
            },
        );
        mix(&mut h, &self.tuning.width.to_le_bytes());
        mix(&mut h, &self.tuning.height.to_le_bytes());
        mix(&mut h, &self.tuning.num_frames.unwrap_or(0).to_le_bytes());
        mix(&mut h, &self.tuning.fps.unwrap_or(0).to_le_bytes());
        if let Some(g) = self.tuning.guidance_scale {
            mix(&mut h, &g.to_bits().to_le_bytes());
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
    /// expanded, missing an expected expanded negative prompt, or its source
    /// prompt/negative prompt/references/model changed).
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
        let effective_adapter = if self.adapter.is_valid_for_kind(self.kind) {
            self.adapter
        } else {
            ModelAdapter::infer_for_model(self.kind, &self.model_id)
        };
        if self.expand_negative_prompt
            && effective_adapter
                .capabilities(&self.model_id)
                .uses_negative_prompt
            && self
                .expanded_negative_prompt
                .as_deref()
                .is_none_or(|s| s.trim().is_empty())
        {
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

pub fn sanitize_name_for_output(name: &str, fallback_id: &str) -> String {
    let mut out = String::new();
    let mut prev_sep = false;
    for ch in name.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if (ch == '-' || ch == '_' || ch.is_whitespace()) && !out.is_empty() && !prev_sep {
            out.push('-');
            prev_sep = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    if out.is_empty() {
        sanitize_id_for_path(fallback_id)
    } else {
        out
    }
}

fn sanitize_id_for_path(id: &str) -> String {
    let clean: String = id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    if clean.is_empty() {
        "item".to_owned()
    } else {
        clean
    }
}

/// Returns `true` when `s` matches standard 36-character UUID syntax (`8-4-4-4-12` hex digits).
pub fn is_uuid_v4_str(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() != 36 {
        return false;
    }
    for (i, &b) in bytes.iter().enumerate() {
        if matches!(i, 8 | 13 | 18 | 23) {
            if b != b'-' {
                return false;
            }
        } else if !b.is_ascii_hexdigit() {
            return false;
        }
    }
    true
}

/// Strips trailing auto-generated naming suffixes (`(copy)`, `(copy N)`, `(restored)`,
/// `(restored N)`, `(seed N)`, `· seed N`) so duplicating, restoring, or running variations
/// never stacks suffixes like `Image 1 (seed 123) (seed 456)` or `Image 1 (copy) (copy)`.
pub fn strip_auto_name_suffixes(name: &str) -> &str {
    let original = name.trim();
    let mut cur = original;
    loop {
        let trimmed = cur.trim_end();
        let next = if let Some(head) = trimmed.strip_suffix(" (copy)") {
            Some(head)
        } else if let Some(head) = trimmed.strip_suffix(" (restored)") {
            Some(head)
        } else if let Some(inner) = trimmed.strip_suffix(')') {
            if let Some((head, num)) = inner.rsplit_once(" (copy ")
                && !num.is_empty()
                && num.bytes().all(|b| b.is_ascii_digit())
            {
                Some(head)
            } else if let Some((head, num)) = inner.rsplit_once(" (restored ")
                && !num.is_empty()
                && num.bytes().all(|b| b.is_ascii_digit())
            {
                Some(head)
            } else if let Some((head, num)) = inner.rsplit_once(" (seed ")
                && !num.is_empty()
                && num.bytes().all(|b| b.is_ascii_digit())
            {
                Some(head)
            } else {
                None
            }
        } else if let Some((head, num)) = trimmed.rsplit_once(" · seed ")
            && !num.is_empty()
            && num.bytes().all(|b| b.is_ascii_digit())
        {
            Some(head)
        } else {
            None
        };
        match next.map(str::trim_end) {
            Some(stripped) if !stripped.is_empty() && stripped.len() < cur.len() => {
                cur = stripped;
            }
            _ => break,
        }
    }
    cur
}

/// Derives a safe default export filename from a user-facing `display_name` while preserving
/// the extension from `fallback_rel_path` (unless already present on `display_name`).
pub fn sanitize_export_filename(display_name: &str, fallback_rel_path: &str) -> String {
    let fallback_leaf = Path::new(fallback_rel_path)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("export.png");
    let orig_ext = Path::new(fallback_leaf)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("");

    let mut clean = String::new();
    let mut prev_space = false;
    for ch in display_name.trim().chars() {
        if matches!(
            ch,
            '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|' | '\0'
        ) || ch.is_control()
        {
            if !clean.is_empty() && !prev_space {
                clean.push('-');
                prev_space = true;
            }
        } else if ch.is_whitespace() {
            if !clean.is_empty() && !prev_space {
                clean.push(' ');
                prev_space = true;
            }
        } else {
            clean.push(ch);
            prev_space = false;
        }
    }
    let clean = clean.trim_matches(|c: char| c == '.' || c == '-' || c.is_whitespace());
    if clean.is_empty() {
        return fallback_leaf.to_owned();
    }
    if orig_ext.is_empty() {
        return clean.to_owned();
    }
    let lower_suffix = format!(".{}", orig_ext.to_ascii_lowercase());
    if clean.to_ascii_lowercase().ends_with(&lower_suffix) {
        clean.to_owned()
    } else {
        format!("{clean}.{orig_ext}")
    }
}

/// Computes the project-relative output path for a seed variation of `base_output_path`.
/// - When the base output filename stem is already a UUID (default auto-generated path),
///   allocates a fresh UUID filename so the variation keeps UUID naming.
/// - Otherwise (user-named / sanitized work item output name), appends `-{seed}` before the extension.
pub fn variation_output_path(base_output_path: &str, seed: u64) -> String {
    let rel_path = Path::new(base_output_path);
    let parent = rel_path
        .parent()
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .unwrap_or_default();
    let stem = rel_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let ext = rel_path.extension().and_then(|e| e.to_str()).unwrap_or("");

    let filename = if is_uuid_v4_str(stem) {
        let next_uuid = new_uuid_v4();
        if ext.is_empty() {
            next_uuid
        } else {
            format!("{next_uuid}.{ext}")
        }
    } else if ext.is_empty() {
        format!("{stem}-{seed}")
    } else {
        format!("{stem}-{seed}.{ext}")
    };

    if parent.is_empty() {
        filename
    } else {
        format!("{parent}/{filename}")
    }
}

pub const PROVENANCE_DIR: &str = ".provenance";

/// Content-addressed backup of an input file (reference asset, upstream output, or prompt file)
/// captured when an output was produced so restoring from that output always recovers all
/// inputs even if the original asset or upstream output was later deleted or replaced.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProvenanceBlob {
    pub original_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_record_id: Option<String>,
    pub blob_path: String,
    pub size_bytes: u64,
}

/// Summary returned when restoring work item(s) from an `OutputRecord`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RestoreOutcome {
    pub restored_work_item_ids: Vec<String>,
    pub restored_files: Vec<String>,
    pub missing_files: Vec<String>,
}

/// Immutable provenance bundle recorded alongside every generated output file.
/// Anchored by immutable UUIDs (`id`, `work_item_id`) so the user can freely rename
/// the output file (`path`) or modify/delete the original work item without losing
/// one-click restore of the entire producing work item chain.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OutputRecord {
    pub id: String,
    pub work_item_id: String,
    pub work_item_name: String,
    /// User-editable display label shown in the Outputs list, Work Item Output row,
    /// Preview header, References, and Export filename suggestions. Decoupled from the
    /// immutable provenance `work_item_name` and on-disk `path`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub display_name: String,
    pub path: String,
    pub created_unix_secs: u64,
    pub size_bytes: u64,
    pub work_item_snapshot: WorkItem,
    pub upstream_snapshots: Vec<WorkItem>,
    pub system_snapshot: Option<SystemConfig>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub provenance_blobs: Vec<ProvenanceBlob>,
}

impl OutputRecord {
    /// Returns `true` when this output relied on an upstream work-item chain (captured upstream
    /// snapshots or any `WorkInput::WorkItemOutput` input reference).
    pub fn has_work_item_chain(&self) -> bool {
        !self.upstream_snapshots.is_empty()
            || self
                .work_item_snapshot
                .inputs
                .iter()
                .chain(self.work_item_snapshot.audio.inputs.iter())
                .any(|inp| matches!(inp, WorkInput::WorkItemOutput { .. }))
    }

    /// Computes a clean fallback display name for legacy v5 `OutputRecord`s that have an empty
    /// `display_name`. Uses a custom (non-UUID) filename stem when the user previously renamed
    /// the file on disk; otherwise uses `work_item_name`.
    pub fn effective_display_name(&self) -> String {
        let trimmed = self.display_name.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
        let stem = Path::new(&self.path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        if !stem.is_empty() && !is_uuid_v4_str(stem) {
            return stem.to_owned();
        }
        let wi_name = self.work_item_name.trim();
        if !wi_name.is_empty() {
            return wi_name.to_owned();
        }
        Path::new(&self.path)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(&self.path)
            .to_owned()
    }
}

impl Default for OutputRecord {
    fn default() -> Self {
        Self {
            id: new_uuid_v4(),
            work_item_id: String::new(),
            work_item_name: String::new(),
            display_name: String::new(),
            path: String::new(),
            created_unix_secs: 0,
            size_bytes: 0,
            work_item_snapshot: WorkItem::default(),
            upstream_snapshots: Vec::new(),
            system_snapshot: None,
            provenance_blobs: Vec::new(),
        }
    }
}

/// Identifies which organizable workspace section a virtual folder or entry belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TreeSectionKind {
    Assets,
    Outputs,
}

impl TreeSectionKind {
    pub fn label(self) -> &'static str {
        match self {
            TreeSectionKind::Assets => "Assets",
            TreeSectionKind::Outputs => "Outputs",
        }
    }
}

pub const SECTION_ROOT_KEY: &str = "";

/// A virtual folder inside either the Assets or Outputs section of a project.
/// Stored purely in `project.json` so moving/renaming never breaks references or file locks
/// and empty folders survive `.ligma-bundle` export/import.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct VirtualFolder {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub collapsed: bool,
}

impl Default for VirtualFolder {
    fn default() -> Self {
        Self {
            id: new_uuid_v4(),
            name: "New Folder".to_owned(),
            collapsed: false,
        }
    }
}

/// An ordered child entry inside a virtual folder or section root.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum OrganizedEntry {
    Folder {
        id: String,
    },
    /// For Assets: project-relative path (e.g. `"assets/cat.png"`).
    /// For Outputs: `OutputRecord::id` (UUID) when tracked, or relative path fallback for untracked files.
    Item {
        key: String,
    },
}

/// Stores recursive virtual folders, custom sibling order, and display-name overrides
/// for one workspace section (`assets_tree` or `outputs_tree`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SectionTree {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub folders: Vec<VirtualFolder>,
    /// Single source of truth for both folder nesting and custom sibling order.
    /// Key `""` (`SECTION_ROOT_KEY`) = section root; key `<folder_id>` = children of that folder.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub children: BTreeMap<String, Vec<OrganizedEntry>>,
    /// Optional user display names keyed by item key (used for Assets and untracked outputs).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub display_names: BTreeMap<String, String>,
}

impl SectionTree {
    pub fn is_empty(&self) -> bool {
        self.folders.is_empty() && self.children.is_empty() && self.display_names.is_empty()
    }

    pub fn folder(&self, id: &str) -> Option<&VirtualFolder> {
        self.folders.iter().find(|f| f.id == id)
    }

    pub fn folder_mut(&mut self, id: &str) -> Option<&mut VirtualFolder> {
        self.folders.iter_mut().find(|f| f.id == id)
    }

    /// Returns `Some(parent_folder_id)` if `entry` is currently nested inside a folder,
    /// or `None` if it is at the section root (or not present).
    pub fn parent_of_entry(&self, entry: &OrganizedEntry) -> Option<String> {
        for (parent_key, list) in &self.children {
            if list.contains(entry) {
                return if parent_key.is_empty() {
                    None
                } else {
                    Some(parent_key.clone())
                };
            }
        }
        None
    }

    /// Returns `true` if `candidate_descendant` equals `ancestor_id` or is nested inside it.
    pub fn is_same_or_descendant(&self, ancestor_id: &str, candidate_descendant: &str) -> bool {
        if ancestor_id == candidate_descendant {
            return true;
        }
        let mut stack = vec![ancestor_id.to_owned()];
        let mut visited: HashSet<String> = HashSet::new();
        while let Some(cur) = stack.pop() {
            if !visited.insert(cur.clone()) {
                continue;
            }
            if let Some(entries) = self.children.get(&cur) {
                for entry in entries {
                    if let OrganizedEntry::Folder { id } = entry {
                        if id == candidate_descendant {
                            return true;
                        }
                        stack.push(id.clone());
                    }
                }
            }
        }
        false
    }

    pub fn has_subfolders(&self, folder_id: &str) -> bool {
        self.children.get(folder_id).is_some_and(|list| {
            list.iter()
                .any(|e| matches!(e, OrganizedEntry::Folder { .. }))
        })
    }

    fn unique_folder_name_in_parent(&self, parent_key: &str, base_name: &str) -> String {
        let trimmed = base_name.trim();
        let base = if trimmed.is_empty() {
            "New Folder"
        } else {
            trimmed
        };
        let sibling_names: HashSet<String> = self
            .children
            .get(parent_key)
            .into_iter()
            .flatten()
            .filter_map(|e| match e {
                OrganizedEntry::Folder { id } => {
                    self.folder(id).map(|f| f.name.to_ascii_lowercase())
                }
                OrganizedEntry::Item { .. } => None,
            })
            .collect();
        if !sibling_names.contains(&base.to_ascii_lowercase()) {
            return base.to_owned();
        }
        for n in 2..100_000 {
            let candidate = format!("{base} {n}");
            if !sibling_names.contains(&candidate.to_ascii_lowercase()) {
                return candidate;
            }
        }
        format!("{base} {}", &new_uuid_v4()[..6])
    }

    /// Creates a new folder under `parent_id` (`None` = section root), inserts it at the top
    /// of its parent's child list (after any existing folders? or at index 0 — inserting at the
    /// end of existing sibling folders puts folders cleanly grouped at the top when created!),
    /// and returns its immutable UUID.
    pub fn create_folder(&mut self, parent_id: Option<&str>, base_name: &str) -> String {
        let sanitized_base: String = base_name
            .chars()
            .filter(|c| *c != '/' && *c != '\\' && *c != '\0')
            .collect();
        let clean_base = if sanitized_base.trim().is_empty() {
            "New Folder"
        } else {
            sanitized_base.trim()
        };
        let parent_key = parent_id
            .filter(|pid| self.folder(pid).is_some())
            .unwrap_or(SECTION_ROOT_KEY)
            .to_owned();
        if !parent_key.is_empty()
            && let Some(parent_folder) = self.folder_mut(&parent_key)
        {
            parent_folder.collapsed = false;
        }
        let name = self.unique_folder_name_in_parent(&parent_key, clean_base);
        let id = loop {
            let cand = new_uuid_v4();
            if self.folder(&cand).is_none() {
                break cand;
            }
        };
        self.folders.push(VirtualFolder {
            id: id.clone(),
            name,
            collapsed: false,
        });
        let siblings = self.children.entry(parent_key).or_default();
        // Place new folders right after any leading sibling folders so newly created folders
        // are immediately visible at the top of the container without scrolling past 100 items.
        let insert_pos = siblings
            .iter()
            .take_while(|e| matches!(e, OrganizedEntry::Folder { .. }))
            .count();
        siblings.insert(insert_pos, OrganizedEntry::Folder { id: id.clone() });
        self.children.entry(id.clone()).or_default();
        id
    }

    /// Renames `folder_id`, rejecting empty names or duplicate sibling folder names (case-insensitive).
    pub fn rename_folder(&mut self, folder_id: &str, new_name: &str) -> Result<String, String> {
        let trimmed = new_name.trim();
        if trimmed.is_empty() {
            return Err("Folder name cannot be empty.".to_owned());
        }
        if trimmed.contains('/') || trimmed.contains('\\') || trimmed.contains('\0') {
            return Err("Folder name cannot contain path separators.".to_owned());
        }
        if self.folder(folder_id).is_none() {
            return Err("Folder not found.".to_owned());
        }
        let parent_key = self
            .parent_of_entry(&OrganizedEntry::Folder {
                id: folder_id.to_owned(),
            })
            .unwrap_or_default();
        let conflict = self
            .children
            .get(&parent_key)
            .into_iter()
            .flatten()
            .filter_map(|e| match e {
                OrganizedEntry::Folder { id } if id != folder_id => self.folder(id),
                _ => None,
            })
            .any(|f| f.name.eq_ignore_ascii_case(trimmed));
        if conflict {
            return Err(format!(
                "A folder named \"{trimmed}\" already exists in this location."
            ));
        }
        if let Some(f) = self.folder_mut(folder_id) {
            f.name = trimmed.to_owned();
        }
        Ok(trimmed.to_owned())
    }

    pub fn set_folder_collapsed(&mut self, folder_id: &str, collapsed: bool) -> bool {
        if let Some(f) = self.folder_mut(folder_id)
            && f.collapsed != collapsed
        {
            f.collapsed = collapsed;
            return true;
        }
        false
    }

    /// Expands or collapses all folders in the section (or within `subtree_root`).
    pub fn set_all_folders_collapsed(
        &mut self,
        subtree_root: Option<&str>,
        collapsed: bool,
    ) -> bool {
        let mut target_ids: HashSet<String> = HashSet::new();
        if let Some(root_id) = subtree_root {
            let mut stack = vec![root_id.to_owned()];
            while let Some(cur) = stack.pop() {
                if !target_ids.insert(cur.clone()) {
                    continue;
                }
                if let Some(entries) = self.children.get(&cur) {
                    for e in entries {
                        if let OrganizedEntry::Folder { id } = e {
                            stack.push(id.clone());
                        }
                    }
                }
            }
        } else {
            for f in &self.folders {
                target_ids.insert(f.id.clone());
            }
        }
        let mut changed = false;
        for f in &mut self.folders {
            if target_ids.contains(&f.id) && f.collapsed != collapsed {
                f.collapsed = collapsed;
                changed = true;
            }
        }
        changed
    }

    /// Inserts an item key into `folder_id` (`None` = section root) if not already placed.
    pub fn insert_item_in_folder(&mut self, key: String, folder_id: Option<&str>, at_top: bool) {
        let entry = OrganizedEntry::Item { key };
        // Remove any prior occurrence to guarantee uniqueness.
        for list in self.children.values_mut() {
            list.retain(|e| e != &entry);
        }
        let parent_key = folder_id
            .filter(|fid| self.folder(fid).is_some())
            .unwrap_or(SECTION_ROOT_KEY)
            .to_owned();
        if !parent_key.is_empty()
            && let Some(f) = self.folder_mut(&parent_key)
        {
            f.collapsed = false;
        }
        let list = self.children.entry(parent_key).or_default();
        if at_top {
            let pos = list
                .iter()
                .take_while(|e| matches!(e, OrganizedEntry::Folder { .. }))
                .count();
            list.insert(pos, entry);
        } else {
            list.push(entry);
        }
    }

    /// Removes an item key from the tree and clears any display-name override for it.
    pub fn remove_item(&mut self, key: &str) {
        let target = OrganizedEntry::Item {
            key: key.to_owned(),
        };
        for list in self.children.values_mut() {
            list.retain(|e| e != &target);
        }
        self.display_names.remove(key);
    }

    /// Moves `entry` into `target_parent` (`None` = section root) at `target_index`
    /// (`None` = append to end). Rejects dropping a folder into itself or a descendant.
    pub fn move_entry(
        &mut self,
        entry: OrganizedEntry,
        target_parent: Option<&str>,
        target_index: Option<usize>,
    ) -> Result<(), String> {
        let dest_key = match target_parent {
            Some(pid) if !pid.is_empty() => {
                if self.folder(pid).is_none() {
                    return Err("Target folder no longer exists.".to_owned());
                }
                pid.to_owned()
            }
            _ => SECTION_ROOT_KEY.to_owned(),
        };
        if let OrganizedEntry::Folder { id: moving_id } = &entry {
            if self.folder(moving_id).is_none() {
                return Err("Folder no longer exists.".to_owned());
            }
            if !dest_key.is_empty() && self.is_same_or_descendant(moving_id, &dest_key) {
                return Err("Cannot move a folder into itself or one of its subfolders.".to_owned());
            }
            let current_parent = self.parent_of_entry(&entry).unwrap_or_default();
            if current_parent != dest_key
                && let Some(moving_name) = self.folder(moving_id).map(|f| f.name.clone())
            {
                let unique = self.unique_folder_name_in_parent(&dest_key, &moving_name);
                if unique != moving_name
                    && let Some(f) = self.folder_mut(moving_id)
                {
                    f.name = unique;
                }
            }
        }

        // Remove from current parent, adjusting `target_index` if moving within the same container.
        let mut adjusted_idx = target_index;
        for (pk, list) in &mut self.children {
            if let Some(old_pos) = list.iter().position(|e| e == &entry) {
                list.remove(old_pos);
                if pk == &dest_key
                    && let Some(idx) = adjusted_idx
                    && old_pos < idx
                {
                    adjusted_idx = Some(idx.saturating_sub(1));
                }
                break;
            }
        }

        if !dest_key.is_empty()
            && let Some(f) = self.folder_mut(&dest_key)
        {
            f.collapsed = false;
        }
        let dest_list = self.children.entry(dest_key).or_default();
        let insert_at = adjusted_idx.unwrap_or(dest_list.len()).min(dest_list.len());
        dest_list.insert(insert_at, entry);
        Ok(())
    }

    /// Moves `entry` immediately before (`after == false`) or after (`after == true`) `anchor`
    /// inside `anchor`'s parent container.
    pub fn move_entry_relative(
        &mut self,
        entry: OrganizedEntry,
        anchor: &OrganizedEntry,
        after: bool,
    ) -> Result<(), String> {
        if &entry == anchor {
            return Ok(());
        }
        let Some(parent_key) = self.parent_of_entry(anchor) else {
            return Err("Drop target no longer exists.".to_owned());
        };
        let Some(anchor_idx) = self
            .children
            .get(&parent_key)
            .and_then(|list| list.iter().position(|e| e == anchor))
        else {
            return Err("Drop target no longer exists.".to_owned());
        };
        let desired_idx = if after { anchor_idx + 1 } else { anchor_idx };
        let parent_opt = (!parent_key.is_empty()).then_some(parent_key.as_str());
        self.move_entry(entry, parent_opt, Some(desired_idx))
    }

    /// Moves `entry` up (`delta < 0`) or down (`delta > 0`) by 1 slot within its parent container.
    pub fn reorder_sibling(&mut self, entry: &OrganizedEntry, delta: isize) -> bool {
        if delta == 0 {
            return false;
        }
        let parent_key = self.parent_of_entry(entry).unwrap_or_default();
        let Some(list) = self.children.get_mut(&parent_key) else {
            return false;
        };
        let Some(pos) = list.iter().position(|e| e == entry) else {
            return false;
        };
        let target = if delta < 0 {
            pos.saturating_sub(delta.unsigned_abs())
        } else {
            (pos + delta as usize).min(list.len().saturating_sub(1))
        };
        if target == pos {
            return false;
        }
        let moved = list.remove(pos);
        list.insert(target, moved);
        true
    }

    /// Recursively collects all descendant `Item` keys under `folder_id` in DFS order.
    pub fn collect_descendant_items(&self, folder_id: &str) -> Vec<String> {
        let mut items = Vec::new();
        let mut visited: HashSet<String> = HashSet::new();
        fn walk(
            tree: &SectionTree,
            cur: &str,
            visited: &mut HashSet<String>,
            out: &mut Vec<String>,
        ) {
            if !visited.insert(cur.to_owned()) {
                return;
            }
            if let Some(entries) = tree.children.get(cur) {
                for entry in entries {
                    match entry {
                        OrganizedEntry::Item { key } => out.push(key.clone()),
                        OrganizedEntry::Folder { id } => walk(tree, id, visited, out),
                    }
                }
            }
        }
        walk(self, folder_id, &mut visited, &mut items);
        items
    }

    /// Recursively collects all descendant folder IDs under `folder_id` (including `folder_id`).
    pub fn collect_descendant_folders(&self, folder_id: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut visited: HashSet<String> = HashSet::new();
        fn walk(
            tree: &SectionTree,
            cur: &str,
            visited: &mut HashSet<String>,
            out: &mut Vec<String>,
        ) {
            if !visited.insert(cur.to_owned()) {
                return;
            }
            out.push(cur.to_owned());
            if let Some(entries) = tree.children.get(cur) {
                for entry in entries {
                    if let OrganizedEntry::Folder { id } = entry {
                        walk(tree, id, visited, out);
                    }
                }
            }
        }
        walk(self, folder_id, &mut visited, &mut out);
        out
    }

    /// Removes `folder_id` and splices its direct children into its parent at its former slot.
    pub fn delete_folder_keep_contents(&mut self, folder_id: &str) -> bool {
        if self.folder(folder_id).is_none() {
            return false;
        }
        let children_to_lift = self.children.remove(folder_id).unwrap_or_default();
        let target_entry = OrganizedEntry::Folder {
            id: folder_id.to_owned(),
        };
        let parent_key = self.parent_of_entry(&target_entry).unwrap_or_default();
        // Disambiguate any lifted child folder whose name collides with a sibling in `parent_key`.
        for child in &children_to_lift {
            if let OrganizedEntry::Folder { id: cid } = child
                && let Some(cname) = self.folder(cid).map(|f| f.name.clone())
            {
                let unique = self.unique_folder_name_in_parent(&parent_key, &cname);
                if unique != cname
                    && let Some(f) = self.folder_mut(cid)
                {
                    f.name = unique;
                }
            }
        }
        let parent_list = self.children.entry(parent_key).or_default();
        if let Some(pos) = parent_list.iter().position(|e| e == &target_entry) {
            parent_list.remove(pos);
            for (offset, child) in children_to_lift.into_iter().enumerate() {
                parent_list.insert(pos + offset, child);
            }
        } else {
            parent_list.extend(children_to_lift);
        }
        self.folders.retain(|f| f.id != folder_id);
        true
    }

    /// Removes `folder_id` and all nested subfolders/item entries inside it, returning every
    /// descendant item key so the caller can permanently delete those files/records too.
    pub fn delete_folder_and_descendants(&mut self, folder_id: &str) -> Vec<String> {
        if self.folder(folder_id).is_none() {
            return Vec::new();
        }
        let removed_items = self.collect_descendant_items(folder_id);
        let removed_folders: HashSet<String> = self
            .collect_descendant_folders(folder_id)
            .into_iter()
            .collect();
        let target_entry = OrganizedEntry::Folder {
            id: folder_id.to_owned(),
        };
        for list in self.children.values_mut() {
            list.retain(|e| e != &target_entry);
        }
        for fid in &removed_folders {
            self.children.remove(fid);
        }
        self.folders.retain(|f| !removed_folders.contains(&f.id));
        for key in &removed_items {
            self.display_names.remove(key);
        }
        removed_items
    }

    /// Reconciles `self` in-place against the authoritative list of `valid_items` (in default
    /// display order): removes stale items/dangling folders, breaks any cycles, ensures every
    /// folder is reachable from root, and places newly discovered items at root.
    pub fn reconcile(&mut self, valid_items: &[String], insert_new_at_top: bool) {
        let next = self.effective_children(valid_items, insert_new_at_top);
        let valid_set: HashSet<&str> = valid_items.iter().map(String::as_str).collect();
        self.display_names
            .retain(|k, v| valid_set.contains(k.as_str()) && !v.trim().is_empty());
        self.children = next;
    }

    /// Pure non-mutating view of reconciled `children` suitable for rendering `view(&State)`.
    /// Guarantees every valid item and every folder appears at most once, with no cycles.
    pub fn effective_children(
        &self,
        valid_items: &[String],
        insert_new_at_top: bool,
    ) -> BTreeMap<String, Vec<OrganizedEntry>> {
        let valid_item_set: HashSet<&str> = valid_items.iter().map(String::as_str).collect();
        let folder_ids: HashSet<&str> = self.folders.iter().map(|f| f.id.as_str()).collect();
        let mut out: BTreeMap<String, Vec<OrganizedEntry>> = BTreeMap::new();
        let mut seen_folders: HashSet<String> = HashSet::new();
        let mut seen_items: HashSet<String> = HashSet::new();

        fn visit_container(
            tree: &SectionTree,
            container_key: &str,
            valid_item_set: &HashSet<&str>,
            folder_ids: &HashSet<&str>,
            seen_folders: &mut HashSet<String>,
            seen_items: &mut HashSet<String>,
            out: &mut BTreeMap<String, Vec<OrganizedEntry>>,
        ) {
            let mut clean = Vec::new();
            let raw = tree
                .children
                .get(container_key)
                .cloned()
                .unwrap_or_default();
            let mut child_folders_to_visit = Vec::new();
            for entry in raw {
                match entry {
                    OrganizedEntry::Folder { id } => {
                        if folder_ids.contains(id.as_str()) && seen_folders.insert(id.clone()) {
                            clean.push(OrganizedEntry::Folder { id: id.clone() });
                            child_folders_to_visit.push(id);
                        }
                    }
                    OrganizedEntry::Item { key } => {
                        if valid_item_set.contains(key.as_str()) && seen_items.insert(key.clone()) {
                            clean.push(OrganizedEntry::Item { key });
                        }
                    }
                }
            }
            out.insert(container_key.to_owned(), clean);
            for fid in child_folders_to_visit {
                visit_container(
                    tree,
                    &fid,
                    valid_item_set,
                    folder_ids,
                    seen_folders,
                    seen_items,
                    out,
                );
            }
        }

        visit_container(
            self,
            SECTION_ROOT_KEY,
            &valid_item_set,
            &folder_ids,
            &mut seen_folders,
            &mut seen_items,
            &mut out,
        );

        // Attach any orphan folders (e.g. from hand-edited JSON) to root so nothing vanishes.
        let orphan_folders: Vec<String> = self
            .folders
            .iter()
            .filter(|f| !seen_folders.contains(&f.id))
            .map(|f| f.id.clone())
            .collect();
        for fid in orphan_folders {
            if seen_folders.insert(fid.clone()) {
                out.entry(SECTION_ROOT_KEY.to_owned())
                    .or_default()
                    .push(OrganizedEntry::Folder { id: fid.clone() });
                visit_container(
                    self,
                    &fid,
                    &valid_item_set,
                    &folder_ids,
                    &mut seen_folders,
                    &mut seen_items,
                    &mut out,
                );
            }
        }

        // Collect newly discovered items not yet placed in `children`.
        let missing_items: Vec<OrganizedEntry> = valid_items
            .iter()
            .filter(|k| !seen_items.contains(k.as_str()))
            .map(|k| OrganizedEntry::Item { key: k.clone() })
            .collect();
        if !missing_items.is_empty() {
            let root_list = out.entry(SECTION_ROOT_KEY.to_owned()).or_default();
            if insert_new_at_top {
                let insert_pos = root_list
                    .iter()
                    .take_while(|e| matches!(e, OrganizedEntry::Folder { .. }))
                    .count();
                for (offset, entry) in missing_items.into_iter().enumerate() {
                    root_list.insert(insert_pos + offset, entry);
                }
            } else {
                root_list.extend(missing_items);
            }
        }
        out
    }

    pub fn validate(&self, field: &'static str) -> Result<(), ProjectError> {
        let mut seen = HashSet::new();
        for f in &self.folders {
            if f.id.trim().is_empty()
                || f.name.trim().is_empty()
                || f.name.contains('/')
                || f.name.contains('\\')
                || f.name.contains('\0')
                || !seen.insert(f.id.as_str())
            {
                return Err(ProjectError::InvalidPath {
                    field,
                    value: f.id.clone(),
                });
            }
        }
        // Verify no duplicate parent ownership or folder parent cycles exist.
        let mut parent_of: BTreeMap<&str, &str> = BTreeMap::new();
        for (pk, entries) in &self.children {
            for e in entries {
                if let OrganizedEntry::Folder { id } = e
                    && parent_of.insert(id.as_str(), pk.as_str()).is_some()
                {
                    return Err(ProjectError::InvalidPath {
                        field,
                        value: format!("duplicate parent for folder {id}"),
                    });
                }
            }
        }
        for f in &self.folders {
            let mut cur = f.id.as_str();
            let mut visited = HashSet::new();
            while let Some(&p) = parent_of.get(cur) {
                if !visited.insert(cur) {
                    return Err(ProjectError::InvalidPath {
                        field,
                        value: format!("cycle at folder {cur}"),
                    });
                }
                cur = p;
            }
        }
        Ok(())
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
}

impl WorkItem {
    /// Concise single-line discriminator for the Working Queue list (shared by pre-run
    /// `QueuedWorkItem` snapshots and live/completed `QueuedJobItemSummary` rows).
    pub fn queue_summary_subtitle(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        if self.kind == WorkItemKind::VideoConcat {
            parts.push(format!("{} clip(s)", self.inputs.len()));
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
                WorkItemKind::VideoConcat => {}
            }
        }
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
        parts.join(" · ")
    }
}

impl QueuedWorkItem {
    /// Concise single-line discriminator for the Working Queue list so multiple snapshots of
    /// the same source work item are immediately distinguishable.
    pub fn summary_subtitle(&self) -> String {
        let base = self.item.queue_summary_subtitle();
        if let Some((idx, total)) = self.variation_index {
            format!("var {idx}/{total} · {base}")
        } else {
            base
        }
    }

    /// Detailed multi-line hover tooltip exposing the frozen parameters of this queued snapshot.
    pub fn detail_tooltip(&self) -> String {
        let mut lines = vec![format!(
            "{} [{}] (immutable snapshot)",
            self.item.name,
            self.item.kind.badge()
        )];
        if self.item.kind != WorkItemKind::VideoConcat {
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
                WorkItemKind::VideoConcat => {}
            }
        } else {
            lines.push(format!("Clips: {}", self.item.inputs.len()));
        }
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
        lines.join("\n")
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Project {
    pub schema_version: u32,
    pub name: String,
    pub output_dir: String,
    pub assets_dir: String,
    pub prompts_dir: String,
    pub reference_images: Vec<String>,
    pub prompts: ProjectPrompts,
    pub models: ProjectModels,
    pub workflows: Vec<WorkflowRef>,
    pub system: SystemConfig,
    pub work_items: Vec<WorkItem>,
    #[serde(default)]
    pub queued_items: Vec<QueuedWorkItem>,
    pub output_history: Vec<OutputRecord>,
    #[serde(default, skip_serializing_if = "SectionTree::is_empty")]
    pub assets_tree: SectionTree,
    #[serde(default, skip_serializing_if = "SectionTree::is_empty")]
    pub outputs_tree: SectionTree,
}

impl Default for Project {
    fn default() -> Self {
        Self {
            schema_version: PROJECT_SCHEMA_VERSION,
            name: "Untitled".to_owned(),
            output_dir: "outputs".to_owned(),
            assets_dir: "assets".to_owned(),
            prompts_dir: "prompts".to_owned(),
            reference_images: Vec::new(),
            prompts: ProjectPrompts::default(),
            models: ProjectModels::default(),
            workflows: Vec::new(),
            system: SystemConfig::default(),
            work_items: Vec::new(),
            queued_items: Vec::new(),
            output_history: Vec::new(),
            assets_tree: SectionTree::default(),
            outputs_tree: SectionTree::default(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ProjectHandle {
    pub root: PathBuf,
    pub project: Project,
}

#[derive(Debug)]
pub enum ProjectError {
    InvalidName,
    InvalidPath { field: &'static str, value: String },
    DuplicateWorkItemId(String),
    EmptyWorkItemId,
    MissingManifest(PathBuf),
    Io(io::Error),
    Parse(serde_json::Error),
}

impl fmt::Display for ProjectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ProjectError::InvalidName => write!(f, "project name cannot be empty"),
            ProjectError::InvalidPath { field, value } => {
                write!(
                    f,
                    "project field `{field}` must be a safe relative path, got `{value}`"
                )
            }
            ProjectError::DuplicateWorkItemId(id) => {
                write!(f, "duplicate work item id `{id}`")
            }
            ProjectError::EmptyWorkItemId => write!(f, "work item id cannot be empty"),
            ProjectError::MissingManifest(path) => {
                write!(f, "no {PROJECT_FILE} found at {}", path.display())
            }
            ProjectError::Io(e) => write!(f, "project I/O error: {e}"),
            ProjectError::Parse(e) => write!(f, "project JSON error: {e}"),
        }
    }
}

impl std::error::Error for ProjectError {}

impl From<io::Error> for ProjectError {
    fn from(err: io::Error) -> Self {
        ProjectError::Io(err)
    }
}

impl From<serde_json::Error> for ProjectError {
    fn from(err: serde_json::Error) -> Self {
        ProjectError::Parse(err)
    }
}

/// Ensures `rel` is a non-empty, portable relative path with no parent traversal (`..`),
/// root prefixes, or Windows drive letters.
pub fn validate_relative_path(field: &'static str, rel: &str) -> Result<(), ProjectError> {
    let trimmed = rel.trim();
    if trimmed.is_empty()
        || trimmed.contains('\0')
        || trimmed.starts_with('/')
        || trimmed.starts_with('\\')
        || trimmed.contains('\\')
        || (trimmed.len() >= 2 && trimmed.as_bytes()[1] == b':')
    {
        return Err(ProjectError::InvalidPath {
            field,
            value: rel.to_owned(),
        });
    }
    let path = Path::new(trimmed);
    if path.is_absolute() {
        return Err(ProjectError::InvalidPath {
            field,
            value: rel.to_owned(),
        });
    }
    let mut saw_normal = false;
    for comp in path.components() {
        match comp {
            Component::Normal(_) => saw_normal = true,
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(ProjectError::InvalidPath {
                    field,
                    value: rel.to_owned(),
                });
            }
        }
    }
    if !saw_normal {
        return Err(ProjectError::InvalidPath {
            field,
            value: rel.to_owned(),
        });
    }
    Ok(())
}

fn validate_work_item_paths(item: &WorkItem) -> Result<(), ProjectError> {
    validate_relative_path("work_item.output_path", &item.output_path)?;
    if let Some(pf) = &item.prompt_file {
        validate_relative_path("work_item.prompt_file", pf)?;
    }
    for input in &item.inputs {
        if let WorkInput::AssetFile { path, .. } = input {
            validate_relative_path("work_item.inputs.path", path)?;
        }
    }
    for input in &item.audio.inputs {
        if let WorkInput::AssetFile { path, .. } = input {
            validate_relative_path("work_item.audio.inputs.path", path)?;
        }
    }
    Ok(())
}

impl Project {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into().trim().to_owned(),
            ..Self::default()
        }
    }

    /// Returns a fresh immutable UUID v4 for a new work item.
    pub fn next_work_item_id(&self, _prefix: &str) -> String {
        loop {
            let candidate = new_uuid_v4();
            if !self.work_items.iter().any(|w| w.id == candidate) {
                return candidate;
            }
        }
    }

    /// Allocates a guaranteed-unused UUID-based project-relative output path
    /// (`<output_dir>/<uuid>.<ext>`), avoiding collisions with live work items,
    /// `output_history`, and existing files on disk.
    pub fn next_uuid_output_path(&self, project_root: Option<&Path>, ext: &str) -> String {
        let out_dir = self.output_dir.trim_end_matches('/');
        let mut existing_paths: HashSet<String> = self
            .work_items
            .iter()
            .map(|w| w.output_path.to_ascii_lowercase())
            .collect();
        for rec in &self.output_history {
            existing_paths.insert(rec.path.to_ascii_lowercase());
        }
        loop {
            let out_uuid = new_uuid_v4();
            let rel_path = if ext.is_empty() {
                format!("{out_dir}/{out_uuid}")
            } else {
                format!("{out_dir}/{out_uuid}.{ext}")
            };
            if existing_paths.contains(&rel_path.to_ascii_lowercase()) {
                continue;
            }
            if let Some(root) = project_root
                && root.join(&rel_path).exists()
            {
                continue;
            }
            return rel_path;
        }
    }

    /// Computes a consistent, case-insensitive unique copy name (`Base (copy)`, `Base (copy 2)`, …)
    /// after stripping any trailing `(copy)`, `(restored)`, or `(seed N)` suffixes.
    pub fn next_unique_copy_name(&self, source_name: &str) -> String {
        let base = strip_auto_name_suffixes(source_name);
        let base = if base.is_empty() { "Item" } else { base };
        let existing: HashSet<String> = self
            .work_items
            .iter()
            .map(|w| w.name.to_ascii_lowercase())
            .collect();
        let first = format!("{base} (copy)");
        if !existing.contains(&first.to_ascii_lowercase()) {
            return first;
        }
        for n in 2..100_000 {
            let cand = format!("{base} (copy {n})");
            if !existing.contains(&cand.to_ascii_lowercase()) {
                return cand;
            }
        }
        format!("{base} (copy {})", &new_uuid_v4()[..6])
    }

    /// Computes a consistent, case-insensitive unique restored work item name:
    /// reuses the clean base name if available, else `Base (restored)`, `Base (restored 2)`, …
    pub fn next_unique_restore_name(&self, source_name: &str) -> String {
        let base = strip_auto_name_suffixes(source_name);
        let base = if base.is_empty() { "Item" } else { base };
        let existing: HashSet<String> = self
            .work_items
            .iter()
            .map(|w| w.name.to_ascii_lowercase())
            .collect();
        if !existing.contains(&base.to_ascii_lowercase()) {
            return base.to_owned();
        }
        let first = format!("{base} (restored)");
        if !existing.contains(&first.to_ascii_lowercase()) {
            return first;
        }
        for n in 2..100_000 {
            let cand = format!("{base} (restored {n})");
            if !existing.contains(&cand.to_ascii_lowercase()) {
                return cand;
            }
        }
        format!("{base} (restored {})", &new_uuid_v4()[..6])
    }

    /// Computes a unique output display name across `output_history` (`Hero`, `Hero (2)`, `Hero (3)`).
    pub fn next_unique_output_display_name(&self, desired: &str) -> String {
        let trimmed = desired.trim();
        let base = if trimmed.is_empty() {
            "Output"
        } else {
            trimmed
        };
        let existing: HashSet<String> = self
            .output_history
            .iter()
            .map(|r| r.effective_display_name().to_ascii_lowercase())
            .collect();
        if !existing.contains(&base.to_ascii_lowercase()) {
            return base.to_owned();
        }
        for n in 2..100_000 {
            let cand = format!("{base} ({n})");
            if !existing.contains(&cand.to_ascii_lowercase()) {
                return cand;
            }
        }
        format!("{base} ({})", &new_uuid_v4()[..6])
    }

    pub fn section_tree(&self, section: TreeSectionKind) -> &SectionTree {
        match section {
            TreeSectionKind::Assets => &self.assets_tree,
            TreeSectionKind::Outputs => &self.outputs_tree,
        }
    }

    pub fn section_tree_mut(&mut self, section: TreeSectionKind) -> &mut SectionTree {
        match section {
            TreeSectionKind::Assets => &mut self.assets_tree,
            TreeSectionKind::Outputs => &mut self.outputs_tree,
        }
    }

    /// Returns the user-facing display name for a tracked `OutputRecord`.
    pub fn output_display_name(&self, rec: &OutputRecord) -> String {
        rec.effective_display_name()
    }

    /// Returns the user-facing display name for any output path (tracked or untracked).
    pub fn output_display_name_for_path(&self, rel_path: &str) -> String {
        if let Some(rec) = self.output_record_by_path(rel_path) {
            return rec.effective_display_name();
        }
        if let Some(custom) = self.outputs_tree.display_names.get(rel_path)
            && !custom.trim().is_empty()
        {
            return custom.trim().to_owned();
        }
        Path::new(rel_path)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(rel_path)
            .to_owned()
    }

    /// Returns the user-facing display name for an asset relative path.
    pub fn asset_display_name(&self, rel_path: &str) -> String {
        if let Some(custom) = self.assets_tree.display_names.get(rel_path)
            && !custom.trim().is_empty()
        {
            return custom.trim().to_owned();
        }
        Path::new(rel_path)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(rel_path)
            .to_owned()
    }

    /// Updates the editable display name for an output (by `OutputRecord::id` or `rel_path`)
    /// without touching the file on disk or breaking references.
    pub fn rename_output_display_name(
        &mut self,
        output_record_id: Option<&str>,
        rel_path: &str,
        new_name: &str,
    ) -> Result<String, String> {
        let trimmed = new_name.trim();
        if trimmed.is_empty() {
            return Err("Output name cannot be empty.".to_owned());
        }
        if trimmed.contains('\0') {
            return Err("Output name contains an invalid character.".to_owned());
        }
        if let Some(oid) = output_record_id
            && let Some(rec) = self.output_history.iter_mut().find(|r| r.id == oid)
        {
            rec.display_name = trimmed.to_owned();
            return Ok(trimmed.to_owned());
        }
        if let Some(rec) = self.output_history.iter_mut().find(|r| r.path == rel_path) {
            rec.display_name = trimmed.to_owned();
            return Ok(trimmed.to_owned());
        }
        self.outputs_tree
            .display_names
            .insert(rel_path.to_owned(), trimmed.to_owned());
        Ok(trimmed.to_owned())
    }

    /// Updates the editable display name for an asset without mutating its file on disk.
    pub fn rename_asset_display_name(
        &mut self,
        rel_path: &str,
        new_name: &str,
    ) -> Result<String, String> {
        let trimmed = new_name.trim();
        if trimmed.is_empty() {
            return Err("Asset name cannot be empty.".to_owned());
        }
        if trimmed.contains('\0') {
            return Err("Asset name contains an invalid character.".to_owned());
        }
        self.assets_tree
            .display_names
            .insert(rel_path.to_owned(), trimmed.to_owned());
        Ok(trimmed.to_owned())
    }

    /// Populates `display_name` on legacy v5 `OutputRecord`s that were saved before display
    /// names existed, keeping behavior transparent and backwards-compatible.
    pub fn migrate_legacy_display_names(&mut self) {
        for rec in &mut self.output_history {
            if rec.display_name.trim().is_empty() {
                rec.display_name = rec.effective_display_name();
            }
        }
    }

    /// Returns a guaranteed-unused `(display_name, output_path)` pair that does not collide
    /// with any active work item name/output, any historical `OutputRecord` path, or any file
    /// currently on disk under `project_root` (preventing new work items from previewing stale
    /// outputs after clearing the workspace).
    pub fn next_unique_work_item_name_and_path(
        &self,
        project_root: Option<&Path>,
        base: &str,
        ext: &str,
    ) -> (String, String) {
        let existing_names: HashSet<String> = self
            .work_items
            .iter()
            .map(|w| w.name.to_ascii_lowercase())
            .collect();
        for n in 1..100_000 {
            let candidate = format!("{base} {n}");
            if existing_names.contains(&candidate.to_ascii_lowercase()) {
                continue;
            }
            let rel_path = self.next_uuid_output_path(project_root, ext);
            return (candidate, rel_path);
        }
        let fallback_id = new_uuid_v4();
        let short = &fallback_id[..8];
        (
            format!("{base} {short}"),
            self.next_uuid_output_path(project_root, ext),
        )
    }

    /// Checks whether renaming `work_item_id` to `proposed_name` would conflict with any
    /// other work item's display name (case-insensitive). Returns `Some(reason)` on conflict.
    pub fn check_work_item_name_conflict(
        &self,
        work_item_id: &str,
        proposed_name: &str,
    ) -> Option<String> {
        let trimmed = proposed_name.trim();
        if trimmed.is_empty() {
            return Some("Work item name cannot be empty.".to_owned());
        }
        if let Some(other) = self
            .work_items
            .iter()
            .find(|w| w.id != work_item_id && w.name.eq_ignore_ascii_case(trimmed))
        {
            return Some(format!(
                "A work item named \"{}\" already exists. Please choose a unique name.",
                other.name
            ));
        }
        None
    }

    /// Returns the on-disk relative output path of `work_item_id` if it has already been
    /// generated (checking its latest `OutputRecord` first, then `wi.output_path`).
    pub fn generated_output_path_for_work_item(
        &self,
        project_root: &Path,
        work_item_id: &str,
    ) -> Option<String> {
        if let Some(rec) = self.latest_output_for_work_item(work_item_id)
            && project_root.join(&rec.path).is_file()
        {
            return Some(rec.path.clone());
        }
        let wi = self.work_items.iter().find(|w| w.id == work_item_id)?;
        if !wi.output_path.trim().is_empty() && project_root.join(&wi.output_path).is_file() {
            return Some(wi.output_path.clone());
        }
        None
    }

    /// Returns the transitive list of dependent work item IDs (in project order) that would break
    /// if `parent_id` were deleted and therefore require user cascade-delete confirmation.
    ///
    /// If `parent_id` has **already been generated** on disk, returns an empty list because
    /// downstream dependents can preserve its generated output snapshot cleanly instead of being
    /// deleted. If `parent_id` has **not yet been generated**, returns all downstream dependents
    /// chained through ungenerated work items (stopping any transitive branch whose intermediate
    /// work item already has a generated output on disk).
    pub fn dependent_work_items_requiring_cascade(
        &self,
        project_root: &Path,
        parent_id: &str,
    ) -> Vec<String> {
        if self
            .generated_output_path_for_work_item(project_root, parent_id)
            .is_some()
        {
            return Vec::new();
        }
        let mut ungenerated_deleted: HashSet<String> = HashSet::new();
        ungenerated_deleted.insert(parent_id.to_owned());
        let mut cascade_ids: HashSet<String> = HashSet::new();
        let mut changed = true;
        while changed {
            changed = false;
            for item in &self.work_items {
                if item.id == parent_id || cascade_ids.contains(&item.id) {
                    continue;
                }
                let depends_on_ungenerated = item
                    .inputs
                    .iter()
                    .chain(item.audio.inputs.iter())
                    .any(|inp| match inp {
                        WorkInput::WorkItemOutput { work_item_id, .. } => {
                            ungenerated_deleted.contains(work_item_id)
                        }
                        _ => false,
                    });
                if depends_on_ungenerated {
                    cascade_ids.insert(item.id.clone());
                    if self
                        .generated_output_path_for_work_item(project_root, &item.id)
                        .is_none()
                    {
                        ungenerated_deleted.insert(item.id.clone());
                    }
                    changed = true;
                }
            }
        }
        self.work_items
            .iter()
            .filter(|w| cascade_ids.contains(&w.id))
            .map(|w| w.id.clone())
            .collect()
    }

    /// Archives `upstream_output_rel` into `.provenance/` and rewrites any downstream
    /// `WorkInput::WorkItemOutput` referencing `upstream_id` (across live work items) to that
    /// immutable preserved `AssetFile`, keeping `input_descriptions` and hashes intact.
    /// Returns the number of downstream work items whose reference was preserved.
    pub fn preserve_upstream_output_for_dependents(
        &mut self,
        project_root: &Path,
        upstream_id: &str,
        upstream_output_rel: &str,
    ) -> usize {
        let Ok(Some(blob_rel)) =
            archive_work_item_input_to_provenance(project_root, upstream_output_rel)
        else {
            return 0;
        };
        let mut preserved_items = 0usize;
        for item in &mut self.work_items {
            if item.id == upstream_id {
                continue;
            }
            let mut item_updated = false;
            for inp in item.inputs.iter_mut().chain(item.audio.inputs.iter_mut()) {
                if let WorkInput::WorkItemOutput { work_item_id, role } = inp
                    && work_item_id == upstream_id
                {
                    *inp = WorkInput::AssetFile {
                        path: blob_rel.clone(),
                        role: *role,
                    };
                    item_updated = true;
                }
            }
            if item_updated {
                preserved_items += 1;
            }
        }
        preserved_items
    }

    /// Safety-net helper run before unlinking a project asset or output file: if any live work
    /// item or queued snapshot still directly references `match_rel_path` or `match_output_id`,
    /// archives that file into `.provenance/` and rewrites those inputs to the preserved blob so
    /// no reference is ever lost or broken.
    pub fn preserve_reference_on_work_items(
        &mut self,
        project_root: &Path,
        match_rel_path: Option<&str>,
        match_output_id: Option<&str>,
    ) -> bool {
        let resolve_path = |inp: &WorkInput| -> Option<String> {
            match inp {
                WorkInput::AssetFile { path, .. }
                    if match_rel_path.is_some_and(|p| p == path.as_str()) =>
                {
                    Some(path.clone())
                }
                WorkInput::OutputRef { output_id, .. }
                    if match_output_id.is_some_and(|oid| oid == output_id.as_str())
                        || match_rel_path.is_some_and(|p| {
                            self.output_record_by_id(output_id)
                                .is_some_and(|r| r.path == p)
                        }) =>
                {
                    self.output_record_by_id(output_id)
                        .map(|r| r.path.clone())
                        .or_else(|| match_rel_path.map(str::to_owned))
                }
                _ => None,
            }
        };

        let mut source_path: Option<String> = None;
        for wi in &self.work_items {
            for inp in wi.inputs.iter().chain(wi.audio.inputs.iter()) {
                if let Some(p) = resolve_path(inp) {
                    source_path = Some(p);
                    break;
                }
            }
            if source_path.is_some() {
                break;
            }
        }
        if source_path.is_none() {
            for q in &self.queued_items {
                for wi in std::iter::once(&q.item).chain(q.upstream_snapshots.iter()) {
                    for inp in wi.inputs.iter().chain(wi.audio.inputs.iter()) {
                        if let Some(p) = resolve_path(inp) {
                            source_path = Some(p);
                            break;
                        }
                    }
                    if source_path.is_some() {
                        break;
                    }
                }
                if source_path.is_some() {
                    break;
                }
            }
        }
        let Some(src_rel) = source_path else {
            return false;
        };
        let Ok(Some(blob_rel)) = archive_work_item_input_to_provenance(project_root, &src_rel)
        else {
            return false;
        };

        let matching_output_ids: HashSet<String> = self
            .output_history
            .iter()
            .filter(|r| {
                match_output_id.is_some_and(|oid| r.id == oid)
                    || match_rel_path.is_some_and(|p| r.path == p)
            })
            .map(|r| r.id.clone())
            .collect();

        let rewrite_inputs = |inputs: &mut [WorkInput]| -> bool {
            let mut changed = false;
            for inp in inputs.iter_mut() {
                let role = match inp {
                    WorkInput::AssetFile { path, role }
                        if match_rel_path.is_some_and(|p| p == path.as_str()) =>
                    {
                        Some(*role)
                    }
                    WorkInput::OutputRef { output_id, role }
                        if match_output_id.is_some_and(|oid| oid == output_id.as_str())
                            || matching_output_ids.contains(output_id) =>
                    {
                        Some(*role)
                    }
                    _ => None,
                };
                if let Some(role) = role {
                    *inp = WorkInput::AssetFile {
                        path: blob_rel.clone(),
                        role,
                    };
                    changed = true;
                }
            }
            changed
        };

        let mut any_changed = false;
        for wi in &mut self.work_items {
            any_changed |= rewrite_inputs(&mut wi.inputs);
            any_changed |= rewrite_inputs(&mut wi.audio.inputs);
        }
        for q in &mut self.queued_items {
            any_changed |= rewrite_inputs(&mut q.item.inputs);
            any_changed |= rewrite_inputs(&mut q.item.audio.inputs);
            for up in &mut q.upstream_snapshots {
                any_changed |= rewrite_inputs(&mut up.inputs);
                any_changed |= rewrite_inputs(&mut up.audio.inputs);
            }
        }
        any_changed
    }

    /// Collects every `.provenance/...` relative blob path currently kept alive by
    /// `output_history`, live `work_items`, or immutable `queued_items`.
    pub fn collect_live_provenance_blobs(&self) -> HashSet<String> {
        let mut live = HashSet::new();
        for rec in &self.output_history {
            for blob in &rec.provenance_blobs {
                if is_preserved_input_path(&blob.blob_path) {
                    live.insert(blob.blob_path.clone());
                }
            }
        }
        let mut collect_item = |wi: &WorkItem| {
            if let Some(pf) = &wi.prompt_file
                && is_preserved_input_path(pf)
            {
                live.insert(pf.clone());
            }
            for inp in wi.inputs.iter().chain(wi.audio.inputs.iter()) {
                if let WorkInput::AssetFile { path, .. } = inp
                    && is_preserved_input_path(path)
                {
                    live.insert(path.clone());
                }
            }
        };
        for wi in &self.work_items {
            collect_item(wi);
        }
        for q in &self.queued_items {
            collect_item(&q.item);
            for up in &q.upstream_snapshots {
                collect_item(up);
            }
        }
        live
    }

    /// Collects `.provenance/...` blob paths referenced by live `work_items` and `queued_items`
    /// (excluding historical `output_history` blobs).
    pub fn collect_active_item_provenance_blobs(&self) -> HashSet<String> {
        let mut live = HashSet::new();
        let mut collect_item = |wi: &WorkItem| {
            if let Some(pf) = &wi.prompt_file
                && is_preserved_input_path(pf)
            {
                live.insert(pf.clone());
            }
            for inp in wi.inputs.iter().chain(wi.audio.inputs.iter()) {
                if let WorkInput::AssetFile { path, .. } = inp
                    && is_preserved_input_path(path)
                {
                    live.insert(path.clone());
                }
            }
        };
        for wi in &self.work_items {
            collect_item(wi);
        }
        for q in &self.queued_items {
            collect_item(&q.item);
            for up in &q.upstream_snapshots {
                collect_item(up);
            }
        }
        live
    }

    /// Returns the transitive list of work item IDs (in project order) that depend on
    /// `parent_id` via `WorkInput::WorkItemOutput`.
    #[cfg(test)]
    pub fn dependent_work_items(&self, parent_id: &str) -> Vec<String> {
        let mut affected: HashSet<String> = HashSet::new();
        affected.insert(parent_id.to_owned());
        let mut changed = true;
        while changed {
            changed = false;
            for item in &self.work_items {
                if affected.contains(&item.id) {
                    continue;
                }
                let depends =
                    item.inputs
                        .iter()
                        .chain(item.audio.inputs.iter())
                        .any(|inp| match inp {
                            WorkInput::WorkItemOutput { work_item_id, .. } => {
                                affected.contains(work_item_id)
                            }
                            _ => false,
                        });
                if depends {
                    affected.insert(item.id.clone());
                    changed = true;
                }
            }
        }
        affected.remove(parent_id);
        self.work_items
            .iter()
            .filter(|w| affected.contains(&w.id))
            .map(|w| w.id.clone())
            .collect()
    }

    /// Restores ONLY the target work item from `record_id` (without recreating upstream work
    /// items). Any `WorkInput::WorkItemOutput` or `WorkInput::OutputRef` references whose files
    /// are still retained stay linked as `OutputRef`; any deleted/replaced assets, upstream
    /// outputs, or prompt files are recovered from `record.provenance_blobs` into the project.
    pub fn restore_single_work_item_from_record(
        &mut self,
        record_id: &str,
        project_root: Option<&Path>,
    ) -> Result<RestoreOutcome, String> {
        let record = self
            .output_history
            .iter()
            .find(|r| r.id == record_id)
            .cloned()
            .ok_or_else(|| format!("Output record `{record_id}` not found"))?;

        let mut item = record.work_item_snapshot.clone();
        let final_id = self.next_work_item_id("wi");
        let ext = Path::new(&item.output_path)
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_else(|| item.kind.default_output_ext())
            .to_owned();
        let unique_name = self.next_unique_restore_name(&item.name);
        let unique_path = self.next_uuid_output_path(project_root, &ext);

        item.id = final_id.clone();
        item.name = unique_name;
        item.output_path = unique_path;

        let mut outcome = RestoreOutcome {
            restored_work_item_ids: vec![final_id],
            restored_files: Vec::new(),
            missing_files: Vec::new(),
        };

        let resolve_inputs_for_single = |inputs: Vec<WorkInput>,
                                         output_history: &[OutputRecord],
                                         work_items: &[WorkItem],
                                         assets_dir: &str,
                                         outcome: &mut RestoreOutcome|
         -> Vec<WorkInput> {
            let mut out = Vec::with_capacity(inputs.len());
            for inp in inputs {
                match inp {
                    WorkInput::WorkItemOutput { work_item_id, role } => {
                        let existing_rec = output_history
                            .iter()
                            .find(|r| {
                                r.work_item_id == work_item_id
                                    && project_root.is_none_or(|root| root.join(&r.path).is_file())
                            })
                            .or_else(|| {
                                record
                                    .upstream_snapshots
                                    .iter()
                                    .find(|u| u.id == work_item_id)
                                    .and_then(|up_snap| {
                                        output_history.iter().find(|r| {
                                            r.path == up_snap.output_path
                                                && project_root
                                                    .is_none_or(|root| root.join(&r.path).is_file())
                                        })
                                    })
                            });
                        if let Some(up_rec) = existing_rec {
                            out.push(WorkInput::OutputRef {
                                output_id: up_rec.id.clone(),
                                role,
                            });
                        } else if let Some(up_snap) = record
                            .upstream_snapshots
                            .iter()
                            .find(|u| u.id == work_item_id)
                        {
                            let restored_path = recover_input_path_from_provenance(
                                project_root,
                                assets_dir,
                                &record.provenance_blobs,
                                &up_snap.output_path,
                                None,
                                true,
                                outcome,
                            );
                            out.push(WorkInput::AssetFile {
                                path: restored_path,
                                role,
                            });
                        } else if work_items.iter().any(|w| w.id == work_item_id) {
                            out.push(WorkInput::WorkItemOutput { work_item_id, role });
                        } else {
                            outcome
                                .missing_files
                                .push(format!("upstream work item ({work_item_id})"));
                            out.push(WorkInput::WorkItemOutput { work_item_id, role });
                        }
                    }
                    WorkInput::OutputRef { output_id, role } => {
                        let still_present = output_history
                            .iter()
                            .find(|r| r.id == output_id)
                            .is_some_and(|r| {
                                project_root.is_none_or(|root| root.join(&r.path).is_file())
                            });
                        if still_present {
                            out.push(WorkInput::OutputRef { output_id, role });
                        } else if let Some(blob) = record
                            .provenance_blobs
                            .iter()
                            .find(|b| b.output_record_id.as_deref() == Some(output_id.as_str()))
                        {
                            let restored_path = recover_input_path_from_provenance(
                                project_root,
                                assets_dir,
                                &record.provenance_blobs,
                                &blob.original_path,
                                Some(output_id.as_str()),
                                true,
                                outcome,
                            );
                            out.push(WorkInput::AssetFile {
                                path: restored_path,
                                role,
                            });
                        } else {
                            outcome.missing_files.push(format!("output ({output_id})"));
                            out.push(WorkInput::OutputRef { output_id, role });
                        }
                    }
                    WorkInput::AssetFile { path, role } => {
                        let restored_path = recover_input_path_from_provenance(
                            project_root,
                            assets_dir,
                            &record.provenance_blobs,
                            &path,
                            None,
                            false,
                            outcome,
                        );
                        out.push(WorkInput::AssetFile {
                            path: restored_path,
                            role,
                        });
                    }
                }
            }
            out
        };

        item.inputs = resolve_inputs_for_single(
            item.inputs,
            &self.output_history,
            &self.work_items,
            &self.assets_dir,
            &mut outcome,
        );
        item.audio.inputs = resolve_inputs_for_single(
            item.audio.inputs,
            &self.output_history,
            &self.work_items,
            &self.assets_dir,
            &mut outcome,
        );
        if let Some(pf) = item.prompt_file.clone() {
            let restored_pf = recover_input_path_from_provenance(
                project_root,
                &self.assets_dir,
                &record.provenance_blobs,
                &pf,
                None,
                false,
                &mut outcome,
            );
            item.prompt_file = Some(restored_pf);
        }

        self.work_items.push(item);
        Ok(outcome)
    }

    pub fn next_output_record_id(&self) -> String {
        loop {
            let candidate = new_uuid_v4();
            if !self.output_history.iter().any(|o| o.id == candidate) {
                return candidate;
            }
        }
    }

    /// Appends an immutable `OutputRecord` provenance bundle capturing the full work item
    /// snapshot, transitive upstream snapshots, and current `SystemConfig`.
    #[cfg(test)]
    pub fn record_output(
        &mut self,
        output_path: String,
        size_bytes: u64,
        produced_item: WorkItem,
        upstream_items: Vec<WorkItem>,
    ) -> OutputRecord {
        self.record_output_with_provenance(
            output_path,
            size_bytes,
            produced_item,
            upstream_items,
            Vec::new(),
        )
    }

    /// Appends an immutable `OutputRecord` provenance bundle alongside content-addressed
    /// `ProvenanceBlob` backups of every input file used to generate the output.
    #[cfg(test)]
    pub fn record_output_with_provenance(
        &mut self,
        output_path: String,
        size_bytes: u64,
        produced_item: WorkItem,
        upstream_items: Vec<WorkItem>,
        provenance_blobs: Vec<ProvenanceBlob>,
    ) -> OutputRecord {
        self.record_output_with_display_name(
            output_path,
            size_bytes,
            produced_item,
            upstream_items,
            provenance_blobs,
            None,
        )
    }

    /// Appends an immutable `OutputRecord` with an optional explicit `display_name_override`
    /// (for variations or multi-image batches) and registers the new output at the top of
    /// `outputs_tree` when custom folder/order state exists.
    pub fn record_output_with_display_name(
        &mut self,
        output_path: String,
        size_bytes: u64,
        mut produced_item: WorkItem,
        upstream_items: Vec<WorkItem>,
        provenance_blobs: Vec<ProvenanceBlob>,
        display_name_override: Option<String>,
    ) -> OutputRecord {
        let created_unix_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let clean_wi_name = strip_auto_name_suffixes(&produced_item.name).to_owned();
        if !clean_wi_name.is_empty() && clean_wi_name != produced_item.name {
            // Preserve clean base work item name in snapshot provenance so restoring never stacks suffixes.
            produced_item.name = clean_wi_name;
        }
        let desired_display = display_name_override
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| {
                if !produced_item.name.trim().is_empty() {
                    produced_item.name.clone()
                } else {
                    Path::new(&output_path)
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("Output")
                        .to_owned()
                }
            });
        let display_name = self.next_unique_output_display_name(&desired_display);
        let record = OutputRecord {
            id: self.next_output_record_id(),
            work_item_id: produced_item.id.clone(),
            work_item_name: produced_item.name.clone(),
            display_name,
            path: output_path,
            created_unix_secs,
            size_bytes,
            work_item_snapshot: produced_item,
            upstream_snapshots: upstream_items,
            system_snapshot: Some(self.system.clone()),
            provenance_blobs,
        };
        // Keep newest first in `output_history` so the Outputs list shows latest creations at top.
        self.output_history.insert(0, record.clone());
        if !self.outputs_tree.children.is_empty() || !self.outputs_tree.folders.is_empty() {
            self.outputs_tree
                .insert_item_in_folder(record.id.clone(), None, true);
        }
        record
    }

    pub fn latest_output_for_work_item(&self, work_item_id: &str) -> Option<&OutputRecord> {
        self.output_history
            .iter()
            .find(|r| r.work_item_id == work_item_id)
    }

    pub fn output_record_by_id(&self, record_id: &str) -> Option<&OutputRecord> {
        self.output_history.iter().find(|r| r.id == record_id)
    }

    pub fn output_record_by_path(&self, rel_path: &str) -> Option<&OutputRecord> {
        self.output_history.iter().find(|r| r.path == rel_path)
    }

    /// Captures a deep-cloned, immutable `QueuedWorkItem` snapshot of `work_item_id` (plus
    /// frozen snapshots of any transitive upstream `WorkItemOutput` dependencies) and appends
    /// it to `self.queued_items`. Editing or deleting the live work item afterwards never
    /// alters this queued entry.
    pub fn enqueue_work_item(&mut self, work_item_id: &str) -> Option<QueuedWorkItem> {
        self.enqueue_work_item_with_active(work_item_id, &BTreeMap::new())
    }

    /// Same as `enqueue_work_item`, but also checks `active_snapshots` (items currently
    /// executing in an active local or LAN run) so a downstream work item added mid-run links
    /// directly to the in-flight upstream snapshot instead of regenerating it redundantly.
    fn collect_upstream_snapshots_for_enqueue(
        &self,
        source: &WorkItem,
        active_snapshots: &BTreeMap<String, QueuedWorkItem>,
    ) -> (Vec<WorkItem>, BTreeMap<String, String>) {
        let mut upstream_snapshots: Vec<WorkItem> = Vec::new();
        let mut linked_queue_deps: BTreeMap<String, String> = BTreeMap::new();
        let mut seen: HashSet<String> = HashSet::new();
        seen.insert(source.id.clone());

        let mut stack: Vec<String> = Vec::new();
        let collect_refs = |w: &WorkItem, out: &mut Vec<String>| {
            let audio_slice: &[WorkInput] = if w.audio.enabled {
                &w.audio.inputs
            } else {
                &[]
            };
            for inp in w.inputs.iter().chain(audio_slice.iter()) {
                if let WorkInput::WorkItemOutput { work_item_id, .. } = inp {
                    out.push(work_item_id.clone());
                }
            }
        };
        collect_refs(source, &mut stack);

        while let Some(up_id) = stack.pop() {
            if !seen.insert(up_id.clone()) {
                continue;
            }
            if let Some(latest_queued) = self
                .queued_items
                .iter()
                .rev()
                .find(|q| q.source_work_item_id == up_id)
            {
                linked_queue_deps.insert(up_id.clone(), latest_queued.id.clone());
                let mut frozen = latest_queued.item.clone();
                frozen.id = up_id.clone();
                collect_refs(&frozen, &mut stack);
                upstream_snapshots.push(frozen);
                for gp in &latest_queued.upstream_snapshots {
                    if seen.insert(gp.id.clone()) {
                        upstream_snapshots.push(gp.clone());
                    }
                }
            } else if let Some(active_q) = active_snapshots
                .values()
                .rev()
                .find(|q| q.source_work_item_id == up_id)
            {
                linked_queue_deps.insert(up_id.clone(), active_q.id.clone());
                let mut frozen = active_q.item.clone();
                frozen.id = up_id.clone();
                collect_refs(&frozen, &mut stack);
                upstream_snapshots.push(frozen);
                for gp in &active_q.upstream_snapshots {
                    if seen.insert(gp.id.clone()) {
                        upstream_snapshots.push(gp.clone());
                    }
                }
            } else if let Some(live_up) = self.work_items.iter().find(|w| w.id == up_id) {
                collect_refs(live_up, &mut stack);
                upstream_snapshots.push(live_up.clone());
            }
        }
        (upstream_snapshots, linked_queue_deps)
    }

    pub fn enqueue_work_item_with_active(
        &mut self,
        work_item_id: &str,
        active_snapshots: &BTreeMap<String, QueuedWorkItem>,
    ) -> Option<QueuedWorkItem> {
        let source = self
            .work_items
            .iter()
            .find(|w| w.id == work_item_id)?
            .clone();
        let (upstream_snapshots, linked_queue_deps) =
            self.collect_upstream_snapshots_for_enqueue(&source, active_snapshots);

        let entry = QueuedWorkItem {
            id: new_uuid_v4(),
            source_work_item_id: source.id.clone(),
            item: source,
            upstream_snapshots,
            linked_queue_deps,
            variation_of: None,
            variation_batch_id: None,
            variation_index: None,
        };
        self.queued_items.push(entry.clone());
        Some(entry)
    }

    /// Appends `seeds.len()` immutable seed-variation `QueuedWorkItem` snapshots of
    /// `base_work_item_id` into `self.queued_items` without modifying `self.work_items`.
    /// All variations share a `variation_batch_id` so upstream dependencies are planned once
    /// when run together, while each entry remains self-contained if others are removed with `-`.
    pub fn enqueue_variations_with_active(
        &mut self,
        base_work_item_id: &str,
        seeds: &[u64],
        audio_seeds: Option<&[u64]>,
        active_snapshots: &BTreeMap<String, QueuedWorkItem>,
    ) -> Option<Vec<QueuedWorkItem>> {
        if seeds.is_empty() {
            return None;
        }
        let source = self
            .work_items
            .iter()
            .find(|w| w.id == base_work_item_id)?
            .clone();
        if source.kind == WorkItemKind::VideoConcat {
            return None;
        }
        let (upstream_snapshots, linked_queue_deps) =
            self.collect_upstream_snapshots_for_enqueue(&source, active_snapshots);

        let batch_id = new_uuid_v4();
        let clean_base_name = strip_auto_name_suffixes(&source.name).to_owned();
        let mut used_paths: HashSet<String> = HashSet::with_capacity(seeds.len());
        let mut added = Vec::with_capacity(seeds.len());
        let total = seeds.len();

        for (idx, &seed) in seeds.iter().enumerate() {
            let mut item = source.clone();
            // Keep `item.name` clean (never append `(seed XXXX)` to work item name so restoring
            // or re-running variations never stacks `(seed XXXX) (seed YYYY)`).
            item.name = clean_base_name.clone();
            item.tuning.seed = seed;
            if item.kind == WorkItemKind::VideoGenerate
                && item.audio.enabled
                && let Some(a_seed) = audio_seeds.and_then(|s| s.get(idx).copied())
            {
                item.audio.tuning.seed = a_seed;
            }
            let base_out = variation_output_path(&source.output_path, seed);
            let mut out_path = base_out.clone();
            let mut collision_n = 2usize;
            while !used_paths.insert(out_path.to_ascii_lowercase()) {
                out_path = match base_out.rsplit_once('.') {
                    Some((stem, ext)) => format!("{stem}-v{collision_n}.{ext}"),
                    None => format!("{base_out}-v{collision_n}"),
                };
                collision_n += 1;
            }
            item.output_path = out_path;

            let entry = QueuedWorkItem {
                id: new_uuid_v4(),
                source_work_item_id: source.id.clone(),
                item,
                upstream_snapshots: upstream_snapshots.clone(),
                linked_queue_deps: linked_queue_deps.clone(),
                variation_of: Some(source.id.clone()),
                variation_batch_id: Some(batch_id.clone()),
                variation_index: Some((idx + 1, total)),
            };
            self.queued_items.push(entry.clone());
            added.push(entry);
        }
        Some(added)
    }

    /// Removes a specific queued entry by its unique `QueuedWorkItem::id`.
    pub fn remove_queued_item(&mut self, queue_entry_id: &str) -> Option<QueuedWorkItem> {
        let pos = self
            .queued_items
            .iter()
            .position(|q| q.id == queue_entry_id)?;
        Some(self.queued_items.remove(pos))
    }

    /// Counts how many pending immutable snapshots in `self.queued_items` originated from
    /// `work_item_id`.
    pub fn queued_count_for_work_item(&self, work_item_id: &str) -> usize {
        self.queued_items
            .iter()
            .filter(|q| q.source_work_item_id == work_item_id)
            .count()
    }

    /// Restores the work item (and any upstream work items in its immutable provenance bundle)
    /// as brand-new work items with fresh UUIDs, remapping internal `WorkItemOutput` links and
    /// recovering any deleted/replaced assets, external `OutputRef` inputs, or prompt files
    /// from `record.provenance_blobs`.
    pub fn restore_from_output_record(
        &mut self,
        record_id: &str,
        project_root: Option<&Path>,
    ) -> Result<RestoreOutcome, String> {
        let record = self
            .output_history
            .iter()
            .find(|r| r.id == record_id)
            .cloned()
            .ok_or_else(|| format!("Output record `{record_id}` not found"))?;

        let mut snapshots = record.upstream_snapshots.clone();
        snapshots.push(record.work_item_snapshot.clone());

        let mut id_remap: BTreeMap<String, String> = BTreeMap::new();
        let mut outcome = RestoreOutcome {
            restored_work_item_ids: Vec::with_capacity(snapshots.len()),
            restored_files: Vec::new(),
            missing_files: Vec::new(),
        };

        for mut item in snapshots {
            let old_id = item.id.clone();
            let final_id = self.next_work_item_id("wi");
            let ext = Path::new(&item.output_path)
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or_else(|| item.kind.default_output_ext())
                .to_owned();
            let unique_name = self.next_unique_restore_name(&item.name);
            let unique_path = self.next_uuid_output_path(project_root, &ext);

            id_remap.insert(old_id, final_id.clone());
            item.id = final_id.clone();
            item.name = unique_name;
            item.output_path = unique_path;

            // Remap upstream WorkItemOutput links and restore any deleted assets / OutputRef files.
            let remap_inputs = |inputs: Vec<WorkInput>,
                                id_remap: &BTreeMap<String, String>,
                                output_history: &[OutputRecord],
                                assets_dir: &str,
                                outcome: &mut RestoreOutcome|
             -> Vec<WorkInput> {
                let mut out = Vec::with_capacity(inputs.len());
                for inp in inputs {
                    match inp {
                        WorkInput::WorkItemOutput { work_item_id, role } => {
                            let mapped = id_remap
                                .get(work_item_id.as_str())
                                .cloned()
                                .unwrap_or(work_item_id);
                            out.push(WorkInput::WorkItemOutput {
                                work_item_id: mapped,
                                role,
                            });
                        }
                        WorkInput::AssetFile { path, role } => {
                            let restored_path = recover_input_path_from_provenance(
                                project_root,
                                assets_dir,
                                &record.provenance_blobs,
                                &path,
                                None,
                                false,
                                outcome,
                            );
                            out.push(WorkInput::AssetFile {
                                path: restored_path,
                                role,
                            });
                        }
                        WorkInput::OutputRef { output_id, role } => {
                            let still_present = output_history
                                .iter()
                                .find(|r| r.id == output_id)
                                .is_some_and(|r| {
                                    project_root.is_none_or(|root| root.join(&r.path).is_file())
                                });
                            if still_present {
                                out.push(WorkInput::OutputRef { output_id, role });
                            } else if let Some(blob) = record
                                .provenance_blobs
                                .iter()
                                .find(|b| b.output_record_id.as_deref() == Some(output_id.as_str()))
                            {
                                let restored_path = recover_input_path_from_provenance(
                                    project_root,
                                    assets_dir,
                                    &record.provenance_blobs,
                                    &blob.original_path,
                                    Some(output_id.as_str()),
                                    true,
                                    outcome,
                                );
                                out.push(WorkInput::AssetFile {
                                    path: restored_path,
                                    role,
                                });
                            } else {
                                outcome.missing_files.push(format!("output ({output_id})"));
                                out.push(WorkInput::OutputRef { output_id, role });
                            }
                        }
                    }
                }
                out
            };

            item.inputs = remap_inputs(
                item.inputs,
                &id_remap,
                &self.output_history,
                &self.assets_dir,
                &mut outcome,
            );
            item.audio.inputs = remap_inputs(
                item.audio.inputs,
                &id_remap,
                &self.output_history,
                &self.assets_dir,
                &mut outcome,
            );
            if let Some(pf) = item.prompt_file.clone() {
                let restored_pf = recover_input_path_from_provenance(
                    project_root,
                    &self.assets_dir,
                    &record.provenance_blobs,
                    &pf,
                    None,
                    false,
                    &mut outcome,
                );
                item.prompt_file = Some(restored_pf);
            }

            self.work_items.push(item);
            outcome.restored_work_item_ids.push(final_id);
        }

        Ok(outcome)
    }

    /// Renames an output file on disk (keeping it in the same directory and preserving its
    /// extension if omitted) and updates `output_history` + any path-based references while
    /// keeping all UUID anchors (`OutputRecord.id`, `WorkInput::OutputRef`) intact.
    /// Returns `(old_rel_path, new_rel_path)`.
    #[cfg(test)]
    pub fn rename_output_file(
        &mut self,
        project_root: &Path,
        old_rel_path: &str,
        requested_name: &str,
    ) -> Result<(String, String), String> {
        let trimmed = requested_name.trim();
        if trimmed.is_empty() {
            return Err("Output filename cannot be empty".to_owned());
        }
        if trimmed.contains('/')
            || trimmed.contains('\\')
            || trimmed.contains("..")
            || trimmed.contains('\0')
        {
            return Err("Output filename cannot contain path separators or '..'".to_owned());
        }

        let old_path = Path::new(old_rel_path);
        let old_ext = old_path.extension().and_then(|e| e.to_str()).unwrap_or("");
        let new_file_name = if !old_ext.is_empty() && Path::new(trimmed).extension().is_none() {
            format!("{trimmed}.{old_ext}")
        } else {
            trimmed.to_owned()
        };

        let parent = old_path
            .parent()
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or_default();
        let new_rel = if parent.is_empty() {
            new_file_name
        } else {
            format!("{parent}/{new_file_name}")
        };
        validate_relative_path("output_path", &new_rel).map_err(|e| e.to_string())?;

        if new_rel == old_rel_path {
            return Ok((old_rel_path.to_owned(), new_rel));
        }

        let old_abs = project_root.join(old_rel_path);
        let new_abs = project_root.join(&new_rel);
        if new_abs.exists()
            || self
                .output_history
                .iter()
                .any(|r| r.path.eq_ignore_ascii_case(&new_rel) && r.path != old_rel_path)
            || self.work_items.iter().any(|w| {
                w.output_path.eq_ignore_ascii_case(&new_rel) && w.output_path != old_rel_path
            })
        {
            return Err(format!(
                "An output named `{new_rel}` already exists. Please choose a unique name."
            ));
        }
        if old_abs.is_file() {
            fs::rename(&old_abs, &new_abs)
                .map_err(|e| format!("Failed renaming output file on disk: {e}"))?;
        }

        for rec in &mut self.output_history {
            if rec.path == old_rel_path {
                rec.path = new_rel.clone();
            }
        }
        for wi in &mut self.work_items {
            if wi.output_path == old_rel_path {
                wi.output_path = new_rel.clone();
            }
            for inp in wi.inputs.iter_mut().chain(wi.audio.inputs.iter_mut()) {
                if let WorkInput::AssetFile { path, .. } = inp
                    && path == old_rel_path
                {
                    *path = new_rel.clone();
                }
            }
        }

        Ok((old_rel_path.to_owned(), new_rel))
    }

    pub fn validate(&self) -> Result<(), ProjectError> {
        if self.name.trim().is_empty() {
            return Err(ProjectError::InvalidName);
        }
        validate_relative_path("output_dir", &self.output_dir)?;
        validate_relative_path("assets_dir", &self.assets_dir)?;
        validate_relative_path("prompts_dir", &self.prompts_dir)?;
        for img in &self.reference_images {
            validate_relative_path("reference_images", img)?;
        }
        for rec in &self.output_history {
            validate_relative_path("output_history.path", &rec.path)?;
            for blob in &rec.provenance_blobs {
                validate_relative_path(
                    "output_history.provenance_blobs.original_path",
                    &blob.original_path,
                )?;
                validate_relative_path(
                    "output_history.provenance_blobs.blob_path",
                    &blob.blob_path,
                )?;
            }
            validate_work_item_paths(&rec.work_item_snapshot)?;
            for snap in &rec.upstream_snapshots {
                validate_work_item_paths(snap)?;
            }
        }
        let mut seen_ids = HashSet::new();
        for item in &self.work_items {
            if item.id.trim().is_empty() {
                return Err(ProjectError::EmptyWorkItemId);
            }
            if !seen_ids.insert(item.id.as_str()) {
                return Err(ProjectError::DuplicateWorkItemId(item.id.clone()));
            }
            validate_work_item_paths(item)?;
        }
        for q in &self.queued_items {
            validate_work_item_paths(&q.item)?;
            for snap in &q.upstream_snapshots {
                validate_work_item_paths(snap)?;
            }
        }
        self.assets_tree.validate("assets_tree")?;
        self.outputs_tree.validate("outputs_tree")?;
        Ok(())
    }

    /// Scaffolds a new portable project at `root` (`project.json`, `assets/`, `prompts/`, `outputs/`).
    pub fn create(root: &Path, name: impl Into<String>) -> Result<ProjectHandle, ProjectError> {
        let project = Project::new(name);
        project.validate()?;
        fs::create_dir_all(root)?;
        fs::create_dir_all(root.join(&project.output_dir))?;
        fs::create_dir_all(root.join(&project.assets_dir))?;
        fs::create_dir_all(root.join(&project.prompts_dir))?;
        project.save(root)?;
        Ok(ProjectHandle {
            root: root.to_path_buf(),
            project,
        })
    }

    /// Loads a project from either a project directory containing `project.json`
    /// or a direct path to `project.json`.
    fn load_unlocked(path: &Path) -> Result<ProjectHandle, ProjectError> {
        let (root, manifest_path) = if path.is_dir() {
            (path.to_path_buf(), path.join(PROJECT_FILE))
        } else if path.file_name().and_then(|n| n.to_str()) == Some(PROJECT_FILE) {
            let root = path
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from("."));
            (root, path.to_path_buf())
        } else {
            return Err(ProjectError::MissingManifest(path.to_path_buf()));
        };

        let raw = match fs::read_to_string(&manifest_path) {
            Ok(s) => s,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                return Err(ProjectError::MissingManifest(manifest_path));
            }
            Err(e) => return Err(ProjectError::Io(e)),
        };

        let mut project: Project = serde_json::from_str(&raw)?;
        if project.schema_version == 0 {
            project.schema_version = PROJECT_SCHEMA_VERSION;
        }
        project.migrate_legacy_display_names();
        project.validate()?;
        Ok(ProjectHandle { root, project })
    }

    pub fn load(path: &Path) -> Result<ProjectHandle, ProjectError> {
        let _guard = PROJECT_DISK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        Self::load_unlocked(path)
    }

    fn save_unlocked(&self, root: &Path) -> Result<(), ProjectError> {
        fs::create_dir_all(root)?;
        let json = self.to_export_json()?;
        let manifest_path = root.join(PROJECT_FILE);
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_path = root.join(format!(".{PROJECT_FILE}.tmp.{}.{seq}", std::process::id()));
        fs::write(&tmp_path, json)?;
        if let Err(err) = fs::rename(&tmp_path, &manifest_path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(ProjectError::Io(err));
        }
        Ok(())
    }

    /// Validates and atomically writes `project.json` inside `root`.
    pub fn save(&self, root: &Path) -> Result<(), ProjectError> {
        let _guard = PROJECT_DISK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        self.save_unlocked(root)
    }

    /// Atomically loads `project.json` for a non-active background project, records a completed
    /// `OutputRecord` (with full provenance & display name), and writes the updated manifest back
    /// under `PROJECT_DISK_LOCK` so concurrent completions or project switches never race.
    pub fn record_background_output_on_disk(
        root: &Path,
        output_path: String,
        size_bytes: u64,
        produced_item: WorkItem,
        upstream_items: Vec<WorkItem>,
        provenance_blobs: Vec<ProvenanceBlob>,
        display_name_override: Option<String>,
    ) -> Result<OutputRecord, ProjectError> {
        let _guard = PROJECT_DISK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut handle = Self::load_unlocked(root)?;
        let rec = handle.project.record_output_with_display_name(
            output_path,
            size_bytes,
            produced_item,
            upstream_items,
            provenance_blobs,
            display_name_override,
        );
        handle.project.save_unlocked(root)?;
        Ok(rec)
    }

    /// Serializes a validated portable JSON manifest suitable for export.
    pub fn to_export_json(&self) -> Result<String, ProjectError> {
        self.validate()?;
        Ok(serde_json::to_string_pretty(self)?)
    }
}

/// Lists `(relative_path, size_bytes)` pairs inside a project subdirectory.
pub fn list_relative_files_with_sizes(project_root: &Path, sub_dir: &str) -> Vec<(String, u64)> {
    let base = project_root.join(sub_dir);
    let mut results = Vec::new();
    let mut stack = vec![base];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.is_file()
                && let Ok(rel) = path.strip_prefix(project_root)
            {
                let rel_str = rel.to_string_lossy().replace('\\', "/");
                let size = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                results.push((rel_str, size));
            }
        }
    }
    results.sort_by(|a, b| a.0.cmp(&b.0));
    results
}

/// Sums the disk size in bytes of all regular files recursively under `dir`.
pub fn directory_size_bytes(dir: &Path) -> u64 {
    let mut total = 0u64;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(entries) = fs::read_dir(cur) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.is_dir() {
                stack.push(path);
            } else if meta.is_file() {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}

/// Returns a non-colliding project-relative output path so generating a modified work item
/// never overwrites or deletes prior outputs.
/// - When `desired_rel` uses a UUID filename stem, allocates a fresh UUID filename instead of
///   mutating it into `<uuid>_r2.<ext>`.
/// - When `desired_rel` uses a custom non-UUID filename, appends `_r2`, `_r3`, …
pub fn allocate_retained_output_path(project_root: &Path, desired_rel: &str) -> String {
    let candidate = project_root.join(desired_rel);
    if !candidate.exists() {
        return desired_rel.to_owned();
    }
    let rel_path = Path::new(desired_rel);
    let parent = rel_path
        .parent()
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .unwrap_or_default();
    let stem = rel_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let ext = rel_path.extension().and_then(|e| e.to_str()).unwrap_or("");

    if is_uuid_v4_str(stem) {
        for _ in 0..10_000 {
            let next_uuid = new_uuid_v4();
            let name = if ext.is_empty() {
                next_uuid
            } else {
                format!("{next_uuid}.{ext}")
            };
            let next_rel = if parent.is_empty() {
                name
            } else {
                format!("{parent}/{name}")
            };
            if !project_root.join(&next_rel).exists() {
                return next_rel;
            }
        }
    }

    for rev in 2..100_000 {
        let name = if ext.is_empty() {
            format!("{stem}_r{rev}")
        } else {
            format!("{stem}_r{rev}.{ext}")
        };
        let next_rel = if parent.is_empty() {
            name
        } else {
            format!("{parent}/{name}")
        };
        if !project_root.join(&next_rel).exists() {
            return next_rel;
        }
    }
    desired_rel.to_owned()
}

/// Copies an external image/video file into `<project_root>/<assets_dir>/` so the project
/// remains portable and self-contained. If `src_path` is already inside `<project_root>/<assets_dir>/`,
/// reuses its relative path directly without duplicating it.
pub fn import_asset_file(
    project_root: &Path,
    assets_dir: &str,
    src_path: &Path,
) -> Result<String, io::Error> {
    let assets_root = project_root.join(assets_dir);
    fs::create_dir_all(&assets_root)?;

    if let (Ok(assets_canon), Ok(src_canon)) =
        (fs::canonicalize(&assets_root), fs::canonicalize(src_path))
        && src_canon.starts_with(&assets_canon)
        && let Ok(project_canon) = fs::canonicalize(project_root)
        && let Ok(rel) = src_canon.strip_prefix(&project_canon)
    {
        return Ok(rel.to_string_lossy().replace('\\', "/"));
    }

    let raw_name = src_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("reference.png");
    let stem = Path::new(raw_name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("reference");
    let ext: String = Path::new(raw_name)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| {
            e.chars()
                .filter(|c| c.is_ascii_alphanumeric())
                .map(|c| c.to_ascii_lowercase())
                .collect()
        })
        .unwrap_or_default();
    let clean_stem: String = stem
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let clean_stem = if clean_stem.is_empty() {
        "reference".to_owned()
    } else {
        clean_stem
    };

    let mut dest_name = if ext.is_empty() {
        clean_stem.clone()
    } else {
        format!("{clean_stem}.{ext}")
    };
    let mut dest_abs = assets_root.join(&dest_name);
    if dest_abs.exists() {
        for n in 2..100_000 {
            dest_name = if ext.is_empty() {
                format!("{clean_stem}_{n}")
            } else {
                format!("{clean_stem}_{n}.{ext}")
            };
            dest_abs = assets_root.join(&dest_name);
            if !dest_abs.exists() {
                break;
            }
        }
    }

    fs::copy(src_path, &dest_abs)?;
    let clean_assets = assets_dir.trim_end_matches('/');
    Ok(format!("{clean_assets}/{dest_name}"))
}

/// Removes all files and subdirectories inside `<project_root>/<output_dir>/` while keeping
/// the `output_dir` folder itself intact. Callers should run `prune_project_provenance_blobs`
/// afterwards so `.provenance/` blobs still needed by live or queued work items are preserved.
pub fn clear_outputs_on_disk(project_root: &Path, output_dir: &str) -> Result<usize, io::Error> {
    let base = project_root.join(output_dir);
    let mut removed = 0usize;
    if base.exists() {
        for entry in fs::read_dir(&base)? {
            let entry = entry?;
            let p = entry.path();
            if p.is_dir() {
                removed += count_files_recursive(&p);
                fs::remove_dir_all(&p)?;
            } else if p.is_file()
                || fs::symlink_metadata(&p).is_ok_and(|m| m.file_type().is_symlink())
            {
                fs::remove_file(&p)?;
                removed += 1;
            }
        }
    }
    Ok(removed)
}

/// Returns `true` when `rel_path` points to a content-addressed preserved file in `.provenance/`.
pub fn is_preserved_input_path(rel_path: &str) -> bool {
    rel_path.starts_with(".provenance/")
}

/// Extracts a human-readable filename for any work-item input path. For preserved blobs named
/// `.provenance/<hex16>__<filename>`, strips the content-hash prefix and returns `<filename>`.
pub fn display_name_for_input_path(rel_path: &str) -> &str {
    let fname = Path::new(rel_path)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(rel_path);
    if is_preserved_input_path(rel_path)
        && let Some((prefix, rest)) = fname.split_once("__")
        && prefix.len() >= 16
        && prefix.bytes().all(|b| b.is_ascii_hexdigit())
        && !rest.is_empty()
    {
        return rest;
    }
    fname
}

fn sanitize_preserved_filename(raw_name: &str) -> String {
    let path = Path::new(raw_name);
    let ext: String = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| {
            e.chars()
                .filter(|c| c.is_ascii_alphanumeric())
                .map(|c| c.to_ascii_lowercase())
                .take(12)
                .collect()
        })
        .unwrap_or_default();
    let stem_raw = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("reference");
    let mut stem: String = stem_raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect();
    while stem.contains("..") {
        stem = stem.replace("..", "_");
    }
    let stem = stem.trim_matches(|c| c == '.' || c == '_');
    let truncated: String = if stem.is_empty() {
        "reference".to_owned()
    } else {
        stem.chars().take(72).collect()
    };
    if ext.is_empty() {
        truncated
    } else {
        format!("{truncated}.{ext}")
    }
}

/// Snapshots a project-relative reference file into `<project_root>/.provenance/<sha256_16>__<name>`
/// so it stays immutably attached to a work item even if the original asset/output is deleted or
/// edited externally. Idempotent if `rel_path` is already inside `.provenance/`.
pub fn archive_work_item_input_to_provenance(
    project_root: &Path,
    rel_path: &str,
) -> io::Result<Option<String>> {
    if validate_relative_path("work_item_ref_source", rel_path).is_err() {
        return Ok(None);
    }
    let abs = project_root.join(rel_path);
    if !abs.is_file() {
        return Ok(None);
    }
    if is_preserved_input_path(rel_path) {
        return Ok(Some(rel_path.to_owned()));
    }
    let (hex, _) = crate::hf::auth::sha256_file_hex(&abs)?;
    let short_hex = &hex[..hex.len().min(16)];
    let safe_name = sanitize_preserved_filename(display_name_for_input_path(rel_path));
    let blob_rel = format!("{PROVENANCE_DIR}/{short_hex}__{safe_name}");
    let blob_abs = project_root.join(&blob_rel);
    let _guard = PROVENANCE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    PROVENANCE_EPOCH.fetch_add(1, Ordering::SeqCst);
    if !blob_abs.is_file() {
        let prov_dir = project_root.join(PROVENANCE_DIR);
        fs::create_dir_all(&prov_dir)?;
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_abs = prov_dir.join(format!(".tmp-{}-{seq}-{short_hex}", std::process::id()));
        if let Err(err) = fs::copy(&abs, &tmp_abs) {
            let _ = fs::remove_file(&tmp_abs);
            return Err(err);
        }
        if let Err(err) = fs::rename(&tmp_abs, &blob_abs) {
            let _ = fs::remove_file(&tmp_abs);
            if !blob_abs.is_file() {
                return Err(err);
            }
        }
    }
    Ok(Some(blob_rel))
}

/// Copies a single project-relative file into the content-addressed `<project_root>/.provenance/`
/// vault (keyed by SHA-256 + extension) if not already archived, returning its `ProvenanceBlob`.
pub fn archive_file_to_provenance(
    project_root: &Path,
    rel_path: &str,
    output_record_id: Option<String>,
) -> io::Result<Option<ProvenanceBlob>> {
    if validate_relative_path("provenance_source", rel_path).is_err() {
        return Ok(None);
    }
    let abs = project_root.join(rel_path);
    if !abs.is_file() {
        return Ok(None);
    }
    // If the input already resides in `.provenance/`, reuse it directly without duplicating bytes.
    if is_preserved_input_path(rel_path) {
        let size_bytes = fs::metadata(&abs)?.len();
        PROVENANCE_EPOCH.fetch_add(1, Ordering::SeqCst);
        return Ok(Some(ProvenanceBlob {
            original_path: rel_path.to_owned(),
            output_record_id,
            blob_path: rel_path.to_owned(),
            size_bytes,
        }));
    }
    let (hex, size_bytes) = crate::hf::auth::sha256_file_hex(&abs)?;
    let ext: String = Path::new(rel_path)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| {
            e.chars()
                .filter(|c| c.is_ascii_alphanumeric())
                .map(|c| c.to_ascii_lowercase())
                .collect()
        })
        .unwrap_or_default();
    let blob_rel = if ext.is_empty() {
        format!("{PROVENANCE_DIR}/{hex}")
    } else {
        format!("{PROVENANCE_DIR}/{hex}.{ext}")
    };
    let blob_abs = project_root.join(&blob_rel);
    let _guard = PROVENANCE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    PROVENANCE_EPOCH.fetch_add(1, Ordering::SeqCst);
    if !blob_abs.is_file() {
        let prov_dir = project_root.join(PROVENANCE_DIR);
        fs::create_dir_all(&prov_dir)?;
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_abs = prov_dir.join(format!(".tmp-{}-{seq}-{hex}", std::process::id()));
        if let Err(err) = fs::copy(&abs, &tmp_abs) {
            let _ = fs::remove_file(&tmp_abs);
            return Err(err);
        }
        if let Err(err) = fs::rename(&tmp_abs, &blob_abs) {
            let _ = fs::remove_file(&tmp_abs);
            if !blob_abs.is_file() {
                return Err(err);
            }
        }
    }
    Ok(Some(ProvenanceBlob {
        original_path: rel_path.to_owned(),
        output_record_id,
        blob_path: blob_rel,
        size_bytes,
    }))
}

/// Archives all unique `(rel_path, optional_output_record_id)` input files into `.provenance/`.
/// Safe to call on a background worker thread; unreadable or missing files are skipped gracefully.
pub fn archive_provenance_inputs(
    project_root: &Path,
    sources: &[(String, Option<String>)],
) -> Vec<ProvenanceBlob> {
    let mut seen: HashSet<(String, Option<String>)> = HashSet::new();
    let mut blobs = Vec::new();
    for (rel, rec_id) in sources {
        if rel.trim().is_empty() || !seen.insert((rel.clone(), rec_id.clone())) {
            continue;
        }
        if let Ok(Some(blob)) = archive_file_to_provenance(project_root, rel, rec_id.clone()) {
            blobs.push(blob);
        }
    }
    blobs
}

/// Deletes any files in `<project_root>/.provenance/` that are not in `live_blobs`,
/// removing `.provenance/` itself when empty. Serialized against concurrent archive writes and
/// skips in-progress `.tmp-*` files. When `expected_epoch` is `Some(e)` and the provenance epoch
/// has advanced since the GC pass was scheduled, aborts cleanly without deleting anything.
pub fn prune_provenance_blobs_except_with_epoch(
    project_root: &Path,
    live_blobs: &HashSet<String>,
    expected_epoch: Option<u64>,
) -> usize {
    let _guard = PROVENANCE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(expected) = expected_epoch
        && PROVENANCE_EPOCH.load(Ordering::SeqCst) != expected
    {
        return 0;
    }
    let prov_dir = project_root.join(PROVENANCE_DIR);
    if !prov_dir.is_dir() {
        return 0;
    }
    let mut removed = 0usize;
    let Ok(entries) = fs::read_dir(&prov_dir) else {
        return 0;
    };
    let mut remaining = 0usize;
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if fname.starts_with(".tmp-") {
            remaining += 1;
            continue;
        }
        let rel = format!("{PROVENANCE_DIR}/{fname}");
        if path.is_file() && !live_blobs.contains(&rel) {
            if fs::remove_file(&path).is_ok() {
                removed += 1;
            } else {
                remaining += 1;
            }
        } else {
            remaining += 1;
        }
    }
    if remaining == 0 {
        let _ = fs::remove_dir(&prov_dir);
    }
    removed
}

/// Deletes any files in `<project_root>/.provenance/` that are not in `live_blobs`,
/// removing `.provenance/` itself when empty.
#[cfg(test)]
pub fn prune_provenance_blobs_except(project_root: &Path, live_blobs: &HashSet<String>) -> usize {
    prune_provenance_blobs_except_with_epoch(project_root, live_blobs, None)
}

/// Collects every `.provenance/...` relative blob path referenced by a slice of `PlannedStep`s
/// (including `item` inputs/prompt_file, `resolved_inputs`, and `skip_unchanged_backup`).
pub fn collect_provenance_blobs_from_steps(steps: &[crate::queue::PlannedStep]) -> HashSet<String> {
    let mut live = HashSet::new();
    for step in steps {
        if let Some(pf) = &step.item.prompt_file
            && is_preserved_input_path(pf)
        {
            live.insert(pf.clone());
        }
        if let Some(backup) = &step.skip_unchanged_backup
            && is_preserved_input_path(backup)
        {
            live.insert(backup.clone());
        }
        for inp in step.item.inputs.iter().chain(step.item.audio.inputs.iter()) {
            if let WorkInput::AssetFile { path, .. } = inp
                && is_preserved_input_path(path)
            {
                live.insert(path.clone());
            }
        }
        for res in step
            .resolved_inputs
            .iter()
            .chain(step.audio_resolved_inputs.iter())
        {
            if is_preserved_input_path(&res.path) {
                live.insert(res.path.clone());
            }
        }
    }
    live
}

/// Snapshots any non-`.provenance/` static input files referenced by `steps` (direct assets,
/// `OutputRef` files, external prompt files, `skip_unchanged_output` backups, or already-existing
/// upstream outputs not being regenerated in this batch) into `.provenance/` so deleting work
/// items, assets, or outputs immediately after queuing can never race with bundling or execution.
pub fn freeze_step_static_inputs_to_provenance(
    project_root: &Path,
    steps: &mut [crate::queue::PlannedStep],
) {
    let regenerated_ids: HashSet<String> = steps
        .iter()
        .filter(|s| s.skip_unchanged_output.is_none())
        .map(|s| s.item.id.clone())
        .collect();

    let mut archived_cache: BTreeMap<String, String> = BTreeMap::new();
    let mut archive_cached = |rel: &str| -> Option<String> {
        if rel.trim().is_empty() || is_preserved_input_path(rel) {
            return None;
        }
        if let Some(cached) = archived_cache.get(rel) {
            return Some(cached.clone());
        }
        if let Ok(Some(blob)) = archive_work_item_input_to_provenance(project_root, rel) {
            archived_cache.insert(rel.to_owned(), blob.clone());
            Some(blob)
        } else {
            None
        }
    };

    for step in steps.iter_mut() {
        if let Some(pf) = step.item.prompt_file.clone()
            && let Some(blob) = archive_cached(&pf)
        {
            step.item.prompt_file = Some(blob);
        }
        if let Some(existing) = step.skip_unchanged_output.clone()
            && let Some(blob) = archive_cached(&existing)
        {
            step.skip_unchanged_backup = Some(blob);
        }
        for (inp, res) in step
            .item
            .inputs
            .iter_mut()
            .zip(step.resolved_inputs.iter_mut())
            .chain(
                step.item
                    .audio
                    .inputs
                    .iter_mut()
                    .zip(step.audio_resolved_inputs.iter_mut()),
            )
        {
            let is_regenerated_upstream = res
                .from_work_item
                .as_ref()
                .is_some_and(|up| regenerated_ids.contains(up));
            if is_regenerated_upstream {
                continue;
            }
            if let Some(blob) = archive_cached(&res.path) {
                res.path = blob.clone();
                if let WorkInput::AssetFile { path, .. } = inp {
                    *path = blob;
                }
            }
        }
    }
    // Always advance the epoch so any older background GC thread scheduled before this batch
    // aborts cleanly instead of pruning reused `.provenance/` inputs.
    bump_provenance_epoch();
}

/// Snapshots static input files (`AssetFile`, `OutputRef`, `prompt_file`) on queued items
/// (including their `upstream_snapshots`) into `.provenance/` so queued entries stay self-contained
/// even if the parent work item, asset, or output is deleted before **Run Queue** is clicked.
pub fn freeze_queued_items_static_inputs_to_provenance(
    project_root: &Path,
    output_history: &[OutputRecord],
    items: &mut [QueuedWorkItem],
) {
    let mut archived_cache: BTreeMap<String, String> = BTreeMap::new();
    let mut archive_cached = |rel: &str| -> Option<String> {
        if rel.trim().is_empty() || is_preserved_input_path(rel) {
            return None;
        }
        if let Some(cached) = archived_cache.get(rel) {
            return Some(cached.clone());
        }
        if let Ok(Some(blob)) = archive_work_item_input_to_provenance(project_root, rel) {
            archived_cache.insert(rel.to_owned(), blob.clone());
            Some(blob)
        } else {
            None
        }
    };

    let mut freeze_wi = |wi: &mut WorkItem| {
        if let Some(pf) = wi.prompt_file.clone()
            && let Some(blob) = archive_cached(&pf)
        {
            wi.prompt_file = Some(blob);
        }
        for inp in wi.inputs.iter_mut().chain(wi.audio.inputs.iter_mut()) {
            match inp {
                WorkInput::AssetFile { path, .. } => {
                    if let Some(blob) = archive_cached(path) {
                        *path = blob;
                    }
                }
                WorkInput::OutputRef { output_id, role } => {
                    if let Some(rec) = output_history.iter().find(|r| r.id == *output_id)
                        && let Some(blob) = archive_cached(&rec.path)
                    {
                        *inp = WorkInput::AssetFile {
                            path: blob,
                            role: *role,
                        };
                    }
                }
                WorkInput::WorkItemOutput { .. } => {}
            }
        }
    };

    for q in items.iter_mut() {
        freeze_wi(&mut q.item);
        for up in q.upstream_snapshots.iter_mut() {
            freeze_wi(up);
        }
    }
    bump_provenance_epoch();
}

/// Deletes any files in `<project_root>/.provenance/` no longer referenced by any `OutputRecord`,
/// live `WorkItem`, immutable `QueuedWorkItem`, active in-flight job (`extra_live`), or persisted
/// `.ligma-remote-job.json` pending remote job.
pub fn prune_project_provenance_blobs_with_extra(
    project_root: &Path,
    project: &Project,
    extra_live: &HashSet<String>,
    expected_epoch: Option<u64>,
) -> usize {
    let mut live = project.collect_live_provenance_blobs();
    live.extend(extra_live.iter().cloned());
    for pending in crate::network::load_pending_remote_jobs(project_root) {
        live.extend(collect_provenance_blobs_from_steps(&pending.steps));
    }
    prune_provenance_blobs_except_with_epoch(project_root, &live, expected_epoch)
}

/// Deletes any files in `<project_root>/.provenance/` that are no longer referenced by any
/// `OutputRecord` in `output_history`, removing `.provenance/` itself when empty.
#[cfg(test)]
pub fn prune_unreferenced_provenance_blobs(
    project_root: &Path,
    output_history: &[OutputRecord],
) -> usize {
    let live: HashSet<String> = output_history
        .iter()
        .flat_map(|r| r.provenance_blobs.iter().map(|b| b.blob_path.clone()))
        .collect();
    prune_provenance_blobs_except(project_root, &live)
}

fn recover_input_path_from_provenance(
    project_root: Option<&Path>,
    assets_dir: &str,
    blobs: &[ProvenanceBlob],
    original_path: &str,
    output_record_id: Option<&str>,
    place_in_assets: bool,
    outcome: &mut RestoreOutcome,
) -> String {
    let Some(root) = project_root else {
        return original_path.to_owned();
    };
    let matching_blob = output_record_id
        .and_then(|oid| {
            blobs
                .iter()
                .find(|b| b.output_record_id.as_deref() == Some(oid))
        })
        .or_else(|| blobs.iter().find(|b| b.original_path == original_path));

    let desired_rel = if place_in_assets {
        let fname = display_name_for_input_path(original_path);
        let clean = if fname.is_empty() {
            "restored_input"
        } else {
            fname
        };
        format!("{}/{clean}", assets_dir.trim_end_matches('/'))
    } else {
        original_path.to_owned()
    };

    let Some(blob) = matching_blob else {
        if !root.join(&desired_rel).is_file() && !root.join(original_path).is_file() {
            outcome.missing_files.push(original_path.to_owned());
        }
        return original_path.to_owned();
    };

    let blob_abs = root.join(&blob.blob_path);
    if !blob_abs.is_file() {
        if !root.join(&desired_rel).is_file() && !root.join(original_path).is_file() {
            outcome.missing_files.push(original_path.to_owned());
        }
        return original_path.to_owned();
    }

    let blob_hash = crate::hf::auth::sha256_file_hex(&blob_abs)
        .ok()
        .map(|(h, _)| h);

    let dest_abs = root.join(&desired_rel);
    if !dest_abs.exists() {
        if let Some(parent) = dest_abs.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if fs::copy(&blob_abs, &dest_abs).is_ok() {
            outcome.restored_files.push(desired_rel.clone());
            return desired_rel;
        }
        outcome.missing_files.push(original_path.to_owned());
        return desired_rel;
    }

    // Destination path already exists: reuse it when content matches, or allocate a
    // non-colliding `*_restored` sibling when the user replaced that filename with new content.
    if let Some(ref expected_hex) = blob_hash
        && crate::hf::auth::sha256_file_hex(&dest_abs)
            .ok()
            .is_some_and(|(h, _)| &h == expected_hex)
    {
        return desired_rel;
    }

    let rel_p = Path::new(&desired_rel);
    let parent = rel_p
        .parent()
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .unwrap_or_default();
    let stem = rel_p
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("restored");
    let ext = rel_p.extension().and_then(|e| e.to_str()).unwrap_or("");

    for n in 1..100_000 {
        let suffix = if n == 1 {
            "_restored".to_owned()
        } else {
            format!("_restored_{n}")
        };
        let fname = if ext.is_empty() {
            format!("{stem}{suffix}")
        } else {
            format!("{stem}{suffix}.{ext}")
        };
        let cand_rel = if parent.is_empty() {
            fname
        } else {
            format!("{parent}/{fname}")
        };
        let cand_abs = root.join(&cand_rel);
        if !cand_abs.exists() {
            if let Some(p) = cand_abs.parent() {
                let _ = fs::create_dir_all(p);
            }
            if fs::copy(&blob_abs, &cand_abs).is_ok() {
                outcome.restored_files.push(cand_rel.clone());
                return cand_rel;
            }
            break;
        }
        if let Some(ref expected_hex) = blob_hash
            && crate::hf::auth::sha256_file_hex(&cand_abs)
                .ok()
                .is_some_and(|(h, _)| &h == expected_hex)
        {
            return cand_rel;
        }
    }

    outcome.missing_files.push(original_path.to_owned());
    desired_rel
}

fn count_files_recursive(dir: &Path) -> usize {
    let mut count = 0usize;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(entries) = fs::read_dir(cur) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else {
                count += 1;
            }
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unique_temp_dir(label: &str) -> PathBuf {
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "ligma-project-test-{label}-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn create_scaffolds_layout_and_loads_by_dir_or_manifest() {
        let dir = unique_temp_dir("create");
        let root = dir.join("winter-poster");
        let handle = Project::create(&root, "Winter Poster").unwrap();

        assert!(root.join(PROJECT_FILE).is_file());
        assert!(root.join("assets").is_dir());
        assert!(root.join("prompts").is_dir());
        assert!(root.join("outputs").is_dir());
        assert_eq!(handle.project.name, "Winter Poster");

        let from_dir = Project::load(&root).unwrap();
        assert_eq!(from_dir, handle);

        let from_file = Project::load(&root.join(PROJECT_FILE)).unwrap();
        assert_eq!(from_file, handle);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_updates_manifest_with_work_items_and_system_config() {
        let dir = unique_temp_dir("save");
        let mut handle = Project::create(&dir, "Portrait Study").unwrap();
        handle.project.system.offload_mode = OffloadMode::GroupLeaf;
        handle.project.system.max_reference_dim = 1024;

        let mut headshot = WorkItem::new_image("headshot-1", "Headshot 1");
        headshot.inputs.push(WorkInput::AssetFile {
            path: "assets/ref1.png".to_owned(),
            role: InputRole::Reference,
        });
        let mut composite = WorkItem::new_image("composite-1", "Composite 1");
        composite.inputs.push(WorkInput::WorkItemOutput {
            work_item_id: "headshot-1".to_owned(),
            role: InputRole::Reference,
        });
        handle.project.work_items.push(headshot);
        handle.project.work_items.push(composite);

        handle.project.save(&handle.root).unwrap();
        let reloaded = Project::load(&handle.root).unwrap();
        assert_eq!(reloaded.project, handle.project);

        let exported = reloaded.project.to_export_json().unwrap();
        let parsed: Project = serde_json::from_str(&exported).unwrap();
        assert_eq!(parsed, handle.project);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn loads_legacy_v1_project_json_cleanly() {
        let dir = unique_temp_dir("legacy");
        let legacy =
            r#"{"schema_version":1,"name":"Legacy","output_dir":"outputs","assets_dir":"assets"}"#;
        fs::write(dir.join(PROJECT_FILE), legacy).unwrap();
        let loaded = Project::load(&dir).unwrap();
        assert_eq!(loaded.project.name, "Legacy");
        assert_eq!(loaded.project.prompts_dir, "prompts");
        assert_eq!(loaded.project.system, SystemConfig::default());
        assert!(loaded.project.work_items.is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn validation_rejects_empty_name_duplicate_ids_and_unsafe_paths() {
        let bad_name = Project::new("   ");
        assert!(matches!(
            bad_name.validate(),
            Err(ProjectError::InvalidName)
        ));

        for bad_path in [
            "",
            ".",
            "/etc/passwd",
            "../outside.png",
            "assets/../../secret.png",
            "C:\\Windows\\system32",
            "assets\\ref.png",
        ] {
            let mut p = Project::new("Valid");
            p.reference_images.push(bad_path.to_owned());
            assert!(
                matches!(p.validate(), Err(ProjectError::InvalidPath { .. })),
                "expected invalid path error for {bad_path:?}"
            );
        }

        let mut dup = Project::new("Dup");
        dup.work_items.push(WorkItem::new_image("wi-001", "A"));
        dup.work_items.push(WorkItem::new_image("wi-001", "B"));
        assert!(matches!(
            dup.validate(),
            Err(ProjectError::DuplicateWorkItemId(_))
        ));
    }

    #[test]
    fn save_does_not_overwrite_valid_manifest_on_validation_error() {
        let dir = unique_temp_dir("preserve");
        let mut handle = Project::create(&dir, "Safe").unwrap();
        handle.project.name = String::new();
        assert!(handle.project.save(&dir).is_err());

        let still_valid = Project::load(&dir).unwrap();
        assert_eq!(still_valid.project.name, "Safe");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn retained_output_versioning_asset_import_restore_and_clear_work() {
        let dir = unique_temp_dir("retain-restore");
        let mut handle = Project::create(&dir, "Retain Demo").unwrap();

        // Versioned output path preserves prior files.
        let p1 = allocate_retained_output_path(&dir, "outputs/shot.png");
        assert_eq!(p1, "outputs/shot.png");
        fs::write(dir.join(&p1), vec![1u8; 256]).unwrap();
        let p2 = allocate_retained_output_path(&dir, "outputs/shot.png");
        assert_eq!(p2, "outputs/shot_r2.png");
        fs::write(dir.join(&p2), vec![2u8; 512]).unwrap();

        // Import external asset copies into assets/ cleanly and deduplicates collisions.
        let ext_src = dir.join("external_ref.png");
        fs::write(&ext_src, vec![9u8; 128]).unwrap();
        let rel1 = import_asset_file(&dir, "assets", &ext_src).unwrap();
        assert_eq!(rel1, "assets/external_ref.png");
        assert!(dir.join(&rel1).is_file());
        // Importing the already-imported project asset reuses it without duplicating.
        let rel_same = import_asset_file(&dir, "assets", &dir.join(&rel1)).unwrap();
        assert_eq!(rel_same, "assets/external_ref.png");

        // Record output with an upstream dependency, then restore when original IDs still exist.
        let mut img = WorkItem::new_image("img-001", "Hero");
        img.prompt = "Original hero prompt".to_owned();
        let mut vid = WorkItem::new_video("vid-001", "Clip");
        vid.inputs.push(WorkInput::WorkItemOutput {
            work_item_id: "img-001".to_owned(),
            role: InputRole::FirstFrame,
        });
        handle.project.work_items = vec![img.clone(), vid.clone()];
        let rec = handle.project.record_output(
            "outputs/vid-001.mp4".to_owned(),
            1024,
            vid.clone(),
            vec![img.clone()],
        );

        // Mutate original work item, then restore from OutputRecord -> gets fresh IDs & remapped chain.
        handle.project.work_items[0].prompt = "Modified prompt".to_owned();
        let restored = handle
            .project
            .restore_from_output_record(&rec.id, Some(&dir))
            .unwrap();
        assert_eq!(restored.restored_work_item_ids.len(), 2);
        let restored_img = handle
            .project
            .work_items
            .iter()
            .find(|w| w.id == restored.restored_work_item_ids[0])
            .unwrap();
        let restored_vid = handle
            .project
            .work_items
            .iter()
            .find(|w| w.id == restored.restored_work_item_ids[1])
            .unwrap();
        assert_eq!(restored_img.prompt, "Original hero prompt");
        assert_eq!(
            restored_vid.inputs[0],
            WorkInput::WorkItemOutput {
                work_item_id: restored_img.id.clone(),
                role: InputRole::FirstFrame,
            }
        );

        // Clearing outputs removes files inside outputs/ while keeping assets/ untouched.
        let deleted = clear_outputs_on_disk(&dir, "outputs").unwrap();
        assert_eq!(deleted, 2);
        assert!(dir.join("outputs").is_dir());
        assert!(dir.join("assets/external_ref.png").is_file());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn unique_naming_conflicts_dependents_and_single_restore_work() {
        let dir = unique_temp_dir("unique-naming-restore");
        let mut handle = Project::create(&dir, "Naming Demo").unwrap();

        // Simulate a stale output file on disk even when work_items is empty.
        // Consistent UUID output paths never collide with stale slugged outputs (#13).
        fs::write(dir.join("outputs/image-1.png"), b"old-png").unwrap();
        let (name, path) =
            handle
                .project
                .next_unique_work_item_name_and_path(Some(&dir), "Image", "png");
        assert_eq!(name, "Image 1");
        assert!(path.starts_with("outputs/"));
        assert!(path.ends_with(".png"));
        assert_ne!(path, "outputs/image-1.png");
        assert_eq!(path.len(), "outputs/".len() + 36 + ".png".len());

        // Build a 3-item chain: img -> vid -> cat.
        let mut img = WorkItem::new_image("img-1", "Hero");
        img.output_path = "outputs/hero.png".to_owned();
        let mut vid = WorkItem::new_video("vid-1", "Motion");
        vid.inputs.push(WorkInput::WorkItemOutput {
            work_item_id: "img-1".to_owned(),
            role: InputRole::FirstFrame,
        });
        vid.output_path = "outputs/motion.mp4".to_owned();
        let mut cat = WorkItem::new_concat("cat-1", "Final");
        cat.inputs.push(WorkInput::WorkItemOutput {
            work_item_id: "vid-1".to_owned(),
            role: InputRole::VideoClip,
        });
        cat.output_path = "outputs/final.mp4".to_owned();
        handle.project.work_items = vec![img.clone(), vid.clone(), cat.clone()];

        // Name conflict detection.
        assert!(
            handle
                .project
                .check_work_item_name_conflict("vid-1", "hero")
                .is_some()
        );
        assert!(
            handle
                .project
                .check_work_item_name_conflict("vid-1", "Motion")
                .is_none()
        );

        // Transitive dependent detection.
        assert_eq!(
            handle.project.dependent_work_items("img-1"),
            vec!["vid-1".to_owned(), "cat-1".to_owned()]
        );
        assert_eq!(
            handle.project.dependent_work_items("vid-1"),
            vec!["cat-1".to_owned()]
        );
        assert!(handle.project.dependent_work_items("cat-1").is_empty());

        // Record outputs and test single-item restore (resolves upstream to OutputRef).
        fs::write(dir.join("outputs/hero.png"), b"hero-bytes").unwrap();
        let img_rec = handle.project.record_output(
            "outputs/hero.png".to_owned(),
            100,
            img.clone(),
            Vec::new(),
        );
        let vid_rec = handle.project.record_output(
            "outputs/motion.mp4".to_owned(),
            200,
            vid.clone(),
            vec![img.clone()],
        );
        handle.project.work_items.clear();

        let outcome = handle
            .project
            .restore_single_work_item_from_record(&vid_rec.id, Some(&dir))
            .unwrap();
        assert_eq!(handle.project.work_items.len(), 1);
        let restored = &handle.project.work_items[0];
        assert_eq!(restored.id, outcome.restored_work_item_ids[0]);
        assert_eq!(
            restored.inputs,
            vec![WorkInput::OutputRef {
                output_id: img_rec.id,
                role: InputRole::FirstFrame,
            }]
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn provenance_vault_restores_deleted_assets_replaced_assets_deleted_upstream_outputs_and_prunes()
     {
        let dir = unique_temp_dir("provenance-vault");
        let mut handle = Project::create(&dir, "Provenance Demo").unwrap();

        fs::write(dir.join("assets/portrait.png"), b"ORIGINAL-PORTRAIT").unwrap();
        fs::write(dir.join("prompts/scene.txt"), b"original prompt file").unwrap();
        fs::write(dir.join("outputs/hero.png"), b"HERO-IMAGE-BYTES").unwrap();
        fs::write(dir.join("outputs/clip.mp4"), b"CLIP-VIDEO-BYTES").unwrap();

        let mut img = WorkItem::new_image("img-1", "Portrait Base");
        img.output_path = "outputs/hero.png".to_owned();
        img.prompt_file = Some("prompts/scene.txt".to_owned());
        img.inputs.push(WorkInput::AssetFile {
            path: "assets/portrait.png".to_owned(),
            role: InputRole::Reference,
        });

        let mut vid = WorkItem::new_video("vid-1", "Portrait Motion");
        vid.output_path = "outputs/clip.mp4".to_owned();
        vid.inputs.push(WorkInput::WorkItemOutput {
            work_item_id: "img-1".to_owned(),
            role: InputRole::FirstFrame,
        });

        let img_blobs = archive_provenance_inputs(
            &dir,
            &[
                ("assets/portrait.png".to_owned(), None),
                ("prompts/scene.txt".to_owned(), None),
            ],
        );
        let vid_blobs = archive_provenance_inputs(
            &dir,
            &[
                ("outputs/hero.png".to_owned(), None),
                ("assets/portrait.png".to_owned(), None),
                ("prompts/scene.txt".to_owned(), None),
            ],
        );
        assert_eq!(img_blobs.len(), 2);
        assert_eq!(vid_blobs.len(), 3);
        // Content-addressed deduplication: identical portrait bytes share the exact same blob path.
        assert_eq!(img_blobs[0].blob_path, vid_blobs[1].blob_path);

        let img_rec = handle.project.record_output_with_provenance(
            "outputs/hero.png".to_owned(),
            16,
            img.clone(),
            Vec::new(),
            img_blobs,
        );
        let vid_rec = handle.project.record_output_with_provenance(
            "outputs/clip.mp4".to_owned(),
            16,
            vid.clone(),
            vec![img.clone()],
            vid_blobs,
        );
        handle
            .project
            .validate()
            .expect("provenance blobs must pass validation");

        // User deletes all work items, deletes the reference asset, deletes the prompt file,
        // and deletes the upstream output + OutputRecord.
        handle.project.work_items.clear();
        fs::remove_file(dir.join("assets/portrait.png")).unwrap();
        fs::remove_file(dir.join("prompts/scene.txt")).unwrap();
        fs::remove_file(dir.join("outputs/hero.png")).unwrap();
        handle.project.output_history.retain(|r| r.id != img_rec.id);

        // 1. Single-item restore of vid_rec recovers deleted upstream output into assets/.
        let single = handle
            .project
            .restore_single_work_item_from_record(&vid_rec.id, Some(&dir))
            .unwrap();
        assert_eq!(single.restored_work_item_ids.len(), 1);
        assert!(single.missing_files.is_empty());
        assert_eq!(single.restored_files, vec!["assets/hero.png".to_owned()]);
        assert_eq!(
            fs::read(dir.join("assets/hero.png")).unwrap(),
            b"HERO-IMAGE-BYTES"
        );
        assert_eq!(
            handle.project.work_items[0].inputs,
            vec![WorkInput::AssetFile {
                path: "assets/hero.png".to_owned(),
                role: InputRole::FirstFrame,
            }]
        );

        // 2. Full-chain restore of vid_rec recovers deleted portrait asset and prompt file.
        let chain = handle
            .project
            .restore_from_output_record(&vid_rec.id, Some(&dir))
            .unwrap();
        assert_eq!(chain.restored_work_item_ids.len(), 2);
        assert!(chain.missing_files.is_empty());
        assert_eq!(
            fs::read(dir.join("assets/portrait.png")).unwrap(),
            b"ORIGINAL-PORTRAIT"
        );
        assert_eq!(
            fs::read(dir.join("prompts/scene.txt")).unwrap(),
            b"original prompt file"
        );

        // 3. Restoring again when identical files already exist reuses them without duplicating.
        let chain_again = handle
            .project
            .restore_from_output_record(&vid_rec.id, Some(&dir))
            .unwrap();
        assert!(chain_again.restored_files.is_empty());

        // 4. If the user replaces assets/portrait.png with different bytes, restore preserves the
        // newer file and recovers the original bytes under a non-colliding `*_restored` filename.
        fs::write(dir.join("assets/portrait.png"), b"DIFFERENT-NEW-PORTRAIT").unwrap();
        let chain_conflict = handle
            .project
            .restore_from_output_record(&vid_rec.id, Some(&dir))
            .unwrap();
        assert_eq!(
            fs::read(dir.join("assets/portrait.png")).unwrap(),
            b"DIFFERENT-NEW-PORTRAIT"
        );
        assert_eq!(
            fs::read(dir.join("assets/portrait_restored.png")).unwrap(),
            b"ORIGINAL-PORTRAIT"
        );
        let restored_img = handle
            .project
            .work_items
            .iter()
            .find(|w| w.id == chain_conflict.restored_work_item_ids[0])
            .unwrap();
        assert_eq!(
            restored_img.inputs,
            vec![WorkInput::AssetFile {
                path: "assets/portrait_restored.png".to_owned(),
                role: InputRole::Reference,
            }]
        );

        // 5. Deleting the final OutputRecord and pruning reclaims all .provenance/ blobs.
        handle.project.output_history.clear();
        let pruned = prune_unreferenced_provenance_blobs(&dir, &handle.project.output_history);
        assert_eq!(pruned, 3);
        assert!(!dir.join(PROVENANCE_DIR).exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn composite_prompt_prepends_reference_descriptions_and_clears_expanded() {
        let mut wi = WorkItem::new_image("wi-ref", "Dog Shot");
        wi.prompt = "The dog sits beside the cozy fireplace.".to_owned();
        wi.expanded_prompt = Some("Old expanded".to_owned());
        wi.expanded_negative_prompt = Some("Old neg".to_owned());
        wi.inputs.push(WorkInput::AssetFile {
            path: "assets/dog.png".to_owned(),
            role: InputRole::Reference,
        });
        wi.inputs.push(WorkInput::AssetFile {
            path: "assets/room.png".to_owned(),
            role: InputRole::Reference,
        });
        wi.set_input_description(
            0,
            "Reference 1: golden retriever wearing a red scarf".to_owned(),
        );
        wi.set_input_description(1, "Reference 2: stone cabin living room".to_owned());

        assert_eq!(wi.expanded_prompt, None);
        assert_eq!(wi.expanded_negative_prompt, None);
        assert_eq!(
            wi.composite_prompt(),
            "Reference 1: golden retriever wearing a red scarf\n\nReference 2: stone cabin living room\n\nThe dog sits beside the cozy fireplace."
        );

        wi.remove_input(0);
        assert_eq!(wi.inputs.len(), 1);
        assert_eq!(
            wi.composite_prompt(),
            "Reference 2: stone cabin living room\n\nThe dog sits beside the cozy fireplace."
        );
    }

    #[test]
    fn infer_for_model_routes_all_supported_families_cleanly() {
        let image_cases = [
            (
                "black-forest-labs/FLUX.2-klein-9b-kv",
                ModelAdapter::Flux2KleinKv,
            ),
            (
                "black-forest-labs/FLUX.2-klein-4B",
                ModelAdapter::Flux2KleinKv,
            ),
            ("black-forest-labs/FLUX.2-dev", ModelAdapter::Flux2Dev),
            ("diffusers/FLUX.2-dev-bnb-4bit", ModelAdapter::Flux2Dev),
            ("black-forest-labs/FLUX.1-dev", ModelAdapter::Flux1),
            ("black-forest-labs/FLUX.1-schnell", ModelAdapter::Flux1),
            ("black-forest-labs/FLUX.1-Kontext-dev", ModelAdapter::Flux1),
            ("ideogram-ai/Ideogram-4.6-dev", ModelAdapter::Ideogram46),
            ("Qwen/Qwen-Image-Edit-2511", ModelAdapter::QwenImageEdit),
            (
                "unsloth/Qwen-Image-Edit-2511-GGUF",
                ModelAdapter::QwenImageEdit,
            ),
            ("Qwen/Qwen-Image-2.1", ModelAdapter::QwenImage),
            ("Qwen/Qwen-Image-2512", ModelAdapter::QwenImage),
            ("Tongyi-MAI/Z-Image-Turbo", ModelAdapter::ZImage),
            ("Tongyi-MAI/Z-Image", ModelAdapter::ZImage),
            (
                "stabilityai/stable-diffusion-xl-base-1.0",
                ModelAdapter::Sdxl,
            ),
            ("SG161222/RealVisXL_V5.0", ModelAdapter::Sdxl),
            ("stabilityai/stable-diffusion-3.5-large", ModelAdapter::Sd35),
            (
                "stabilityai/stable-diffusion-3.5-medium",
                ModelAdapter::Sd35,
            ),
            (
                "stable-diffusion-v1-5/stable-diffusion-v1-5",
                ModelAdapter::Sd15,
            ),
            ("HiDream-ai/HiDream-I1-Full", ModelAdapter::HiDreamI1),
            ("mock/test", ModelAdapter::Mock),
        ];
        for (repo, expected) in image_cases {
            assert_eq!(
                ModelAdapter::infer_for_model(WorkItemKind::ImageGenerate, repo),
                expected,
                "image routing mismatch for {repo}"
            );
        }

        let video_cases = [
            ("Wan-AI/Wan2.2-TI2V-5B-Diffusers", ModelAdapter::Wan22),
            ("MiniMaxAI/MiniMax-H3", ModelAdapter::MiniMaxH3),
            ("Lightricks/LTX-2.5-Diffusers", ModelAdapter::LtxVideo),
            ("diffusers/LTX-2.3-Diffusers", ModelAdapter::LtxVideo),
            ("Lightricks/LTX-Video", ModelAdapter::LtxVideo),
            (
                "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v",
                ModelAdapter::HunyuanVideo,
            ),
            ("tencent/HunyuanVideo", ModelAdapter::HunyuanVideo),
            ("zai-org/CogVideoX-5b", ModelAdapter::CogVideoX),
            ("zai-org/CogVideoX1.5-5B-I2V", ModelAdapter::CogVideoX),
            ("mock/video", ModelAdapter::Mock),
        ];
        for (repo, expected) in video_cases {
            assert_eq!(
                ModelAdapter::infer_for_model(WorkItemKind::VideoGenerate, repo),
                expected,
                "video routing mismatch for {repo}"
            );
        }

        // Multi-function models route cleanly in audio mode too.
        assert_eq!(
            ModelAdapter::infer_for_audio_model("MiniMaxAI/MiniMax-H3"),
            ModelAdapter::MiniMaxH3
        );
        assert_eq!(
            ModelAdapter::infer_for_audio_model("Lightricks/LTX-2.5-Diffusers"),
            ModelAdapter::LtxVideo
        );
        assert_eq!(
            ModelAdapter::MiniMaxH3.supported_categories("MiniMaxAI/MiniMax-H3"),
            vec![
                crate::hf::cache::ModelCategory::VideoGeneration,
                crate::hf::cache::ModelCategory::AudioGeneration,
            ]
        );

        // Every single ModelAdapter variant MUST serialize to its exact Python worker `id()`.
        let all_adapters = [
            ModelAdapter::Flux2KleinKv,
            ModelAdapter::Flux2Dev,
            ModelAdapter::Flux1,
            ModelAdapter::Ideogram46,
            ModelAdapter::QwenImageEdit,
            ModelAdapter::QwenImage,
            ModelAdapter::ZImage,
            ModelAdapter::Sdxl,
            ModelAdapter::Sd35,
            ModelAdapter::Sd15,
            ModelAdapter::HiDreamI1,
            ModelAdapter::Wan22,
            ModelAdapter::MiniMaxH3,
            ModelAdapter::LtxVideo,
            ModelAdapter::HunyuanVideo,
            ModelAdapter::CogVideoX,
            ModelAdapter::StableAudio,
            ModelAdapter::AudioLdm2,
            ModelAdapter::MusicGen,
            ModelAdapter::MmAudio,
            ModelAdapter::HunyuanFoley,
            ModelAdapter::TangoFlux,
            ModelAdapter::Bark,
            ModelAdapter::VideoConcat,
            ModelAdapter::Mock,
        ];
        for adapter in all_adapters {
            let serialized = serde_json::to_string(&adapter).unwrap();
            assert_eq!(
                serialized,
                format!("\"{}\"", adapter.id()),
                "serde wire ID mismatch for {adapter:?}"
            );
            let roundtrip: ModelAdapter = serde_json::from_str(&serialized).unwrap();
            assert_eq!(roundtrip, adapter);
        }
        // Legacy camel-split aliases remain deserializable for existing saved projects.
        for (legacy, expected) in [
            ("\"mm_audio\"", ModelAdapter::MmAudio),
            ("\"audio_ldm2\"", ModelAdapter::AudioLdm2),
            ("\"music_gen\"", ModelAdapter::MusicGen),
            ("\"tango_flux\"", ModelAdapter::TangoFlux),
            ("\"cog_video_x\"", ModelAdapter::CogVideoX),
            ("\"hi_dream_i1\"", ModelAdapter::HiDreamI1),
            ("\"mini_max_h3\"", ModelAdapter::MiniMaxH3),
        ] {
            let parsed: ModelAdapter = serde_json::from_str(legacy).unwrap();
            assert_eq!(parsed, expected);
        }
    }

    #[test]
    fn variation_output_path_appends_seed_only_for_non_uuid_names() {
        assert!(is_uuid_v4_str("550e8400-e29b-41d4-a716-446655440000"));
        assert!(!is_uuid_v4_str("orange-cat"));
        assert!(!is_uuid_v4_str("550e8400-e29b-41d4-a716-44665544000"));

        assert_eq!(
            variation_output_path("outputs/hero.png", 847291),
            "outputs/hero-847291.png"
        );
        assert_eq!(
            variation_output_path("outputs/shots/cat_shot.mp4", 99),
            "outputs/shots/cat_shot-99.mp4"
        );

        let uuid_base = "outputs/550e8400-e29b-41d4-a716-446655440000.png";
        let uuid_var = variation_output_path(uuid_base, 847291);
        assert_ne!(uuid_var, uuid_base);
        assert!(uuid_var.starts_with("outputs/"));
        assert!(uuid_var.ends_with(".png"));
        let stem = Path::new(&uuid_var).file_stem().unwrap().to_str().unwrap();
        assert!(
            is_uuid_v4_str(stem),
            "UUID base output should produce a fresh UUID stem without appending seed, got {uuid_var}"
        );
    }

    #[test]
    fn queued_work_items_are_immutable_and_support_multiple_snapshots() {
        let mut proj = Project::new("Queue Immutability");
        let mut img = WorkItem::new_image("img-1", "Hero Portrait");
        img.prompt = "red coat in snow".to_owned();
        img.tuning.seed = 101;
        proj.work_items.push(img);

        let q1 = proj.enqueue_work_item("img-1").unwrap();

        // Edit the live work item and queue a second distinct snapshot.
        proj.work_items[0].prompt = "blue jacket on beach".to_owned();
        proj.work_items[0].tuning.seed = 202;
        let q2 = proj.enqueue_work_item("img-1").unwrap();

        // Further edit and then delete the live work item.
        proj.work_items[0].prompt = "deleted prompt".to_owned();
        proj.work_items.clear();

        assert_eq!(proj.queued_items.len(), 2);
        assert_ne!(q1.id, q2.id);
        assert_eq!(proj.queued_items[0].item.prompt, "red coat in snow");
        assert_eq!(proj.queued_items[0].item.tuning.seed, 101);
        assert_eq!(proj.queued_items[1].item.prompt, "blue jacket on beach");
        assert_eq!(proj.queued_items[1].item.tuning.seed, 202);
        assert_eq!(proj.queued_count_for_work_item("img-1"), 2);

        // Removing the first queued entry leaves only the second intact.
        let removed = proj.remove_queued_item(&q1.id).unwrap();
        assert_eq!(removed.id, q1.id);
        assert_eq!(proj.queued_items.len(), 1);
        assert_eq!(proj.queued_items[0].id, q2.id);
    }

    #[test]
    fn legacy_project_json_with_work_item_queued_flag_loads_cleanly() {
        let legacy = r#"{
            "schema_version": 5,
            "name": "Legacy Queue",
            "work_items": [{
                "id": "img-1",
                "name": "Shot 1",
                "queued": true
            }]
        }"#;
        let proj: Project = serde_json::from_str(legacy).unwrap();
        assert_eq!(proj.work_items.len(), 1);
        assert!(proj.queued_items.is_empty());
    }

    #[test]
    fn naming_normalization_prevents_stacked_suffixes_and_uses_consistent_uuid_paths() {
        assert_eq!(strip_auto_name_suffixes("Hero"), "Hero");
        assert_eq!(strip_auto_name_suffixes("Hero (copy)"), "Hero");
        assert_eq!(strip_auto_name_suffixes("Hero (copy 2)"), "Hero");
        assert_eq!(strip_auto_name_suffixes("Hero (restored)"), "Hero");
        assert_eq!(strip_auto_name_suffixes("Hero (restored 3)"), "Hero");
        assert_eq!(strip_auto_name_suffixes("Hero (seed 1234)"), "Hero");
        assert_eq!(
            strip_auto_name_suffixes("Hero (seed 1234) (seed 5678) (copy)"),
            "Hero"
        );
        assert_eq!(strip_auto_name_suffixes("Hero · seed 99123"), "Hero");

        assert_eq!(
            sanitize_export_filename(
                "Sunset Cat (Final)",
                "outputs/550e8400-e29b-41d4-a716-446655440000.png"
            ),
            "Sunset Cat (Final).png"
        );
        assert_eq!(
            sanitize_export_filename("already.png", "outputs/abc.png"),
            "already.png"
        );
        assert_eq!(
            sanitize_export_filename("bad/name:here*", "outputs/abc.mp4"),
            "bad-name-here.mp4"
        );

        let mut proj = Project::new("Naming Consistency");
        proj.work_items.push(WorkItem::new_image("w1", "Hero"));
        assert_eq!(proj.next_unique_copy_name("Hero"), "Hero (copy)");
        proj.work_items
            .push(WorkItem::new_image("w2", "hero (copy)"));
        // Case-insensitive & strips `(copy)` before incrementing -> `Hero (copy 2)`, NOT `Hero (copy) (copy)`.
        assert_eq!(proj.next_unique_copy_name("Hero (copy)"), "Hero (copy 2)");
        assert_eq!(
            proj.next_unique_copy_name("Hero (seed 42)"),
            "Hero (copy 2)"
        );

        assert_eq!(proj.next_unique_restore_name("Hero"), "Hero (restored)");
        proj.work_items
            .push(WorkItem::new_image("w3", "Hero (restored)"));
        // Restoring again -> `Hero (restored 2)`, NOT `Hero (restored) 1`.
        assert_eq!(
            proj.next_unique_restore_name("Hero (seed 99)"),
            "Hero (restored 2)"
        );
        assert_eq!(proj.next_unique_restore_name("Unused"), "Unused");

        // UUID retained allocation produces a fresh UUID instead of `<uuid>_r2.png`.
        let dir = unique_temp_dir("retained-uuid");
        let uuid_path = "outputs/550e8400-e29b-41d4-a716-446655440000.png";
        fs::create_dir_all(dir.join("outputs")).unwrap();
        fs::write(dir.join(uuid_path), b"OLD").unwrap();
        let next = allocate_retained_output_path(&dir, uuid_path);
        assert_ne!(next, uuid_path);
        assert!(!next.contains("_r2"));
        let stem = Path::new(&next).file_stem().unwrap().to_str().unwrap();
        assert!(is_uuid_v4_str(stem));

        // Legacy v5 OutputRecord migration populates clean `display_name`.
        let mut legacy = Project::new("Legacy Display");
        legacy.output_history.push(OutputRecord {
            id: "rec-custom".to_owned(),
            work_item_id: "w1".to_owned(),
            work_item_name: "Hero (seed 42)".to_owned(),
            display_name: String::new(),
            path: "outputs/golden_sunset.png".to_owned(),
            ..OutputRecord::default()
        });
        legacy.output_history.push(OutputRecord {
            id: "rec-uuid".to_owned(),
            work_item_id: "w1".to_owned(),
            work_item_name: "Hero".to_owned(),
            display_name: String::new(),
            path: uuid_path.to_owned(),
            ..OutputRecord::default()
        });
        legacy.migrate_legacy_display_names();
        assert_eq!(legacy.output_history[0].display_name, "golden_sunset");
        assert_eq!(legacy.output_history[1].display_name, "Hero");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn section_tree_recursive_folders_reordering_cycle_guard_and_bundle_roundtrip() {
        let mut tree = SectionTree::default();
        let f_root = tree.create_folder(None, "Characters");
        let f_dup = tree.create_folder(None, "Characters");
        assert_eq!(tree.folder(&f_root).unwrap().name, "Characters");
        assert_eq!(tree.folder(&f_dup).unwrap().name, "Characters 2");

        // Nested recursive subfolder
        let f_sub = tree.create_folder(Some(&f_root), "Hero");
        assert_eq!(
            tree.parent_of_entry(&OrganizedEntry::Folder { id: f_sub.clone() }),
            Some(f_root.clone())
        );

        // Cycle prevention: cannot move a folder into itself or its own child!
        assert!(
            tree.move_entry(
                OrganizedEntry::Folder { id: f_root.clone() },
                Some(&f_sub),
                None,
            )
            .is_err()
        );
        assert!(
            tree.move_entry(
                OrganizedEntry::Folder { id: f_root.clone() },
                Some(&f_root),
                None,
            )
            .is_err()
        );

        // Place items and reorder them
        tree.insert_item_in_folder("a".to_owned(), Some(&f_sub), false);
        tree.insert_item_in_folder("b".to_owned(), Some(&f_sub), false);
        tree.insert_item_in_folder("c".to_owned(), Some(&f_sub), false);
        assert!(tree.reorder_sibling(
            &OrganizedEntry::Item {
                key: "c".to_owned()
            },
            -1
        ));
        assert_eq!(
            tree.children.get(&f_sub).unwrap(),
            &vec![
                OrganizedEntry::Item {
                    key: "a".to_owned()
                },
                OrganizedEntry::Item {
                    key: "c".to_owned()
                },
                OrganizedEntry::Item {
                    key: "b".to_owned()
                },
            ]
        );

        // Move relative (before/after)
        tree.move_entry_relative(
            OrganizedEntry::Item {
                key: "b".to_owned(),
            },
            &OrganizedEntry::Item {
                key: "a".to_owned(),
            },
            false,
        )
        .unwrap();
        assert_eq!(
            tree.children.get(&f_sub).unwrap()[0],
            OrganizedEntry::Item {
                key: "b".to_owned()
            }
        );

        // Delete folder keeping contents lifts children into parent folder
        assert!(tree.delete_folder_keep_contents(&f_sub));
        assert!(tree.folder(&f_sub).is_none());
        assert_eq!(tree.collect_descendant_items(&f_root), vec!["b", "a", "c"]);

        // Bundle round-trip preserves empty folders, nested folders, and display names!
        let src = unique_temp_dir("folders-bundle-src");
        let dst = unique_temp_dir("folders-bundle-dst");
        let mut handle = Project::create(&src.join("proj"), "Folder Bundle").unwrap();
        fs::write(handle.root.join("assets/ref.png"), b"PNG").unwrap();
        let af = handle.project.assets_tree.create_folder(None, "Refs");
        let af_empty = handle
            .project
            .assets_tree
            .create_folder(Some(&af), "Empty Sub");
        handle.project.assets_tree.insert_item_in_folder(
            "assets/ref.png".to_owned(),
            Some(&af),
            false,
        );
        handle
            .project
            .rename_asset_display_name("assets/ref.png", "Hero Reference")
            .unwrap();
        handle.project.save(&handle.root).unwrap();

        let bundle_file = src.join("folders.ligma-bundle");
        crate::bundle::pack_project_bundle(&handle.root, &handle.project, &bundle_file, true)
            .unwrap();
        let imported =
            crate::bundle::unpack_project_bundle(&bundle_file, &dst.join("imported")).unwrap();
        assert_eq!(imported.project.assets_tree.folders.len(), 2);
        assert!(imported.project.assets_tree.folder(&af_empty).is_some());
        assert_eq!(
            imported.project.asset_display_name("assets/ref.png"),
            "Hero Reference"
        );

        let _ = fs::remove_dir_all(&src);
        let _ = fs::remove_dir_all(&dst);
    }

    #[test]
    fn duplicate_variation_seeds_on_static_output_path_do_not_loop() {
        let mut p = Project::new("Dup Seeds");
        let mut wi = WorkItem::new_image("wi-1", "Hero");
        wi.output_path = "outputs/hero.png".to_owned();
        p.work_items.push(wi);

        let added = p
            .enqueue_variations_with_active("wi-1", &[42, 42, 42], None, &BTreeMap::new())
            .expect("enqueue variations");
        assert_eq!(added.len(), 3);
        let paths: HashSet<String> = added.iter().map(|q| q.item.output_path.clone()).collect();
        assert_eq!(paths.len(), 3);
    }

    #[test]
    fn section_tree_rejects_missing_anchor_and_disambiguates_moved_folders() {
        let mut tree = SectionTree::default();
        let a = tree.create_folder(None, "Shots");
        let b = tree.create_folder(None, "Archive");
        let sub = tree.create_folder(Some(&b), "Shots");

        // Moving folder into sibling with identical name renames it instead of duplicating.
        tree.move_entry(OrganizedEntry::Folder { id: sub.clone() }, None, None)
            .unwrap();
        let names: HashSet<String> = tree
            .folders
            .iter()
            .filter(|f| f.id == a || f.id == sub)
            .map(|f| f.name.to_ascii_lowercase())
            .collect();
        assert_eq!(names.len(), 2);

        // Relative move against a nonexistent anchor returns an error.
        let res = tree.move_entry_relative(
            OrganizedEntry::Folder { id: a },
            &OrganizedEntry::Folder {
                id: "missing-anchor".to_owned(),
            },
            true,
        );
        assert!(res.is_err());

        // Validate rejects slashes in folder names.
        tree.folders[0].name = "bad/name".to_owned();
        assert!(tree.validate("assets_tree").is_err());
    }
}
