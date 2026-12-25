//! Project-level hardware, offload, model, and Local LLM configuration types.

use serde::{Deserialize, Serialize};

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
    Mlx,
    Cpu,
}

impl DeviceMode {
    pub fn label(self) -> &'static str {
        match self {
            DeviceMode::Auto => "Auto",
            DeviceMode::Cuda => "CUDA",
            DeviceMode::Mps => "MPS (Apple Silicon)",
            DeviceMode::Mlx => "MLX (Apple Silicon)",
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
    StagedUnload,
}

impl OffloadMode {
    pub fn label(self) -> &'static str {
        match self {
            OffloadMode::None => "None (Full GPU)",
            OffloadMode::ModelCpu => "Model CPU Offload",
            OffloadMode::SequentialCpu => "Sequential CPU Offload",
            OffloadMode::GroupLeaf => "Group Leaf Offload",
            OffloadMode::StagedUnload => "Staged Unload (Unified Memory)",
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
    Mlx4Bit,
    Mlx8Bit,
}

impl QuantizationMode {
    pub fn label(self) -> &'static str {
        match self {
            QuantizationMode::None => "None",
            QuantizationMode::BnbNf4 => "4-bit NF4 (bitsandbytes)",
            QuantizationMode::Gguf => "GGUF",
            QuantizationMode::Mlx4Bit => "4-bit MLX (Apple Silicon)",
            QuantizationMode::Mlx8Bit => "8-bit MLX (Apple Silicon)",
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
    #[serde(default)]
    pub mlx_cache_limit_gb: Option<f32>,
    #[serde(default)]
    pub mlx_wired_limit_gb: Option<f32>,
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
            mlx_cache_limit_gb: None,
            mlx_wired_limit_gb: None,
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
