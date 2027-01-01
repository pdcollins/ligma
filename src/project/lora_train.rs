//! Generalized LoRA training configuration (`WorkItemKind::LoraTrain` / `ModelAdapter::LoraTrain`).
//!
//! Designed to support any training use case (Character / Person, Art Style, Object / Product,
//! Clothing / Outfit, Concept / Lighting, Custom) with preset-tuned defaults and model-agnostic
//! schema fields. Initial Python trainer backend targets `FLUX.2-klein` (`base-9B`, `base-4B`,
//! `9b-kv`, `9B`, `4B`) with modular dispatch ready for additional architectures.

use serde::{Deserialize, Serialize};

pub const IMAGE_EXTS: &[&str] = &["png", "jpg", "jpeg", "webp"];
pub const LORA_EXTS: &[&str] = &["safetensors"];

pub fn is_image_path(path: &str) -> bool {
    std::path::Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| IMAGE_EXTS.iter().any(|v| v.eq_ignore_ascii_case(ext)))
}

pub fn is_safetensors_path(path: &str) -> bool {
    std::path::Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| LORA_EXTS.iter().any(|v| v.eq_ignore_ascii_case(ext)))
}

/// High-level training goal preset that sets smart defaults for LoRA rank, steps, learning rate,
/// face-aware cropping, and Vision I2T auto-captioning behavior.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoraTrainPreset {
    #[default]
    Character,
    Style,
    Object,
    Clothing,
    Concept,
    Custom,
}

impl LoraTrainPreset {
    pub const ALL: [LoraTrainPreset; 6] = [
        Self::Character,
        Self::Style,
        Self::Object,
        Self::Clothing,
        Self::Concept,
        Self::Custom,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Self::Character => "character",
            Self::Style => "style",
            Self::Object => "object",
            Self::Clothing => "clothing",
            Self::Concept => "concept",
            Self::Custom => "custom",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Character => "Character / Person",
            Self::Style => "Art Style / Aesthetic",
            Self::Object => "Object / Product",
            Self::Clothing => "Clothing / Outfit",
            Self::Concept => "Concept / Lighting / Pose",
            Self::Custom => "Custom",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Character => "Character",
            Self::Style => "Style",
            Self::Object => "Object",
            Self::Clothing => "Clothing",
            Self::Concept => "Concept",
            Self::Custom => "Custom",
        }
    }

    pub fn tooltip(self) -> &'static str {
        match self {
            Self::Character => {
                "Locks facial structure, build, and identity onto the trigger word. Auto-captioning describes clothing, pose, lighting, and setting while omitting immutable facial traits; enables face-aware cropping."
            }
            Self::Style => {
                "Learns brushwork, palette, and artistic medium. Auto-captioning describes literal scene subjects while omitting medium/style descriptors so the aesthetic binds to the trigger word."
            }
            Self::Object => {
                "Learns a specific product, prop, or item across angles and lighting. Auto-captioning describes placement, surfaces, and environment around the object."
            }
            Self::Clothing => {
                "Learns a specific garment's cut, fabric, and pattern. Auto-captioning describes the wearer, pose, and scene thoroughly so only the garment binds to the trigger word."
            }
            Self::Concept => {
                "Learns a recurring lighting mood, framing style, or abstract visual concept across diverse scenes."
            }
            Self::Custom => {
                "General-purpose LoRA training with full manual control over captions and hyperparameters."
            }
        }
    }

    pub fn default_class_token(self) -> &'static str {
        match self {
            Self::Character => "person",
            Self::Style => "style",
            Self::Object => "object",
            Self::Clothing => "outfit",
            Self::Concept => "",
            Self::Custom => "",
        }
    }
}

/// Which linear projections inside the denoiser receive trainable LoRA adapters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoraTargetPreset {
    AttentionOnly,
    #[default]
    AttentionAndMlp,
}

impl LoraTargetPreset {
    pub const ALL: [LoraTargetPreset; 2] = [Self::AttentionOnly, Self::AttentionAndMlp];

    pub fn id(self) -> &'static str {
        match self {
            Self::AttentionOnly => "attention_only",
            Self::AttentionAndMlp => "attention_and_mlp",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::AttentionOnly => "Attention Only (Smaller / Lower VRAM)",
            Self::AttentionAndMlp => "Attention + MLP (Higher Fidelity)",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::AttentionOnly => "Attn Only",
            Self::AttentionAndMlp => "Attn + MLP",
        }
    }

    pub fn tooltip(self) -> &'static str {
        match self {
            Self::AttentionOnly => {
                "Targets attention projections only (to_q/k/v/out, add_q/k/v/out, single-stream QKV+out). Smaller .safetensors file and lower VRAM."
            }
            Self::AttentionAndMlp => {
                "Targets both attention and feed-forward MLP layers (ff / ff_context). Best facial likeness and fine texture retention for characters and styles."
            }
        }
    }
}

/// Learning-rate schedule applied across training steps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoraLrScheduler {
    Constant,
    ConstantWithWarmup,
    #[default]
    Cosine,
}

impl LoraLrScheduler {
    pub const ALL: [LoraLrScheduler; 3] = [Self::Cosine, Self::ConstantWithWarmup, Self::Constant];

    pub fn id(self) -> &'static str {
        match self {
            Self::Constant => "constant",
            Self::ConstantWithWarmup => "constant_with_warmup",
            Self::Cosine => "cosine",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Constant => "Constant",
            Self::ConstantWithWarmup => "Constant + Warmup",
            Self::Cosine => "Cosine Decay",
        }
    }
}

/// Optimizer backend used for LoRA parameter updates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoraOptimizer {
    #[default]
    AdamW,
    AdamW8bit,
    Adafactor,
}

impl LoraOptimizer {
    pub const ALL: [LoraOptimizer; 3] = [Self::AdamW, Self::AdamW8bit, Self::Adafactor];

    pub fn id(self) -> &'static str {
        match self {
            Self::AdamW => "adamw",
            Self::AdamW8bit => "adamw8bit",
            Self::Adafactor => "adafactor",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::AdamW => "AdamW (Standard)",
            Self::AdamW8bit => "AdamW 8-bit (CUDA BnB)",
            Self::Adafactor => "Adafactor (Low Memory)",
        }
    }

    pub fn tooltip(self) -> &'static str {
        match self {
            Self::AdamW => {
                "Standard PyTorch AdamW in FP32 for trainable LoRA parameters. Cross-platform (CUDA, ROCm, Apple Silicon MPS, CPU)."
            }
            Self::AdamW8bit => {
                "8-bit quantized AdamW via bitsandbytes on CUDA (automatically falls back to standard AdamW on MPS/CPU or if bitsandbytes is absent)."
            }
            Self::Adafactor => {
                "Factored second-moment optimizer with minimal optimizer-state memory. Works across CUDA, MPS, and CPU."
            }
        }
    }
}

/// Noise/timestep sampling distribution for rectified flow-matching LoRA training.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoraTimestepSampling {
    #[default]
    LogitNormal,
    FluxShift,
    Uniform,
}

impl LoraTimestepSampling {
    pub const ALL: [LoraTimestepSampling; 3] = [Self::LogitNormal, Self::FluxShift, Self::Uniform];

    pub fn id(self) -> &'static str {
        match self {
            Self::LogitNormal => "logit_normal",
            Self::FluxShift => "flux_shift",
            Self::Uniform => "uniform",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::LogitNormal => "Logit-Normal (Recommended)",
            Self::FluxShift => "FLUX Empirical Shift",
            Self::Uniform => "Uniform",
        }
    }

    pub fn tooltip(self) -> &'static str {
        match self {
            Self::LogitNormal => {
                "Concentrates training on mid-range noise levels where identity, structure, and details form (SD3 / FLUX standard)."
            }
            Self::FluxShift => {
                "Logit-normal shifted by FLUX.2's resolution-dependent empirical mu schedule."
            }
            Self::Uniform => "Samples sigmas uniformly across (0, 1).",
        }
    }
}

/// Full configuration for a `WorkItemKind::LoraTrain` work item.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LoraTrainConfig {
    pub preset: LoraTrainPreset,
    /// Unique rare trigger token (e.g. `ohwx`, `sks`, `mira9k`). Saved into safetensors metadata.
    pub trigger_word: String,
    /// Optional class noun paired with `trigger_word` (e.g. `woman`, `person`, `style`, `jacket`).
    pub class_token: String,
    /// Optional secondary concept trigger phrases (e.g. `wearing zqv9k boots`) saved into
    /// `.safetensors` metadata and respected by standalone product captions & Prompt Expansion.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub secondary_triggers: Vec<String>,
    /// Fallback caption used when an input has no per-image caption and Vision auto-captioning is off.
    pub default_caption: String,
    /// When true (and Vision LLM is enabled), Phase 0 automatically captions uncaptioned dataset
    /// images using preset-specific instructions before training starts.
    pub auto_caption_with_vision: bool,
    /// Target bucket resolution edge (`512`, `768`, `1024`, snapped to 16 px).
    pub resolution: u32,
    /// Preserve source aspect ratios via resolution-matched 16 px buckets instead of square cropping.
    pub aspect_bucketing: bool,
    /// Anchor crops around detected faces (OpenCV YuNet when available) so portraits keep faces centered.
    pub face_aware_crop: bool,
    /// Random horizontal flip augmentation during dataset loading (keep off for asymmetric faces/logos).
    pub random_flip: bool,
    /// LoRA adapter rank (`4`..=`128`, typically `16` or `32`).
    pub rank: u32,
    /// LoRA scaling alpha (typically equal to `rank`, or `rank / 2`).
    pub alpha: u32,
    pub target_preset: LoraTargetPreset,
    /// Total optimizer steps (`50`..=`10000`).
    pub steps: u32,
    /// Peak learning rate (typically `1e-4` for FLUX.2-klein).
    pub learning_rate: f32,
    pub lr_scheduler: LoraLrScheduler,
    pub warmup_steps: u32,
    pub optimizer: LoraOptimizer,
    /// Micro-batch size per forward/backward pass (`1`..=`8`).
    pub batch_size: u32,
    /// Number of micro-batches accumulated before each optimizer step (`1`..=`16`).
    pub gradient_accumulation_steps: u32,
    /// Probability (`0.0`..=`0.5`) of replacing a caption with `""` during training to improve generalization.
    pub caption_dropout: f32,
    pub timestep_sampling: LoraTimestepSampling,
    /// Enable activation gradient checkpointing on the denoiser (strongly recommended on <=24 GB VRAM / MPS).
    pub gradient_checkpointing: bool,
    pub weight_decay: f32,
    pub max_grad_norm: f32,
    /// Optional intermediate checkpoint save interval in steps (`0` = final output only).
    pub save_every_steps: u32,
    /// Optional validation sample image interval in steps (`0` = off; generates a preview PNG alongside the LoRA).
    pub sample_every_steps: u32,
    /// Prompt used for validation preview samples (auto-derived from trigger + preset when empty).
    pub sample_prompt: String,
    /// Denoising steps for validation preview samples (`4` for distilled, `16`–`24` for base checkpoints).
    pub sample_steps: u32,
}

impl Default for LoraTrainConfig {
    fn default() -> Self {
        Self::from_preset(LoraTrainPreset::Character)
    }
}

impl LoraTrainConfig {
    pub fn from_preset(preset: LoraTrainPreset) -> Self {
        let mut cfg = Self {
            preset,
            trigger_word: "ohwx".to_owned(),
            class_token: preset.default_class_token().to_owned(),
            secondary_triggers: Vec::new(),
            default_caption: String::new(),
            auto_caption_with_vision: true,
            resolution: 768,
            aspect_bucketing: true,
            face_aware_crop: preset == LoraTrainPreset::Character,
            random_flip: false,
            rank: 16,
            alpha: 16,
            target_preset: LoraTargetPreset::AttentionAndMlp,
            steps: 1000,
            learning_rate: 1e-4,
            lr_scheduler: LoraLrScheduler::Cosine,
            warmup_steps: 50,
            optimizer: LoraOptimizer::AdamW,
            batch_size: 1,
            gradient_accumulation_steps: 1,
            caption_dropout: 0.05,
            timestep_sampling: LoraTimestepSampling::LogitNormal,
            gradient_checkpointing: true,
            weight_decay: 0.01,
            max_grad_norm: 1.0,
            save_every_steps: 0,
            sample_every_steps: 250,
            sample_prompt: String::new(),
            sample_steps: 20,
        };
        cfg.apply_preset_hyperparams(preset);
        cfg
    }

    /// Applies recommended preset hyperparameters while preserving the user's `trigger_word`
    /// and custom `sample_prompt` (only updating `class_token` if it was empty or matched
    /// another preset's default).
    pub fn apply_preset(&mut self, preset: LoraTrainPreset) {
        let old_default_class = self.preset.default_class_token();
        if self.class_token.trim().is_empty()
            || self
                .class_token
                .trim()
                .eq_ignore_ascii_case(old_default_class)
        {
            self.class_token = preset.default_class_token().to_owned();
        }
        self.preset = preset;
        self.apply_preset_hyperparams(preset);
    }

    fn apply_preset_hyperparams(&mut self, preset: LoraTrainPreset) {
        match preset {
            LoraTrainPreset::Character => {
                self.rank = 16;
                self.alpha = 16;
                self.steps = 1000;
                self.learning_rate = 1e-4;
                self.caption_dropout = 0.05;
                self.face_aware_crop = true;
                self.random_flip = false;
                self.target_preset = LoraTargetPreset::AttentionAndMlp;
            }
            LoraTrainPreset::Style => {
                self.rank = 32;
                self.alpha = 32;
                self.steps = 1500;
                self.learning_rate = 8e-5;
                self.caption_dropout = 0.1;
                self.face_aware_crop = false;
                self.random_flip = true;
                self.target_preset = LoraTargetPreset::AttentionAndMlp;
            }
            LoraTrainPreset::Object => {
                self.rank = 16;
                self.alpha = 16;
                self.steps = 800;
                self.learning_rate = 1e-4;
                self.caption_dropout = 0.05;
                self.face_aware_crop = false;
                self.random_flip = false;
                self.target_preset = LoraTargetPreset::AttentionAndMlp;
            }
            LoraTrainPreset::Clothing => {
                self.rank = 16;
                self.alpha = 16;
                self.steps = 1000;
                self.learning_rate = 1e-4;
                self.caption_dropout = 0.05;
                self.face_aware_crop = false;
                self.random_flip = true;
                self.target_preset = LoraTargetPreset::AttentionAndMlp;
            }
            LoraTrainPreset::Concept => {
                self.rank = 16;
                self.alpha = 16;
                self.steps = 1200;
                self.learning_rate = 1e-4;
                self.caption_dropout = 0.05;
                self.face_aware_crop = false;
                self.random_flip = true;
                self.target_preset = LoraTargetPreset::AttentionAndMlp;
            }
            LoraTrainPreset::Custom => {}
        }
    }

    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Combines `trigger_word` and `class_token` into the canonical unquoted trigger phrase
    /// (e.g. `"ohwx person"`, `"ohwx style"`, or `"ohwx"`).
    pub fn effective_trigger_phrase(&self) -> String {
        let tw = self.trigger_word.trim();
        let ct = self.class_token.trim();
        match (tw.is_empty(), ct.is_empty()) {
            (true, true) => String::new(),
            (false, true) => tw.to_owned(),
            (true, false) => ct.to_owned(),
            (false, false) => {
                if tw.to_ascii_lowercase().contains(&ct.to_ascii_lowercase()) {
                    tw.to_owned()
                } else {
                    format!("{tw} {ct}")
                }
            }
        }
    }

    /// Returns the effective validation preview prompt, falling back to a sensible preset-aware
    /// prompt built from the trigger phrase when `sample_prompt` is left empty.
    pub fn effective_sample_prompt(&self) -> String {
        let trimmed = self.sample_prompt.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
        let phrase = self.effective_trigger_phrase();
        let subj = if phrase.is_empty() {
            "the trained subject".to_owned()
        } else {
            phrase
        };
        match self.preset {
            LoraTrainPreset::Character => format!(
                "Editorial portrait photograph of {subj} looking toward the camera in natural window light, crisp skin texture, 85mm lens, shallow depth of field"
            ),
            LoraTrainPreset::Style => format!(
                "A sunlit coastal street with stone houses and a small cafe, {subj}, rich detail and balanced composition"
            ),
            LoraTrainPreset::Object => format!(
                "Studio product photograph of {subj} resting on a matte slate table, soft directional key light, crisp detail"
            ),
            LoraTrainPreset::Clothing => format!(
                "Full-body fashion photograph of a person wearing {subj}, walking along a city sidewalk in soft afternoon light"
            ),
            LoraTrainPreset::Concept | LoraTrainPreset::Custom => format!(
                "High-detail photograph featuring {subj}, natural balanced lighting, crisp composition"
            ),
        }
    }

    /// Clamps all numeric bounds to safe ranges and snaps resolution to a 16 px grid.
    pub fn sanitize(&mut self) {
        let snapped_res = ((self.resolution.clamp(256, 4096) + 8) / 16) * 16;
        self.resolution = snapped_res.clamp(256, 4096);
        self.rank = self.rank.clamp(1, 256);
        self.alpha = self.alpha.clamp(1, 512);
        self.steps = self.steps.clamp(10, 20_000);
        if !self.learning_rate.is_finite() {
            self.learning_rate = 1e-4;
        } else {
            self.learning_rate = self.learning_rate.clamp(1e-6, 1e-2);
        }
        self.warmup_steps = self.warmup_steps.min(self.steps / 2);
        self.batch_size = self.batch_size.clamp(1, 64);
        self.gradient_accumulation_steps = self.gradient_accumulation_steps.clamp(1, 64);
        if !self.caption_dropout.is_finite() {
            self.caption_dropout = 0.05;
        } else {
            self.caption_dropout = self.caption_dropout.clamp(0.0, 1.0);
        }
        if !self.weight_decay.is_finite() {
            self.weight_decay = 0.01;
        } else {
            self.weight_decay = self.weight_decay.clamp(0.0, 0.2);
        }
        if !self.max_grad_norm.is_finite() {
            self.max_grad_norm = 1.0;
        } else {
            self.max_grad_norm = self.max_grad_norm.clamp(0.0, 10.0);
        }
        self.save_every_steps = self.save_every_steps.min(self.steps);
        self.sample_every_steps = self.sample_every_steps.min(self.steps);
        self.sample_steps = self.sample_steps.clamp(1, 150);
        let mut clean_sec: Vec<String> = Vec::new();
        for s in &self.secondary_triggers {
            let trimmed = s.trim();
            if !trimmed.is_empty() && !clean_sec.iter().any(|e| e.eq_ignore_ascii_case(trimmed)) {
                clean_sec.push(trimmed.to_owned());
            }
        }
        self.secondary_triggers = clean_sec;
    }

    /// Compact single-line summary for Working Queue rows and tooltips.
    pub fn compact_summary(&self, input_count: usize) -> String {
        let phrase = self.effective_trigger_phrase();
        let mut parts = vec![
            self.preset.short_label().to_owned(),
            format!("r{}", self.rank),
            format!("{}st", self.steps),
            format!("{}px", self.resolution),
        ];
        if input_count > 0 {
            parts.push(format!(
                "{input_count} {}",
                if input_count == 1 { "img" } else { "imgs" }
            ));
        }
        if !phrase.is_empty() {
            parts.push(format!("\"{phrase}\""));
        }
        parts.join(" · ")
    }
}
