use crate::project::{DTypeMode, ModelAdapter, OffloadMode, QuantizationMode, SystemConfig};
use crate::queue::PlannedStep;

use super::{GpuBackend, HardwareProfile};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WarningSeverity {
    Warning,
    Critical,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreflightWarning {
    pub severity: WarningSeverity,
    pub scope: String,
    pub title: String,
    pub suggestion: String,
}

pub(super) fn is_prequantized_bnb_repo(lower_model: &str) -> bool {
    lower_model.contains("-bnb")
        || lower_model.contains("_bnb")
        || lower_model.contains("bitsandbytes")
}

/// Evaluates whether the planned work items and `SystemConfig` are likely to succeed on `hw`.
/// Returns an empty vector when settings look healthy for the detected hardware.
pub fn evaluate_queue_compatibility(
    hw: &HardwareProfile,
    system: &SystemConfig,
    steps: &[PlannedStep],
) -> Vec<PreflightWarning> {
    let mut warnings = Vec::new();
    let has_gpu_work = steps.iter().any(|s| {
        if s.item.adapter == ModelAdapter::VideoPostProcess {
            s.item.tuning.post_process.needs_gpu()
                || (s.item.audio.enabled && s.item.audio.effective_adapter() != ModelAdapter::Mock)
        } else {
            !matches!(
                s.item.adapter,
                ModelAdapter::VideoConcat | ModelAdapter::Mock
            ) || (s.item.kind == crate::project::WorkItemKind::VideoGenerate
                && s.item.audio.enabled
                && s.item.audio.effective_adapter() != ModelAdapter::Mock)
        }
    });

    // Required-input checks (checked even for CPU-only VideoConcat items).
    for step in steps {
        let item = &step.item;
        let scope = item.name.clone();
        let lower_model = item.model_id.to_ascii_lowercase();
        match item.adapter {
            ModelAdapter::VideoConcat => {
                let has_clip = step
                    .resolved_inputs
                    .iter()
                    .any(|inp| inp.role == crate::project::InputRole::VideoClip);
                if !has_clip {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Critical,
                        scope,
                        title: "Video Concat has no video clips attached".to_owned(),
                        suggestion: "Attach at least one Video Clip (drag a video item or output onto this Concat item in the project tree).".to_owned(),
                    });
                }
            }
            ModelAdapter::Story => {}
            ModelAdapter::LoraTrain => {
                let target = crate::models::lora_train_target_adapter(&item.model_id);
                if target.is_none() {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Critical,
                        scope: scope.clone(),
                        title: format!(
                            "Base model `{}` is not supported for built-in LoRA training yet",
                            if item.model_id.trim().is_empty() {
                                "<none>"
                            } else {
                                item.model_id.as_str()
                            }
                        ),
                        suggestion: "Select a cached trainable base checkpoint: FLUX.2-klein (base-9B/base-4B), FLUX.1-dev, Z-Image, Qwen-Image, or SDXL.".to_owned(),
                    });
                } else if crate::models::is_lora_train_distilled_checkpoint(&item.model_id) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "`{}` is a step-distilled checkpoint — undistilled base recommended for LoRA training",
                            item.model_id
                        ),
                        suggestion: "For best identity retention and stability, train on an undistilled base checkpoint (e.g. FLUX.2-klein-base-9B, FLUX.1-dev, Z-Image, Qwen-Image, or SDXL base).".to_owned(),
                    });
                }
                let training_imgs: Vec<&crate::queue::ResolvedInput> = step
                    .resolved_inputs
                    .iter()
                    .filter(|inp| {
                        matches!(
                            inp.role,
                            crate::project::InputRole::TrainingSample
                                | crate::project::InputRole::Reference
                        )
                    })
                    .collect();
                if training_imgs.is_empty() {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Critical,
                        scope: scope.clone(),
                        title: "LoRA Trainer has no training images attached".to_owned(),
                        suggestion: "Attach training images from Assets, Outputs, OS files, or upstream Image work items (10–30 varied images recommended for characters).".to_owned(),
                    });
                } else {
                    for inp in &training_imgs {
                        if !crate::project::is_image_path(&inp.path) {
                            warnings.push(PreflightWarning {
                                severity: WarningSeverity::Critical,
                                scope: scope.clone(),
                                title: format!(
                                    "LoRA training input `{}` is not an image file",
                                    inp.path
                                ),
                                suggestion: "Attach image files (.png, .jpg, .jpeg, .webp) for image LoRA training.".to_owned(),
                            });
                        }
                    }
                    if training_imgs.len() < 5 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "Small LoRA dataset ({} image{})",
                                training_imgs.len(),
                                if training_imgs.len() == 1 { "" } else { "s" }
                            ),
                            suggestion: "LoRAs train best with 10–30 varied images (angles, expressions, lighting, crops). Small datasets can overfit quickly—consider fewer steps or generating extra angles first.".to_owned(),
                        });
                    }
                }
                if item.tuning.lora_train.trigger_word.trim().is_empty() {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: "No LoRA trigger word configured".to_owned(),
                        suggestion: "Set a unique rare trigger token (e.g. `ohwx`) in LoRA Training settings so downstream prompts can invoke the trained concept cleanly.".to_owned(),
                    });
                }
                if !item.tuning.lora_train.aspect_bucketing
                    && item.tuning.lora_train.face_aware_crop
                    && !item.tuning.lora_train.secondary_triggers.is_empty()
                {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: "Face-aware square cropping may crop out secondary accessories".to_owned(),
                        suggestion: "Enable Aspect Bucketing (or disable Face-Aware Crop) in LoRA Training settings so full-body footwear/garment accessories stay visible in training buckets.".to_owned(),
                    });
                }
            }
            ModelAdapter::VideoPostProcess => {
                if step.resolved_inputs.is_empty() {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Critical,
                        scope: scope.clone(),
                        title: "Video Post-Process has no input video attached".to_owned(),
                        suggestion: "Attach one or more video clips (drag videos from Outputs, Assets, or upstream Video/Concat work items, or click + Browse...).".to_owned(),
                    });
                } else {
                    for inp in &step.resolved_inputs {
                        if !crate::project::is_video_path(&inp.path) {
                            warnings.push(PreflightWarning {
                                severity: WarningSeverity::Critical,
                                scope: scope.clone(),
                                title: format!(
                                    "Video Post-Process input `{}` is not a video file",
                                    inp.path
                                ),
                                suggestion: "Attach video clips (.mp4, .mov, .mkv, .webm, .avi, .m4v) instead of images or audio files.".to_owned(),
                            });
                        }
                    }
                }
                let pp = &item.tuning.post_process;
                if pp.upscale.enabled
                    && pp.upscale.engine == crate::project::UpscaleEngine::CustomSpandrel
                    && pp
                        .upscale
                        .custom_model_repo
                        .as_deref()
                        .is_none_or(|s| s.trim().is_empty())
                {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Critical,
                        scope,
                        title: "Custom Spandrel upscaler selected without a model repo or path".to_owned(),
                        suggestion: "Choose a cached Post-Processing checkpoint or enter a Hugging Face repo ID / .safetensors path in Tuning -> Spatial Upscaling.".to_owned(),
                    });
                }
            }
            ModelAdapter::QwenImageEdit => {
                if step.resolved_inputs.is_empty() {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Critical,
                        scope,
                        title: "Qwen-Image-Edit requires at least one reference image".to_owned(),
                        suggestion: "Attach a reference image or upstream output to edit, or switch to Qwen-Image / FLUX for text-to-image.".to_owned(),
                    });
                }
            }
            ModelAdapter::Wan22 | ModelAdapter::HunyuanVideo | ModelAdapter::CogVideoX => {
                let is_i2v_only = (lower_model.contains("-i2v") || lower_model.contains("_i2v"))
                    && !lower_model.contains("ti2v");
                if is_i2v_only && step.resolved_inputs.is_empty() {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Critical,
                        scope,
                        title: format!("`{}` is an Image-to-Video checkpoint and requires a starting frame", item.model_id),
                        suggestion: "Attach a First Frame image (from Assets or an upstream Image item), or switch to a T2V/TI2V checkpoint.".to_owned(),
                    });
                }
            }
            ModelAdapter::HunyuanFoley
                if item.kind == crate::project::WorkItemKind::AudioGenerate =>
            {
                let has_video = step.resolved_inputs.iter().any(|inp| {
                    inp.role == crate::project::InputRole::VideoClip
                        || crate::project::is_video_path(&inp.path)
                });
                if !has_video {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Critical,
                        scope,
                        title: "HunyuanVideo-Foley requires a video clip input".to_owned(),
                        suggestion: "Attach a Video Clip input (from Assets or an upstream Video item), or switch to a text-to-audio model such as AudioLDM 2, Stable Audio, MusicGen, MMAudio, TangoFlux, or Bark.".to_owned(),
                    });
                }
            }
            _ => {}
        }
    }

    if !has_gpu_work {
        return warnings;
    }

    let vram_gb = hw.vram_mb as f32 / 1024.0;
    let ram_gb = hw.system_ram_mb as f32 / 1024.0;

    // Global hardware checks.
    if hw.backend == GpuBackend::CpuOnly {
        let requires_heavy_gpu = steps.iter().any(|s| {
            if s.item.adapter == ModelAdapter::VideoPostProcess {
                s.item.tuning.post_process.needs_diffusion_vsr()
                    || (s.item.audio.enabled
                        && s.item.audio.effective_adapter() != ModelAdapter::Mock)
            } else {
                !matches!(
                    s.item.adapter,
                    ModelAdapter::VideoConcat | ModelAdapter::Mock
                ) || (s.item.kind == crate::project::WorkItemKind::VideoGenerate
                    && s.item.audio.enabled
                    && s.item.audio.effective_adapter() != ModelAdapter::Mock)
            }
        });
        if requires_heavy_gpu {
            warnings.push(PreflightWarning {
                severity: WarningSeverity::Critical,
                scope: "Hardware".to_owned(),
                title: "No supported GPU detected (CPU-only)".to_owned(),
                suggestion: "Running diffusion models on CPU is unsupported or takes hours. Install NVIDIA CUDA drivers, AMD ROCm, or run on Apple Silicon.".to_owned(),
            });
        } else {
            warnings.push(PreflightWarning {
                severity: WarningSeverity::Warning,
                scope: "Hardware".to_owned(),
                title: "No supported GPU detected — neural post-processing will run on CPU".to_owned(),
                suggestion: "Spandrel SR, RIFE, and Face Restoration work on CPU but run significantly slower. For instant CPU speed, use Quick Polish (No AI Download) or run on a CUDA/ROCm/MPS machine.".to_owned(),
            });
        }
    } else if system.dtype == DTypeMode::Bfloat16 && !hw.supports_bf16 {
        warnings.push(PreflightWarning {
            severity: WarningSeverity::Warning,
            scope: "System Config".to_owned(),
            title: format!(
                "bfloat16 selected on GPU without native BF16 ({})",
                hw.gpu_name.as_deref().unwrap_or("GPU")
            ),
            suggestion: "Switch Precision to float16 in System Config to avoid slow software fallback or NaN artifacts.".to_owned(),
        });
    }
    if matches!(hw.backend, GpuBackend::Mps | GpuBackend::Rocm)
        && system.quantization == QuantizationMode::BnbNf4
    {
        let target = if hw.backend == GpuBackend::Rocm {
            "AMD ROCm"
        } else {
            "Apple Silicon MPS"
        };
        warnings.push(PreflightWarning {
            severity: WarningSeverity::Critical,
            scope: "System Config".to_owned(),
            title: format!(
                "4-bit NF4 (bitsandbytes) is NVIDIA CUDA-only and unsupported on {target}"
            ),
            suggestion: "Switch Quantization to None (full BF16/FP16) or GGUF in System Config."
                .to_owned(),
        });
    }
    if hw.backend != GpuBackend::Mps && system.device == crate::project::DeviceMode::Mlx {
        warnings.push(PreflightWarning {
            severity: WarningSeverity::Critical,
            scope: "System Config".to_owned(),
            title: "MLX backend requires an Apple Silicon Mac".to_owned(),
            suggestion: "Switch Device to Auto or CUDA/CPU in System Config.".to_owned(),
        });
    }
    if hw.backend != GpuBackend::Mps
        && matches!(
            system.quantization,
            QuantizationMode::Mlx4Bit | QuantizationMode::Mlx8Bit
        )
    {
        warnings.push(PreflightWarning {
            severity: WarningSeverity::Critical,
            scope: "System Config".to_owned(),
            title: format!(
                "{} quantization requires Apple Silicon (MLX)",
                system.quantization.label()
            ),
            suggestion: "Switch Quantization to None, GGUF, or 4-bit NF4 (CUDA) in System Config."
                .to_owned(),
        });
    }

    // Local LLM / Vision LLM configuration checks.
    // Note: when `local_llm.enabled` is false, Phase 1 expansion is cleanly bypassed at runtime
    // (no Critical catch-22 blocking the run).
    let any_expand = steps.iter().any(|s| {
        s.item.expand_prompt
            || (s.item.kind == crate::project::WorkItemKind::VideoGenerate
                && s.item.audio.enabled
                && s.item.audio.expand_prompt)
    });
    if any_expand && system.local_llm.enabled {
        if system.local_llm.model_id.trim().is_empty() {
            warnings.push(PreflightWarning {
                severity: WarningSeverity::Critical,
                scope: "Local LLM".to_owned(),
                title: "Local LLM is enabled, but no GGUF model is selected".to_owned(),
                suggestion: "Pick a cached GGUF model in System Config -> Local LLM Prompt Expansion, or disable Local LLM.".to_owned(),
            });
        } else {
            let llm_lower = system.local_llm.model_id.to_ascii_lowercase();
            let is_large_llm = llm_lower.contains("35b")
                || llm_lower.contains("32b")
                || llm_lower.contains("70b")
                || llm_lower.contains("72b");
            if is_large_llm
                && vram_gb < 20.0
                && !hw.unified_memory
                && system
                    .local_llm
                    .gpu_layers
                    .trim()
                    .eq_ignore_ascii_case("all")
            {
                warnings.push(PreflightWarning {
                    severity: WarningSeverity::Warning,
                    scope: "Local LLM".to_owned(),
                    title: format!(
                        "`{}` with `-ngl all` may exceed {:.0} GB VRAM",
                        system.local_llm.model_id, vram_gb
                    ),
                    suggestion: "Set GPU Layers (-ngl) to a partial number (e.g. 20–30) or `auto` in System Config so llama-server splits layers across VRAM and system RAM.".to_owned(),
                });
            }
        }
    }
    let any_vision_needed = system.vision_llm.enabled
        && steps.iter().any(|s| {
            !s.resolved_inputs.is_empty()
                && s.character_shot_id.is_none()
                && !s.item.is_video_post_process()
                && !matches!(
                    s.item.kind,
                    crate::project::WorkItemKind::VideoConcat
                        | crate::project::WorkItemKind::AudioGenerate
                        | crate::project::WorkItemKind::CharacterDataset
                        | crate::project::WorkItemKind::Story
                )
        });
    if any_vision_needed && system.vision_llm.model_id.trim().is_empty() {
        warnings.push(PreflightWarning {
            severity: WarningSeverity::Critical,
            scope: "Vision LLM".to_owned(),
            title: "Vision LLM (Image-to-Text) is enabled, but no Vision GGUF model is selected"
                .to_owned(),
            suggestion: "Select a Vision-Language GGUF model (with mmproj) in System Config, or disable Vision LLM.".to_owned(),
        });
    }

    // Per-work-item model vs VRAM / RAM / dimension checks.
    for step in steps {
        let item = &step.item;
        let scope = item.name.clone();
        let lower_model = item.model_id.to_ascii_lowercase();
        let is_gguf = lower_model.contains("gguf") || system.quantization == QuantizationMode::Gguf;
        let adapter_nf4_ok = crate::models::adapter_supports_bnb_nf4(item.adapter, &item.model_id);
        let is_nf4 = system.quantization == QuantizationMode::BnbNf4
            && hw.backend == GpuBackend::Cuda
            && adapter_nf4_ok;
        let is_mlx_effective = hw.backend == GpuBackend::Mps
            && !is_gguf
            && (crate::models::is_mlx_repo_id(&item.model_id)
                || system.device == crate::project::DeviceMode::Mlx
                || matches!(
                    system.quantization,
                    QuantizationMode::Mlx4Bit | QuantizationMode::Mlx8Bit
                ));
        let pixels = (item.tuning.width as u64) * (item.tuning.height as u64);

        if system.quantization == QuantizationMode::BnbNf4
            && hw.backend == GpuBackend::Cuda
            && !adapter_nf4_ok
            && matches!(
                item.adapter,
                ModelAdapter::Flux2KleinKv
                    | ModelAdapter::QwenImage
                    | ModelAdapter::QwenImageEdit
                    | ModelAdapter::ZImage
                    | ModelAdapter::LtxVideo
                    | ModelAdapter::HunyuanVideo
                    | ModelAdapter::CogVideoX
                    | ModelAdapter::Wan22
                    | ModelAdapter::MiniMaxH3
            )
        {
            warnings.push(PreflightWarning {
                severity: WarningSeverity::Warning,
                scope: scope.clone(),
                title: format!(
                    "4-bit NF4 (bitsandbytes) is not implemented for {} and will be ignored",
                    item.adapter.label()
                ),
                suggestion:
                    "Use Offload Mode (Sequential CPU / Group Leaf) or a GGUF/FP8 variant to fit in VRAM."
                        .to_owned(),
            });
        }

        if hw.backend == GpuBackend::Mps && is_prequantized_bnb_repo(&lower_model) {
            warnings.push(PreflightWarning {
                severity: WarningSeverity::Critical,
                scope: scope.clone(),
                title: format!(
                    "`{}` is pre-quantized with bitsandbytes (CUDA-only) and cannot run on Apple Silicon MPS",
                    item.model_id
                ),
                suggestion: "Select the standard BF16/FP16 Diffusers checkpoint (or a GGUF variant where supported) instead.".to_owned(),
            });
        }
        if hw.backend != GpuBackend::Mps
            && (crate::models::is_mlx_repo_id(&item.model_id)
                || item.adapter == ModelAdapter::MlxAudio)
        {
            warnings.push(PreflightWarning {
                severity: WarningSeverity::Critical,
                scope: scope.clone(),
                title: format!(
                    "`{}` is an Apple Silicon MLX model and cannot run on {}",
                    item.model_id,
                    hw.backend.label()
                ),
                suggestion:
                    "Select a PyTorch/Diffusers or GGUF checkpoint for this GPU, or run this project on an Apple Silicon Mac."
                        .to_owned(),
            });
        }

        match item.adapter {
            ModelAdapter::Flux3Klein => {
                // Full BF16 weights ~20.3 GB (5.6B transformer ~11.1 GB + Qwen3-VL-4B ~8.9 GB + VAE ~0.3 GB).
                let is_mlx = hw.backend == GpuBackend::Mps
                    && (crate::models::is_mlx_repo_id(&item.model_id)
                        || system.device == crate::project::DeviceMode::Mlx
                        || matches!(
                            system.quantization,
                            QuantizationMode::Mlx4Bit | QuantizationMode::Mlx8Bit
                        ));
                let is_gguf = lower_model.contains("gguf");
                let is_fp8 = lower_model.contains("fp8");
                if hw.backend != GpuBackend::CpuOnly && !is_mlx && !is_gguf && !is_fp8 && !is_nf4 {
                    if system.offload_mode == OffloadMode::None && vram_gb < 24.0 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "FLUX.3 Image Klein BF16 without offload needs ~22–28 GB VRAM (detected {:.0} GB)",
                                vram_gb
                            ),
                            suggestion: if hw.backend == GpuBackend::Mps {
                                "Enable Staged Unload or switch Device to MLX (with 4-bit/8-bit MLX quantization) in System Config.".to_owned()
                            } else {
                                "Set Offload Mode to Model CPU / Sequential CPU in System Config (or use a GGUF/FP8 variant).".to_owned()
                            },
                        });
                    } else if system.offload_mode == OffloadMode::ModelCpu && vram_gb < 14.0 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "FLUX.3 Image Klein BF16 (~11.1 GB transformer) may be tight on {:.0} GB VRAM",
                                vram_gb
                            ),
                            suggestion: "On 8–12 GB GPUs, use a GGUF/FP8 variant or Sequential CPU offload.".to_owned(),
                        });
                    }
                }
                if is_fp8 && hw.backend != GpuBackend::CpuOnly && !hw.supports_fp8 {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: "FP8 checkpoint selected on GPU without native FP8 tensor cores".to_owned(),
                        suggestion: "Ampere (RTX 30xx) and older GPUs lack native FP8; prefer BF16 with offload or GGUF.".to_owned(),
                    });
                }
                if !item.tuning.width.is_multiple_of(16) || !item.tuning.height.is_multiple_of(16) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Resolution {}x{} is not divisible by 16",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion: "FLUX.3 Image Klein requires width and height divisible by 16 (e.g. 1024x1024, 1280x720).".to_owned(),
                    });
                }
                if item.tuning.steps > 32 && !lower_model.contains("base") {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "FLUX.3 Image Klein is step-distilled for 16 steps (currently {})",
                            item.tuning.steps
                        ),
                        suggestion: "Distilled FLUX.3 Image Klein converges in 16 steps; use flux-3-image-klein-base for 50-step CFG sampling.".to_owned(),
                    });
                }
                let ref_count = item
                    .inputs
                    .iter()
                    .filter(|inp| inp.role() != crate::project::InputRole::Lora)
                    .count();
                if ref_count > 10 {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "FLUX.3 Image Klein supports at most 10 reference images ({ref_count} attached)"
                        ),
                        suggestion: "Keep at most 10 reference inputs; extra references beyond 10 will be ignored.".to_owned(),
                    });
                }
            }
            ModelAdapter::Flux2KleinKv => {
                // Full BF16: 4B ~10–12 GB, 9B ~29 GB (transformer ~18 GB, Qwen3 ~16 GB).
                let is_4b = lower_model.contains("4b");
                let no_offload_min_gb = if is_mlx_effective {
                    if is_4b { 5.0 } else { 11.0 }
                } else if is_4b {
                    12.0
                } else {
                    30.0
                };
                if hw.backend != GpuBackend::CpuOnly && !is_mlx_effective {
                    if system.offload_mode == OffloadMode::None && vram_gb < no_offload_min_gb {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "FLUX.2-klein{} without offload needs ~{:.0} GB VRAM (detected {:.0} GB)",
                                if is_4b { "-4B" } else { "" },
                                no_offload_min_gb,
                                vram_gb
                            ),
                            suggestion: if hw.backend == GpuBackend::Mps {
                                "Enable Staged Unload or switch Device to MLX (4-bit/8-bit) in System Config.".to_owned()
                            } else {
                                "Set Offload Mode to Sequential CPU, Group Leaf, or Model CPU in System Config.".to_owned()
                            },
                        });
                    } else if system.offload_mode == OffloadMode::ModelCpu
                        && !is_4b
                        && vram_gb < 19.0
                        && !lower_model.contains("fp8")
                    {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "FLUX.2-klein BF16 Model CPU Offload can exceed {:.0} GB VRAM",
                                vram_gb
                            ),
                            suggestion: "On 12–16 GB GPUs, use Sequential CPU / Group Leaf offload or FLUX.2-klein-4B.".to_owned(),
                        });
                    }
                    if lower_model.contains("fp8") && !hw.supports_fp8 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: "FP8 checkpoint selected on GPU without native FP8 tensor cores".to_owned(),
                            suggestion: "Ampere (RTX 30xx) and older GPUs lack native FP8; prefer BF16 with offload or FLUX.2-klein-4B.".to_owned(),
                        });
                    }
                } else if hw.backend == GpuBackend::Mps
                    && is_mlx_effective
                    && system.offload_mode == OffloadMode::None
                    && vram_gb < no_offload_min_gb
                {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "FLUX.2-klein MLX may exceed {:.0} GB unified memory without Staged Unload",
                            vram_gb
                        ),
                        suggestion: "Enable Staged Unload or use 4-bit MLX quantization in System Config.".to_owned(),
                    });
                }
                if !item.tuning.width.is_multiple_of(16) || !item.tuning.height.is_multiple_of(16) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Resolution {}x{} is not divisible by 16",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion: "FLUX.2-klein requires width and height divisible by 16 (e.g. 1024x1024, 1344x768).".to_owned(),
                    });
                }
                if item.tuning.steps > 16 && !lower_model.contains("base") {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "FLUX.2-klein is step-distilled for 4–8 steps (currently {})",
                            item.tuning.steps
                        ),
                        suggestion: "High step counts (20+) slow generation and can degrade distilled FLUX.2-klein outputs.".to_owned(),
                    });
                }
            }
            ModelAdapter::Ideogram46 => {
                // Full BF16 ~38 GB; DiT ~18.6 GB, Qwen3-VL ~16 GB.
                if hw.backend != GpuBackend::CpuOnly {
                    if system.offload_mode == OffloadMode::None && vram_gb < 42.0 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "Ideogram 4.6 without offload needs ~38–44 GB VRAM (detected {:.0} GB)",
                                vram_gb
                            ),
                            suggestion: "Use Group Leaf offload (BF16 with 48+ GB RAM) or 4-bit NF4 + Model CPU Offload.".to_owned(),
                        });
                    } else if system.offload_mode == OffloadMode::ModelCpu
                        && !is_nf4
                        && vram_gb < 20.0
                    {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "Ideogram 4.6 BF16 + Model CPU Offload OOMs on {:.0} GB VRAM",
                                vram_gb
                            ),
                            suggestion: "Switch Offload Mode to Group Leaf (with use_stream=false) or set Quantization to 4-bit NF4.".to_owned(),
                        });
                    }
                    if system.offload_mode == OffloadMode::GroupLeaf
                        && system.group_offload_use_stream
                        && vram_gb <= 13.0
                    {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: "Group offload CUDA stream enabled on 12 GB VRAM".to_owned(),
                            suggestion: "Set `group_offload_use_stream: false` in System Config (Advanced) to prevent VRAM ceiling spikes on 12 GB GPUs.".to_owned(),
                        });
                    }
                    if !is_nf4 && ram_gb > 0.0 && ram_gb < 44.0 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "Ideogram 4.6 BF16 needs ~38 GB host RAM when offloading (detected {:.0} GB)",
                                ram_gb
                            ),
                            suggestion: "Enable 4-bit NF4 quantization in System Config to cut RAM usage dramatically.".to_owned(),
                        });
                    }
                }
                if !item.tuning.width.is_multiple_of(32) || !item.tuning.height.is_multiple_of(32) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Resolution {}x{} is not divisible by 32",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion: "Ideogram 4.6 requires width and height divisible by 32 (e.g. 1024x1024, 1344x768).".to_owned(),
                    });
                }
                let min_side = item.tuning.width.min(item.tuning.height);
                let max_side = item.tuning.width.max(item.tuning.height);
                if min_side < 256
                    || max_side > 8192
                    || pixels > 4096 * 4096
                    || (min_side > 0 && (max_side as u64) > (min_side as u64) * 6)
                {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Critical,
                        scope: scope.clone(),
                        title: format!(
                            "Ideogram 4.6 resolution {}x{} exceeds pipeline limits",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion: "Ideogram 4.6 requires sides 256–8192 px, aspect ratio <= 6:1, and total area <= 4096x4096 (16.8 MP).".to_owned(),
                    });
                }
            }
            ModelAdapter::QwenImageEdit => {
                // Q4_K_M ~12.8 GB + Qwen2.5-VL ~16.6 GB; full BF16 ~58 GB.
                if hw.backend != GpuBackend::CpuOnly && !is_mlx_effective {
                    if system.offload_mode == OffloadMode::None
                        && ((is_gguf && vram_gb < 30.0) || (!is_gguf && vram_gb < 60.0))
                    {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "Qwen-Image-Edit without offload will OOM on {:.0} GB VRAM",
                                vram_gb
                            ),
                            suggestion: "Enable Sequential CPU (12 GB) or Model CPU Offload (16–24 GB) in System Config.".to_owned(),
                        });
                    } else if system.offload_mode == OffloadMode::ModelCpu && vram_gb < 15.0 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "Qwen-Image-Edit Model CPU Offload is tight on {:.0} GB VRAM (Qwen2.5-VL is ~16 GB)",
                                vram_gb
                            ),
                            suggestion: "Switch Offload Mode to Sequential CPU or Group Leaf in System Config for reliable 12 GB execution.".to_owned(),
                        });
                    }
                }
                if !item.tuning.width.is_multiple_of(16) || !item.tuning.height.is_multiple_of(16) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Resolution {}x{} is not divisible by 16",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion: "Qwen-Image-Edit requires width and height divisible by 16 (e.g. 1024x1024).".to_owned(),
                    });
                }
            }
            ModelAdapter::Wan22 => {
                let is_14b = lower_model.contains("14b") || lower_model.contains("a14b");
                let grid = if lower_model.contains("5b") { 32 } else { 16 };
                if hw.backend != GpuBackend::CpuOnly {
                    if system.offload_mode == OffloadMode::None
                        && ((is_14b && vram_gb < 44.0) || (!is_14b && vram_gb < 22.0))
                    {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "Wan video without offload exceeds {:.0} GB VRAM",
                                vram_gb
                            ),
                            suggestion: "Set Offload Mode to Sequential CPU or Group Leaf (12–16 GB) or Model CPU (24 GB).".to_owned(),
                        });
                    } else if is_14b
                        && system.offload_mode == OffloadMode::ModelCpu
                        && !is_gguf
                        && vram_gb < 22.0
                    {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "Wan 14B/A14B BF16 + Model CPU Offload will OOM on {:.0} GB VRAM",
                                vram_gb
                            ),
                            suggestion: "Use Sequential CPU / Group Leaf offload or select a GGUF variant for 12–16 GB GPUs.".to_owned(),
                        });
                    }
                    if is_14b && ram_gb > 0.0 && ram_gb < 40.0 && !is_gguf {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "Wan 2.2 A14B MoE offloading uses ~35–50 GB RAM (detected {:.0} GB)",
                                ram_gb
                            ),
                            suggestion: "Consider Wan2.2-TI2V-5B or a GGUF quantized variant to avoid heavy disk swap.".to_owned(),
                        });
                    }
                }
                if let Some(frames) = item.tuning.num_frames
                    && (frames < 5 || (frames - 1) % 4 != 0)
                {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!("Frame count {frames} does not match Wan's 4n+1 rule"),
                        suggestion: "Use a 4n+1 frame count such as 49, 81, or 121 to prevent temporal artifacts or pipeline errors.".to_owned(),
                    });
                }
                if !item.tuning.width.is_multiple_of(grid)
                    || !item.tuning.height.is_multiple_of(grid)
                {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Video size {}x{} is not divisible by {grid}",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion: format!(
                            "Adjust width and height to multiples of {grid} (e.g. 704x1280 for TI2V-5B or 480x832 for 14B)."
                        ),
                    });
                }
                if vram_gb <= 16.0 && (!system.vae_tiling || !system.vae_slicing) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: "VAE Tiling / Slicing disabled for video on <=16 GB VRAM".to_owned(),
                        suggestion: "Enable both VAE Tiling and VAE Slicing in System Config to prevent OOM during final video decode.".to_owned(),
                    });
                }
                let has_first = step.resolved_inputs.iter().any(|inp| {
                    matches!(
                        inp.role,
                        crate::project::InputRole::FirstFrame
                            | crate::project::InputRole::Reference
                    )
                });
                let has_last = step
                    .resolved_inputs
                    .iter()
                    .any(|inp| inp.role == crate::project::InputRole::LastFrame);
                if has_last && !has_first {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Critical,
                        scope: scope.clone(),
                        title: "Wan 2.2 Last Frame requires a First Frame input".to_owned(),
                        suggestion: "Attach a First Frame (or Reference) image alongside Last Frame, or change this input's role to First Frame.".to_owned(),
                    });
                } else if has_last && (lower_model.contains("ti2v") || lower_model.contains("5b")) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: "Wan 2.2 TI2V-5B ignores Last Frame in diffusers".to_owned(),
                        suggestion: "Wan2.2-TI2V-5B uses `expand_timesteps` (first-frame only). Use Wan2.2-I2V-A14B (Diffusers or GGUF) or MiniMax-H3 for First -> Last Frame bridging.".to_owned(),
                    });
                }
            }
            ModelAdapter::Flux2Dev => {
                // 32B DiT (~64 GB) + Mistral-3-24B (~48 GB) + VAE: ~112 GB BF16 total (~70 GB peak
                // when Mistral-3 is precomputed & unloaded first), ~24 GB in 4-bit BnB.
                let pre_4bit = lower_model.contains("4bit") || lower_model.contains("bnb");
                let staged_te = system.precompute_and_unload_text_encoder;
                let none_need = if pre_4bit || is_nf4 {
                    24.0
                } else if staged_te {
                    72.0
                } else {
                    118.0
                };
                if hw.backend != GpuBackend::CpuOnly {
                    if system.offload_mode == OffloadMode::None && vram_gb < none_need {
                        let suggestion = if hw.backend == GpuBackend::Mps {
                            "Switch Offload Mode to Staged Unload (Unified Memory) and keep Precompute & Unload Text Encoder enabled (~70 GB peak vs ~112 GB simultaneous).".to_owned()
                        } else {
                            "Enable Precompute & Unload Text Encoder + Model CPU / Group Leaf offload, or use 4-bit NF4 / diffusers/FLUX.2-dev-bnb-4bit.".to_owned()
                        };
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "FLUX.2-dev without offload needs ~{none_need:.0} GB VRAM (detected {:.0} GB)",
                                vram_gb
                            ),
                            suggestion,
                        });
                    } else if system.offload_mode == OffloadMode::ModelCpu
                        && !is_nf4
                        && !pre_4bit
                        && vram_gb < 68.0
                    {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "FLUX.2-dev BF16 + Model CPU Offload exceeds {:.0} GB VRAM",
                                vram_gb
                            ),
                            suggestion: "Enable 4-bit NF4 quantization or switch to Group Leaf / Sequential CPU offload.".to_owned(),
                        });
                    }
                    if !is_nf4 && !pre_4bit && ram_gb > 0.0 && ram_gb < 72.0 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "FLUX.2-dev BF16 needs ~72+ GB RAM even with staged text encoder (detected {:.0} GB)",
                                ram_gb
                            ),
                            suggestion: if hw.backend == GpuBackend::Mps {
                                "Ensure Precompute & Unload Text Encoder and Staged Unload are enabled, or use FLUX.2-klein-9B (8-bit MLX) on lower-RAM Macs.".to_owned()
                            } else {
                                "Use 4-bit NF4 quantization or `diffusers/FLUX.2-dev-bnb-4bit` to dramatically lower memory usage.".to_owned()
                            },
                        });
                    }
                }
                if !item.tuning.width.is_multiple_of(16) || !item.tuning.height.is_multiple_of(16) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Resolution {}x{} is not divisible by 16",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion: "FLUX.2-dev requires width and height divisible by 16 (e.g. 1024x1024, 1280x720).".to_owned(),
                    });
                }
            }
            ModelAdapter::Flux1 => {
                // 12B DiT + T5-XXL + CLIP-L: ~32 GB BF16 full GPU; ~10-12 GB NF4 + ModelCpu.
                if hw.backend != GpuBackend::CpuOnly && !is_mlx_effective {
                    if system.offload_mode == OffloadMode::None && vram_gb < 32.0 && !is_nf4 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "FLUX.1 without offload needs ~32 GB VRAM (detected {:.0} GB)",
                                vram_gb
                            ),
                            suggestion: "Set Offload Mode to Model CPU (24 GB), Sequential CPU / Group Leaf, or enable 4-bit NF4.".to_owned(),
                        });
                    } else if system.offload_mode == OffloadMode::ModelCpu
                        && vram_gb < 22.0
                        && !is_nf4
                        && !is_gguf
                    {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "FLUX.1 BF16 + Model CPU Offload can exceed {:.0} GB VRAM",
                                vram_gb
                            ),
                            suggestion: "On 12–16 GB GPUs, use Sequential CPU / Group Leaf offload or enable 4-bit NF4 quantization.".to_owned(),
                        });
                    }
                }
                if !item.tuning.width.is_multiple_of(16) || !item.tuning.height.is_multiple_of(16) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Resolution {}x{} is not divisible by 16",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion: "FLUX.1 requires width and height divisible by 16.".to_owned(),
                    });
                }
            }
            ModelAdapter::QwenImage => {
                let is_21 = lower_model.contains("2.1") || lower_model.contains("2_1");
                if hw.backend != GpuBackend::CpuOnly && !is_mlx_effective {
                    let full_need = if is_21 {
                        24.0
                    } else if is_gguf {
                        30.0
                    } else {
                        56.0
                    };
                    if system.offload_mode == OffloadMode::None && vram_gb < full_need && !is_nf4 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "Qwen-Image without offload needs ~{full_need:.0} GB VRAM (detected {:.0} GB)",
                                vram_gb
                            ),
                            suggestion: "Enable Model CPU (16–24 GB) or Sequential CPU / Group Leaf offload (12 GB) in System Config.".to_owned(),
                        });
                    } else if !is_21
                        && system.offload_mode == OffloadMode::ModelCpu
                        && vram_gb < 16.0
                    {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "Qwen-Image 20B + Model CPU Offload is tight on {:.0} GB VRAM",
                                vram_gb
                            ),
                            suggestion: "Use Sequential CPU / Group Leaf offload or Qwen-Image-2.1 (7B) on 12 GB GPUs.".to_owned(),
                        });
                    }
                }
                if !item.tuning.width.is_multiple_of(16) || !item.tuning.height.is_multiple_of(16) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Resolution {}x{} is not divisible by 16",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion: "Qwen-Image requires width and height divisible by 16."
                            .to_owned(),
                    });
                }
            }
            ModelAdapter::ZImage => {
                // 6B DiT + Qwen3-4B: ~18 GB full BF16; ~10-12 GB with ModelCpu.
                if hw.backend != GpuBackend::CpuOnly
                    && !is_mlx_effective
                    && system.offload_mode == OffloadMode::None
                    && vram_gb < 20.0
                    && !is_nf4
                {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Z-Image without offload may exceed {:.0} GB VRAM (~18–20 GB BF16)",
                            vram_gb
                        ),
                        suggestion: "Use Model CPU or Group Leaf offload in System Config for 12–16 GB GPUs.".to_owned(),
                    });
                }
                if !item.tuning.width.is_multiple_of(16) || !item.tuning.height.is_multiple_of(16) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Resolution {}x{} is not divisible by 16",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion: "Z-Image requires width and height divisible by 16.".to_owned(),
                    });
                }
            }
            ModelAdapter::Sdxl => {
                // ~7-8 GB full GPU.
                if hw.backend != GpuBackend::CpuOnly
                    && system.offload_mode == OffloadMode::None
                    && vram_gb < 8.0
                {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "SDXL without offload may exceed {:.0} GB VRAM",
                            vram_gb
                        ),
                        suggestion: "Enable Model CPU Offload and VAE Tiling in System Config on <=8 GB GPUs.".to_owned(),
                    });
                }
                if !item.tuning.width.is_multiple_of(8) || !item.tuning.height.is_multiple_of(8) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Resolution {}x{} is not divisible by 8",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion:
                            "SDXL requires width and height divisible by 8 (16 recommended)."
                                .to_owned(),
                    });
                }
            }
            ModelAdapter::Sd15 => {
                if !item.tuning.width.is_multiple_of(8) || !item.tuning.height.is_multiple_of(8) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Resolution {}x{} is not divisible by 8",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion: "SD 1.5 requires width and height divisible by 8 (512x512–768x768 recommended).".to_owned(),
                    });
                }
            }
            ModelAdapter::Sd35 => {
                let is_large = lower_model.contains("large");
                let full_need = if is_large { 26.0 } else { 15.0 };
                if hw.backend != GpuBackend::CpuOnly {
                    if system.offload_mode == OffloadMode::None && vram_gb < full_need && !is_nf4 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "SD 3.5 without offload needs ~{full_need:.0} GB VRAM (detected {:.0} GB)",
                                vram_gb
                            ),
                            suggestion: "Enable Model CPU, Group Leaf, Sequential CPU offload, or 4-bit NF4 in System Config.".to_owned(),
                        });
                    } else if is_large
                        && system.offload_mode == OffloadMode::ModelCpu
                        && !is_nf4
                        && vram_gb < 18.0
                    {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "SD 3.5 Large BF16 + Model CPU Offload is tight on {:.0} GB VRAM",
                                vram_gb
                            ),
                            suggestion: "Use Group Leaf / Sequential CPU offload or 4-bit NF4 on 12–16 GB GPUs.".to_owned(),
                        });
                    }
                }
                if !item.tuning.width.is_multiple_of(16) || !item.tuning.height.is_multiple_of(16) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Resolution {}x{} is not divisible by 16",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion: "SD 3.5 requires width and height divisible by 16.".to_owned(),
                    });
                }
            }
            ModelAdapter::HiDreamI1 => {
                // 17B DiT + Llama-3.1-8B + T5-XXL + CLIP: ~48 GB full BF16.
                if hw.backend != GpuBackend::CpuOnly {
                    if system.offload_mode == OffloadMode::None && vram_gb < 48.0 && !is_nf4 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "HiDream-I1 without offload needs ~48 GB VRAM (detected {:.0} GB)",
                                vram_gb
                            ),
                            suggestion: "Enable Sequential CPU / Group Leaf offload or 4-bit NF4 quantization.".to_owned(),
                        });
                    } else if system.offload_mode == OffloadMode::ModelCpu
                        && !is_nf4
                        && vram_gb < 28.0
                    {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "HiDream-I1 BF16 + Model CPU Offload exceeds {:.0} GB VRAM",
                                vram_gb
                            ),
                            suggestion:
                                "Switch to Sequential CPU / Group Leaf offload or enable 4-bit NF4."
                                    .to_owned(),
                        });
                    }
                    if !is_nf4 && ram_gb > 0.0 && ram_gb < 44.0 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "HiDream-I1 BF16 offloading uses ~44+ GB host RAM (detected {:.0} GB)",
                                ram_gb
                            ),
                            suggestion: "Enable 4-bit NF4 quantization in System Config to reduce RAM requirements.".to_owned(),
                        });
                    }
                }
                if !item.tuning.width.is_multiple_of(16) || !item.tuning.height.is_multiple_of(16) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Resolution {}x{} is not divisible by 16",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion: "HiDream-I1 requires width and height divisible by 16."
                            .to_owned(),
                    });
                }
            }
            ModelAdapter::MiniMaxH3 => {
                // Partitioned 61.7 GB BF16 transformer + 62.1 GB Qwen3-VL + 9.7 GB VAE + 0.6 GB audio VAE
                // (~129-134 GB simultaneous; ~70-77 GB peak with staged component load/unload).
                let staged = system.offload_mode == OffloadMode::StagedUnload
                    || (system.offload_mode != OffloadMode::None
                        && system.precompute_and_unload_text_encoder);
                if hw.backend != GpuBackend::CpuOnly {
                    if system.offload_mode == OffloadMode::None && vram_gb < 140.0 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "MiniMax-H3 (~129 GB simultaneous weights) without offload exceeds {:.0} GB VRAM",
                                vram_gb
                            ),
                            suggestion: if hw.backend == GpuBackend::Mps {
                                "Switch Offload Mode to Staged Unload (Unified Memory) and keep Precompute & Unload Text Encoder enabled (~70–77 GB peak vs ~134 GB simultaneous).".to_owned()
                            } else {
                                "Enable Staged Unload / Model CPU / Sequential CPU offload with Precompute & Unload Text Encoder so components load and unload one stage at a time.".to_owned()
                            },
                        });
                    } else if hw.backend == GpuBackend::Mps
                        && !staged
                        && ram_gb > 0.0
                        && ram_gb < 160.0
                    {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "MiniMax-H3 without staged component unload (~129 GB weights) exceeds {:.0} GB unified RAM",
                                ram_gb
                            ),
                            suggestion: "Enable Staged Unload (Unified Memory) or Precompute & Unload Text Encoder so Qwen3-VL (62 GB), DiT (62 GB), and VAE (10 GB) never occupy RAM simultaneously.".to_owned(),
                        });
                    } else if hw.backend == GpuBackend::Mps && ram_gb > 0.0 && ram_gb < 96.0 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "MiniMax-H3 (~70–77 GB peak even with staged unload) exceeds {:.0} GB unified RAM",
                                ram_gb
                            ),
                            suggestion: "MiniMax-H3 requires ~96–128 GB+ unified memory on Apple Silicon (62 GB DiT + activations). Use Wan 2.2 or LTX-2 on smaller Macs.".to_owned(),
                        });
                    } else if vram_gb < 24.0 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "MiniMax-H3 is very VRAM-intensive on {:.0} GB GPUs (24 GB+ VRAM & 80 GB+ RAM recommended)",
                                vram_gb
                            ),
                            suggestion: "Keep staged unload / CPU offload enabled and start with Small/Medium 32 px resolution and 124 frames (~5s).".to_owned(),
                        });
                    }
                    let min_ram_gb = if staged { 76.0 } else { 140.0 };
                    if hw.backend != GpuBackend::Mps && ram_gb > 0.0 && ram_gb < min_ram_gb {
                        warnings.push(PreflightWarning {
                            severity: if ram_gb < 64.0 {
                                WarningSeverity::Critical
                            } else {
                                WarningSeverity::Warning
                            },
                            scope: scope.clone(),
                            title: format!(
                                "MiniMax-H3 needs ~{min_ram_gb:.0}+ GB host RAM (detected {:.0} GB)",
                                ram_gb
                            ),
                            suggestion: if staged {
                                "Close memory-heavy apps; each staged MiniMax-H3 component (Qwen3-VL / DiT) is ~62 GB.".to_owned()
                            } else {
                                "Enable Precompute & Unload Text Encoder / Staged Unload to cut host RAM from ~134 GB down to ~76 GB.".to_owned()
                            },
                        });
                    }
                }
                if let Some(frames) = item.tuning.num_frames
                    && (!(124..=362).contains(&frames) || (frames - 5) % 17 != 0)
                {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Frame count {frames} does not match MiniMax-H3's 17n+5 rule (124–362 frames)"
                        ),
                        suggestion: "Use 124 (~5s), 175 (~7.3s), 243 (~10s), or 362 (~15s) frames at 24 fps.".to_owned(),
                    });
                }
                if let Some(fps) = item.tuning.fps
                    && fps != 24
                {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "MiniMax-H3 uses a fixed 24 fps framerate (configured {fps} fps)"
                        ),
                        suggestion: "Set FPS to 24 for accurate MiniMax-H3 timing and audio sync."
                            .to_owned(),
                    });
                }
                if !item.tuning.width.is_multiple_of(32) || !item.tuning.height.is_multiple_of(32) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Video size {}x{} is not divisible by 32",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion: "MiniMax-H3 requires width and height divisible by 32 (e.g. 1344x768, 1024x576, 768x768).".to_owned(),
                    });
                }
            }
            ModelAdapter::LtxVideo => {
                let is_ltx2 = crate::models::is_ltx2_repo(&lower_model);
                let full_need = if is_ltx2 { 32.0 } else { 12.0 };
                if hw.backend != GpuBackend::CpuOnly && !is_mlx_effective {
                    if system.offload_mode == OffloadMode::None && vram_gb < full_need && !is_nf4 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "LTX video without offload needs ~{full_need:.0} GB VRAM (detected {:.0} GB)",
                                vram_gb
                            ),
                            suggestion: "Set Offload Mode to Sequential CPU, Group Leaf, or Model CPU in System Config.".to_owned(),
                        });
                    } else if is_ltx2
                        && system.offload_mode == OffloadMode::ModelCpu
                        && !is_nf4
                        && vram_gb < 20.0
                    {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "LTX-2 BF16 + Model CPU Offload can exceed {:.0} GB VRAM",
                                vram_gb
                            ),
                            suggestion:
                                "Use Sequential CPU or Group Leaf offload on 12–16 GB GPUs."
                                    .to_owned(),
                        });
                    }
                }
                if let Some(frames) = item.tuning.num_frames
                    && (frames < 9 || (frames - 1) % 8 != 0)
                {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!("Frame count {frames} does not match LTX's 8n+1 rule"),
                        suggestion: "Use an 8n+1 frame count such as 49, 81, 97, 121, or 161."
                            .to_owned(),
                    });
                }
                if !item.tuning.width.is_multiple_of(32) || !item.tuning.height.is_multiple_of(32) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Video size {}x{} is not divisible by 32",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion: "LTX requires width and height divisible by 32 (e.g. 768x512, 832x480, 1280x704).".to_owned(),
                    });
                }
                if vram_gb <= 16.0 && (!system.vae_tiling || !system.vae_slicing) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: "VAE Tiling / Slicing disabled for LTX video on <=16 GB VRAM".to_owned(),
                        suggestion: "Enable both VAE Tiling and VAE Slicing in System Config to prevent decode OOM.".to_owned(),
                    });
                }
            }
            ModelAdapter::HunyuanVideo => {
                let is_v15 = lower_model.contains("1.5") || lower_model.contains("1_5");
                let full_need = if is_v15 { 26.0 } else { 36.0 };
                if hw.backend != GpuBackend::CpuOnly {
                    if system.offload_mode == OffloadMode::None && vram_gb < full_need && !is_nf4 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "HunyuanVideo without offload needs ~{full_need:.0} GB VRAM (detected {:.0} GB)",
                                vram_gb
                            ),
                            suggestion: "Enable Sequential CPU / Group Leaf offload (12–16 GB) or Model CPU (24 GB) in System Config.".to_owned(),
                        });
                    } else if system.offload_mode == OffloadMode::ModelCpu
                        && !is_nf4
                        && vram_gb < 18.0
                    {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "HunyuanVideo BF16 + Model CPU Offload can exceed {:.0} GB VRAM",
                                vram_gb
                            ),
                            suggestion: "Use Sequential CPU / Group Leaf offload or 4-bit NF4 on 12–16 GB GPUs.".to_owned(),
                        });
                    }
                }
                if let Some(frames) = item.tuning.num_frames
                    && (frames < 5 || (frames - 1) % 4 != 0)
                {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Frame count {frames} does not match HunyuanVideo's 4n+1 rule"
                        ),
                        suggestion: "Use a 4n+1 frame count such as 49, 61, 81, or 121.".to_owned(),
                    });
                }
                if !item.tuning.width.is_multiple_of(16) || !item.tuning.height.is_multiple_of(16) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Video size {}x{} is not divisible by 16",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion: "HunyuanVideo requires width and height divisible by 16 (e.g. 848x480, 1280x720).".to_owned(),
                    });
                }
                if vram_gb <= 16.0 && (!system.vae_tiling || !system.vae_slicing) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: "VAE Tiling / Slicing disabled for HunyuanVideo on <=16 GB VRAM"
                            .to_owned(),
                        suggestion: "Enable both VAE Tiling and VAE Slicing in System Config."
                            .to_owned(),
                    });
                }
            }
            ModelAdapter::CogVideoX => {
                let is_2b = lower_model.contains("2b");
                let full_need = if is_2b { 12.0 } else { 22.0 };
                if hw.backend != GpuBackend::CpuOnly
                    && system.offload_mode == OffloadMode::None
                    && vram_gb < full_need
                    && !is_nf4
                {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Critical,
                        scope: scope.clone(),
                        title: format!(
                            "CogVideoX without offload needs ~{full_need:.0} GB VRAM (detected {:.0} GB)",
                            vram_gb
                        ),
                        suggestion: "Enable Sequential CPU or Model CPU Offload and VAE Tiling in System Config.".to_owned(),
                    });
                }
                if let Some(frames) = item.tuning.num_frames
                    && (frames < 5 || (frames - 1) % 4 != 0)
                {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!("Frame count {frames} does not match CogVideoX's 4n+1 rule"),
                        suggestion: "Use a 4n+1 frame count such as 25, 49, or 81.".to_owned(),
                    });
                }
                if !item.tuning.width.is_multiple_of(16) || !item.tuning.height.is_multiple_of(16) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Video size {}x{} is not divisible by 16",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion:
                            "CogVideoX requires width and height divisible by 16 (e.g. 720x480)."
                                .to_owned(),
                    });
                }
                if vram_gb <= 16.0 && (!system.vae_tiling || !system.vae_slicing) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: "VAE Tiling / Slicing disabled for CogVideoX on <=16 GB VRAM"
                            .to_owned(),
                        suggestion: "Enable both VAE Tiling and VAE Slicing in System Config."
                            .to_owned(),
                    });
                }
            }
            ModelAdapter::VideoPostProcess => {
                let pp = &item.tuning.post_process;
                if pp.needs_diffusion_vsr() {
                    if !(hw.backend == GpuBackend::Mps
                        && pp.upscale.engine == crate::project::UpscaleEngine::SeedVr2)
                    {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "{} is experimental and requires a Diffusers-compatible checkpoint repo",
                                pp.upscale.engine.short_label()
                            ),
                            suggestion: "Upstream SeedVR2 / FlashVSR repos use custom non-Diffusers scripts and will fail unless pointed at a mainline Diffusers-format repo (model_index.json). For reliable out-of-the-box upscaling, select SPAN ClearReality, 4x-UltraSharp, or Real-ESRGAN AnimeVideo v3.".to_owned(),
                        });
                    }
                    let min_vram = match pp.upscale.engine {
                        crate::project::UpscaleEngine::SeedVr2 => 12.0,
                        _ => 8.0,
                    };
                    if hw.backend != GpuBackend::CpuOnly && vram_gb > 0.0 && vram_gb < min_vram {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "{} Diffusion VSR recommends >= {:.0} GB VRAM (detected {:.1} GB)",
                                pp.upscale.engine.short_label(),
                                min_vram,
                                vram_gb
                            ),
                            suggestion: "Enable CPU Offload in System Config, lower Temporal Chunk Frames to 9–13, or switch to fast SPAN / Real-ESRGAN upscaling.".to_owned(),
                        });
                    }
                    let chunk = pp.upscale.diffusion_chunk_frames;
                    if chunk < 5 || (chunk - 1) % 4 != 0 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "Diffusion VSR chunk size ({chunk}) is not 4n+1 aligned"
                            ),
                            suggestion: "Use a 4n+1 chunk size (e.g. 9, 13, 17, 21, 33) for smooth temporal VAE blending.".to_owned(),
                        });
                    }
                }
                if pp.needs_tiling_hint(vram_gb) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Untiled high-res neural upscaling on {:.1} GB VRAM may OOM",
                            vram_gb
                        ),
                        suggestion: "Set Tile Size to Auto (or 512 px) in Post-Process Tuning -> Spatial Upscaling for seamless tiled inference.".to_owned(),
                    });
                }
            }
            ModelAdapter::Story => {}
            ModelAdapter::LoraTrain => {
                let lt = &item.tuning.lora_train;
                if hw.backend != GpuBackend::CpuOnly && vram_gb > 0.0 {
                    let target_arch = crate::models::lora_train_target_adapter(&item.model_id);
                    let family = crate::models::lora_train_family_label(&item.model_id);
                    let est_min_gb: f32 = match target_arch {
                        Some(ModelAdapter::Sdxl) => 8.0,
                        Some(ModelAdapter::ZImage) => {
                            if is_nf4 {
                                8.0
                            } else {
                                15.0
                            }
                        }
                        Some(ModelAdapter::Flux1) => {
                            if is_nf4 {
                                12.0
                            } else {
                                24.0
                            }
                        }
                        Some(ModelAdapter::QwenImage) => {
                            if is_nf4 {
                                16.0
                            } else {
                                32.0
                            }
                        }
                        _ => {
                            let is_4b = lower_model.contains("4b");
                            match (is_4b, is_nf4) {
                                (true, true) => 7.0,
                                (true, false) => 11.0,
                                (false, true) => 11.0,
                                (false, false) => 20.0,
                            }
                        }
                    };
                    if vram_gb < est_min_gb {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "{family} LoRA training on {:.1} GB VRAM may be tight (est. ~{:.0} GB)",
                                vram_gb, est_min_gb
                            ),
                            suggestion: if !is_nf4 && hw.backend == GpuBackend::Cuda && target_arch != Some(ModelAdapter::Sdxl) {
                                "Enable 4-bit NF4 Quantization in System Config (QLoRA), keep Gradient Checkpointing on, and use 512–768 px resolution with Attention Only targets.".to_owned()
                            } else {
                                "Keep Gradient Checkpointing enabled, use 512–768 px resolution, batch size 1, and Attention Only target layers to minimize memory usage.".to_owned()
                            },
                        });
                    }
                    if !lt.gradient_checkpointing && vram_gb < 36.0 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: "Gradient Checkpointing is disabled for LoRA training".to_owned(),
                            suggestion: "Enable Gradient Checkpointing in LoRA Training settings to cut activation VRAM dramatically with minimal speed impact.".to_owned(),
                        });
                    }
                }
            }
            ModelAdapter::VideoConcat
            | ModelAdapter::Mock
            | ModelAdapter::StableAudio
            | ModelAdapter::AudioLdm2
            | ModelAdapter::MusicGen
            | ModelAdapter::MmAudio
            | ModelAdapter::HunyuanFoley
            | ModelAdapter::TangoFlux
            | ModelAdapter::Bark
            | ModelAdapter::MlxAudio => {}
        }

        let is_spatial_image = !matches!(
            item.adapter,
            ModelAdapter::Wan22
                | ModelAdapter::MiniMaxH3
                | ModelAdapter::LtxVideo
                | ModelAdapter::HunyuanVideo
                | ModelAdapter::CogVideoX
                | ModelAdapter::VideoConcat
                | ModelAdapter::VideoPostProcess
                | ModelAdapter::LoraTrain
                | ModelAdapter::Story
                | ModelAdapter::Mock
                | ModelAdapter::StableAudio
                | ModelAdapter::AudioLdm2
                | ModelAdapter::MusicGen
                | ModelAdapter::MmAudio
                | ModelAdapter::HunyuanFoley
                | ModelAdapter::TangoFlux
                | ModelAdapter::Bark
                | ModelAdapter::MlxAudio
        );
        if is_spatial_image
            && vram_gb > 0.0
            && ((vram_gb <= 16.0 && pixels > 1_600_000) || pixels > 3_500_000)
            && (!system.vae_tiling || !system.vae_slicing)
        {
            warnings.push(PreflightWarning {
                severity: WarningSeverity::Warning,
                scope: scope.clone(),
                title: format!(
                    "High resolution ({}x{}) with VAE Tiling/Slicing disabled",
                    item.tuning.width, item.tuning.height
                ),
                suggestion:
                    "Enable VAE Tiling and VAE Slicing in System Config to avoid decode OOM spikes."
                        .to_owned(),
            });
        }
        if is_spatial_image && vram_gb > 0.0 && vram_gb <= 24.0 && pixels > 4_200_000 {
            let mp = (pixels as f64) / 1_000_000.0;
            warnings.push(PreflightWarning {
                severity: WarningSeverity::Warning,
                scope: scope.clone(),
                title: format!(
                    "Ultra-high resolution ({}x{}, {mp:.1} MP) is very heavy on {:.0} GB VRAM",
                    item.tuning.width, item.tuning.height, vram_gb
                ),
                suggestion:
                    "Keep VAE Tiling/Slicing and CPU offload enabled, or use XL (2K) and upscale if attention/VAE runs out of memory."
                        .to_owned(),
            });
        }

        // Evaluate embedded post-video Audio generation compatibility on VideoGenerate items.
        if item.kind == crate::project::WorkItemKind::VideoGenerate && item.audio.enabled {
            let audio_adapter = item.audio.effective_adapter();
            let audio_scope = format!("{} · Audio", item.name);
            let audio_lower = item.audio.model_id.to_ascii_lowercase();
            if hw.backend != GpuBackend::Mps
                && (crate::models::is_mlx_repo_id(&item.audio.model_id)
                    || audio_adapter == ModelAdapter::MlxAudio)
            {
                warnings.push(PreflightWarning {
                    severity: WarningSeverity::Critical,
                    scope: audio_scope.clone(),
                    title: format!(
                        "Audio model `{}` requires Apple Silicon MLX",
                        item.audio.model_id
                    ),
                    suggestion: "Pick a cross-platform audio model (AudioLDM 2, Stable Audio, MusicGen, MMAudio, Bark) for this GPU."
                        .to_owned(),
                });
            }
            match audio_adapter {
                ModelAdapter::MiniMaxH3 => {
                    if hw.backend != GpuBackend::CpuOnly {
                        if system.offload_mode == OffloadMode::None && vram_gb < 140.0 {
                            warnings.push(PreflightWarning {
                                severity: WarningSeverity::Critical,
                                scope: audio_scope.clone(),
                                title: format!(
                                    "MiniMax-H3 audio extraction (ref2va, ~129 GB un-staged) without offload exceeds {vram_gb:.0} GB VRAM"
                                ),
                                suggestion: "Enable Staged Unload / CPU offload in System Config or pick a lighter dedicated audio model (AudioLDM 2, Stable Audio, MMAudio).".to_owned(),
                            });
                        } else if hw.backend == GpuBackend::Mps && ram_gb > 0.0 && ram_gb < 96.0 {
                            warnings.push(PreflightWarning {
                                severity: WarningSeverity::Critical,
                                scope: audio_scope,
                                title: format!(
                                    "MiniMax-H3 audio extraction (~70 GB staged peak) exceeds {ram_gb:.0} GB unified RAM"
                                ),
                                suggestion: "Use MMAudio, Stable Audio, or AudioLDM 2 on <96 GB Macs."
                                    .to_owned(),
                            });
                        } else if vram_gb < 24.0 {
                            warnings.push(PreflightWarning {
                                severity: WarningSeverity::Warning,
                                scope: audio_scope,
                                title: format!(
                                    "MiniMax-H3 audio mode runs the full 61.7 GB ref2va joint pass on {vram_gb:.0} GB VRAM"
                                ),
                                suggestion: "Keep staged unload / CPU offload enabled, or use MMAudio / Stable Audio / AudioLDM 2 for much faster low-VRAM audio generation.".to_owned(),
                            });
                        }
                    }
                }
                ModelAdapter::LtxVideo => {
                    if hw.backend != GpuBackend::CpuOnly
                        && system.offload_mode == OffloadMode::None
                        && vram_gb < 32.0
                    {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: audio_scope,
                            title: format!(
                                "LTX-2 audio extraction without offload may exceed {vram_gb:.0} GB VRAM"
                            ),
                            suggestion: "Enable CPU offload in System Config or use a dedicated audio model.".to_owned(),
                        });
                    }
                }
                ModelAdapter::HunyuanFoley => {
                    if vram_gb > 0.0 && vram_gb < 12.0 && system.offload_mode == OffloadMode::None {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: audio_scope,
                            title: format!(
                                "HunyuanVideo-Foley (~10–12 GB) with Offload=None on {vram_gb:.1} GB VRAM"
                            ),
                            suggestion: "Enable Model CPU Offload or Sequential CPU Offload in System Config.".to_owned(),
                        });
                    }
                }
                ModelAdapter::MusicGen => {
                    let is_large = audio_lower.contains("large");
                    if is_large && vram_gb > 0.0 && vram_gb < 8.0 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: audio_scope,
                            title: format!(
                                "MusicGen Large (~7–9 GB) may be tight on {vram_gb:.1} GB VRAM"
                            ),
                            suggestion: "Use `facebook/musicgen-stereo-medium` or `facebook/musicgen-small` for <8 GB GPUs.".to_owned(),
                        });
                    }
                }
                ModelAdapter::StableAudio => {
                    if !audio_lower.contains("small")
                        && vram_gb > 0.0
                        && vram_gb < 6.0
                        && system.offload_mode == OffloadMode::None
                    {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: audio_scope,
                            title: format!(
                                "Stable Audio Open 1.0 (~6 GB) with Offload=None on {vram_gb:.1} GB VRAM"
                            ),
                            suggestion: "Enable Model CPU Offload or try `stabilityai/stable-audio-open-small`.".to_owned(),
                        });
                    }
                }
                ModelAdapter::AudioLdm2
                | ModelAdapter::MmAudio
                | ModelAdapter::TangoFlux
                | ModelAdapter::Bark
                | ModelAdapter::MlxAudio
                | ModelAdapter::Mock => {}
                _ => {}
            }
        }
    }

    warnings
}
