use crate::project::{DTypeMode, ModelAdapter, OffloadMode, QuantizationMode, SystemConfig};

use super::{GpuBackend, HardwareProfile};

/// Automatically adjusts fixable project/work-item settings flagged by
/// `evaluate_queue_compatibility` (such as precision, offload mode, VAE tiling/slicing,
/// resolution grid alignment, and Wan 2.2 `4n+1` frame counts), returning human-readable
/// descriptions of every change applied (#30).
pub fn auto_adjust_project_for_preflight(
    hw: &HardwareProfile,
    project: &mut crate::project::Project,
    target_ids: &[String],
) -> Vec<String> {
    let targets: std::collections::HashSet<&str> = target_ids.iter().map(String::as_str).collect();
    let mut selected: Vec<&mut crate::project::WorkItem> = project
        .work_items
        .iter_mut()
        .filter(|w| targets.is_empty() || targets.contains(w.id.as_str()))
        .collect();
    auto_adjust_system_and_items(hw, &mut project.system, &mut selected)
}

/// Automatically adjusts fixable `SystemConfig` and immutable `QueuedWorkItem` snapshot settings
/// flagged by `evaluate_queue_compatibility`, without mutating live project work items.
pub fn auto_adjust_queued_items_for_preflight(
    hw: &HardwareProfile,
    system: &mut SystemConfig,
    queued_items: &mut [crate::project::QueuedWorkItem],
) -> Vec<String> {
    let mut refs: Vec<&mut crate::project::WorkItem> = Vec::new();
    for q in queued_items.iter_mut() {
        refs.push(&mut q.item);
        for up in q.upstream_snapshots.iter_mut() {
            refs.push(up);
        }
    }
    auto_adjust_system_and_items(hw, system, &mut refs)
}

pub(crate) fn auto_adjust_system_and_items(
    hw: &HardwareProfile,
    system: &mut SystemConfig,
    items: &mut [&mut crate::project::WorkItem],
) -> Vec<String> {
    let mut changes = Vec::new();
    let vram_gb = hw.vram_mb as f32 / 1024.0;

    if hw.backend != GpuBackend::CpuOnly && system.dtype == DTypeMode::Bfloat16 && !hw.supports_bf16
    {
        system.dtype = DTypeMode::Float16;
        changes.push("Precision: bfloat16 -> float16".to_owned());
    }
    if matches!(hw.backend, GpuBackend::Mps | GpuBackend::Rocm)
        && system.quantization == QuantizationMode::BnbNf4
    {
        system.quantization = QuantizationMode::None;
        changes
            .push("Quantization: 4-bit NF4 (bitsandbytes) -> None (NVIDIA CUDA-only)".to_owned());
    }
    if hw.backend != GpuBackend::Mps && system.device == crate::project::DeviceMode::Mlx {
        system.device = crate::project::DeviceMode::Auto;
        changes.push("Device: MLX -> Auto (Apple Silicon only)".to_owned());
    }
    if hw.backend != GpuBackend::Mps
        && matches!(
            system.quantization,
            QuantizationMode::Mlx4Bit | QuantizationMode::Mlx8Bit
        )
    {
        system.quantization = QuantizationMode::None;
        changes.push("Quantization: MLX -> None (Apple Silicon only)".to_owned());
    }

    let any_expand = items
        .iter()
        .any(|w| w.expand_prompt || (w.audio.enabled && w.audio.expand_prompt));
    if any_expand && system.local_llm.enabled {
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
            system.local_llm.gpu_layers = "24".to_owned();
            changes.push("Local LLM GPU Layers: all -> 24".to_owned());
        }
    }

    let mut need_offload_upgrade = false;
    let mut need_vae_opts = false;

    for item in items.iter_mut() {
        let item_pixels = (item.tuning.width as u64) * (item.tuning.height as u64);
        if item_pixels > 3_500_000 {
            need_vae_opts = true;
        }
        match item.adapter {
            ModelAdapter::Flux3Klein
            | ModelAdapter::Flux2KleinKv
            | ModelAdapter::Flux1
            | ModelAdapter::QwenImageEdit
            | ModelAdapter::QwenImage
            | ModelAdapter::ZImage
            | ModelAdapter::Sd35 => {
                if hw.backend != GpuBackend::CpuOnly && vram_gb < 24.0 {
                    need_offload_upgrade = true;
                }
                let nw = ((item.tuning.width.max(16) + 8) / 16) * 16;
                let nh = ((item.tuning.height.max(16) + 8) / 16) * 16;
                if nw != item.tuning.width || nh != item.tuning.height {
                    changes.push(format!(
                        "{}: resolution {}x{} -> {}x{} (16px grid)",
                        item.name, item.tuning.width, item.tuning.height, nw, nh
                    ));
                    item.tuning.width = nw;
                    item.tuning.height = nh;
                }
            }
            ModelAdapter::Flux2Dev => {
                let lower_m = item.model_id.to_ascii_lowercase();
                let pre_4bit = lower_m.contains("4bit") || lower_m.contains("bnb");
                let is_nf4 = system.quantization == QuantizationMode::BnbNf4;
                if hw.backend != GpuBackend::CpuOnly && !pre_4bit && !is_nf4 {
                    if vram_gb < 118.0 && !system.precompute_and_unload_text_encoder {
                        system.precompute_and_unload_text_encoder = true;
                        changes.push(
                            "Enabled Precompute & Unload Text Encoder for FLUX.2-dev".to_owned(),
                        );
                    }
                    if vram_gb < 72.0
                        || (hw.backend == GpuBackend::Mps
                            && system.offload_mode == OffloadMode::None
                            && vram_gb < 118.0)
                    {
                        need_offload_upgrade = true;
                    }
                }
                let nw = ((item.tuning.width.max(16) + 8) / 16) * 16;
                let nh = ((item.tuning.height.max(16) + 8) / 16) * 16;
                if nw != item.tuning.width || nh != item.tuning.height {
                    changes.push(format!(
                        "{}: resolution {}x{} -> {}x{} (16px grid)",
                        item.name, item.tuning.width, item.tuning.height, nw, nh
                    ));
                    item.tuning.width = nw;
                    item.tuning.height = nh;
                }
            }
            ModelAdapter::HiDreamI1 => {
                if hw.backend != GpuBackend::CpuOnly && vram_gb < 48.0 {
                    need_offload_upgrade = true;
                }
                let nw = ((item.tuning.width.max(16) + 8) / 16) * 16;
                let nh = ((item.tuning.height.max(16) + 8) / 16) * 16;
                if nw != item.tuning.width || nh != item.tuning.height {
                    changes.push(format!(
                        "{}: resolution {}x{} -> {}x{} (16px grid)",
                        item.name, item.tuning.width, item.tuning.height, nw, nh
                    ));
                    item.tuning.width = nw;
                    item.tuning.height = nh;
                }
            }
            ModelAdapter::Sdxl | ModelAdapter::Sd15 => {
                if hw.backend != GpuBackend::CpuOnly
                    && item.adapter == ModelAdapter::Sdxl
                    && vram_gb < 8.0
                {
                    need_offload_upgrade = true;
                    need_vae_opts = true;
                }
                let nw = ((item.tuning.width.max(16) + 4) / 8) * 8;
                let nh = ((item.tuning.height.max(16) + 4) / 8) * 8;
                if nw != item.tuning.width || nh != item.tuning.height {
                    changes.push(format!(
                        "{}: resolution {}x{} -> {}x{} (8px grid)",
                        item.name, item.tuning.width, item.tuning.height, nw, nh
                    ));
                    item.tuning.width = nw;
                    item.tuning.height = nh;
                }
            }
            ModelAdapter::Ideogram46 => {
                if hw.backend != GpuBackend::CpuOnly && vram_gb < 40.0 {
                    need_offload_upgrade = true;
                }
                let nw = ((item.tuning.width.max(32) + 16) / 32) * 32;
                let nh = ((item.tuning.height.max(32) + 16) / 32) * 32;
                if nw != item.tuning.width || nh != item.tuning.height {
                    changes.push(format!(
                        "{}: resolution {}x{} -> {}x{} (32px grid)",
                        item.name, item.tuning.width, item.tuning.height, nw, nh
                    ));
                    item.tuning.width = nw;
                    item.tuning.height = nh;
                }
            }
            ModelAdapter::MiniMaxH3 => {
                if hw.backend != GpuBackend::CpuOnly {
                    if (vram_gb < 140.0 || hw.backend == GpuBackend::Mps)
                        && !system.precompute_and_unload_text_encoder
                    {
                        system.precompute_and_unload_text_encoder = true;
                        changes.push(
                            "Enabled Precompute & Unload Text Encoder for MiniMax-H3".to_owned(),
                        );
                    }
                    if vram_gb < 140.0 || hw.backend == GpuBackend::Mps {
                        need_offload_upgrade = true;
                    }
                }
                let nw = ((item.tuning.width.max(32) + 16) / 32) * 32;
                let nh = ((item.tuning.height.max(32) + 16) / 32) * 32;
                if nw != item.tuning.width || nh != item.tuning.height {
                    changes.push(format!(
                        "{}: resolution {}x{} -> {}x{} (32px grid)",
                        item.name, item.tuning.width, item.tuning.height, nw, nh
                    ));
                    item.tuning.width = nw;
                    item.tuning.height = nh;
                }
                if let Some(frames) = item.tuning.num_frames
                    && (!(124..=362).contains(&frames) || (frames - 5) % 17 != 0)
                {
                    let clamped = frames.clamp(124, 362);
                    let n = (clamped - 5 + 8) / 17;
                    let snapped = (n * 17 + 5).clamp(124, 362);
                    changes.push(format!(
                        "{}: frames {frames} -> {snapped} (17n+5)",
                        item.name
                    ));
                    item.tuning.num_frames = Some(snapped);
                }
                if let Some(fps) = item.tuning.fps
                    && fps != 24
                {
                    changes.push(format!("{}: fps {fps} -> 24 (MiniMax-H3 fixed)", item.name));
                    item.tuning.fps = Some(24);
                }
            }
            ModelAdapter::LtxVideo => {
                if hw.backend != GpuBackend::CpuOnly && vram_gb < 24.0 {
                    need_offload_upgrade = true;
                    need_vae_opts = true;
                }
                let nw = ((item.tuning.width.max(32) + 16) / 32) * 32;
                let nh = ((item.tuning.height.max(32) + 16) / 32) * 32;
                if nw != item.tuning.width || nh != item.tuning.height {
                    changes.push(format!(
                        "{}: resolution {}x{} -> {}x{} (32px grid)",
                        item.name, item.tuning.width, item.tuning.height, nw, nh
                    ));
                    item.tuning.width = nw;
                    item.tuning.height = nh;
                }
                if let Some(frames) = item.tuning.num_frames
                    && (frames < 9 || (frames - 1) % 8 != 0)
                {
                    let snapped = (((frames.saturating_sub(1) + 4) / 8) * 8 + 1).max(9);
                    changes.push(format!(
                        "{}: frames {frames} -> {snapped} (8n+1)",
                        item.name
                    ));
                    item.tuning.num_frames = Some(snapped);
                }
            }
            ModelAdapter::HunyuanVideo | ModelAdapter::CogVideoX => {
                if hw.backend != GpuBackend::CpuOnly && vram_gb < 24.0 {
                    need_offload_upgrade = true;
                    need_vae_opts = true;
                }
                let nw = ((item.tuning.width.max(16) + 8) / 16) * 16;
                let nh = ((item.tuning.height.max(16) + 8) / 16) * 16;
                if nw != item.tuning.width || nh != item.tuning.height {
                    changes.push(format!(
                        "{}: resolution {}x{} -> {}x{} (16px grid)",
                        item.name, item.tuning.width, item.tuning.height, nw, nh
                    ));
                    item.tuning.width = nw;
                    item.tuning.height = nh;
                }
                if let Some(frames) = item.tuning.num_frames
                    && (frames < 9 || (frames - 1) % 4 != 0)
                {
                    let snapped = (((frames.saturating_sub(1) + 2) / 4) * 4 + 1).max(9);
                    changes.push(format!(
                        "{}: frames {frames} -> {snapped} (4n+1)",
                        item.name
                    ));
                    item.tuning.num_frames = Some(snapped);
                }
            }
            ModelAdapter::Wan22 => {
                if hw.backend != GpuBackend::CpuOnly && vram_gb < 24.0 {
                    need_offload_upgrade = true;
                    need_vae_opts = true;
                }
                let grid = if item.model_id.to_ascii_lowercase().contains("5b") {
                    32
                } else {
                    16
                };
                let nw = ((item.tuning.width.max(grid) + grid / 2) / grid) * grid;
                let nh = ((item.tuning.height.max(grid) + grid / 2) / grid) * grid;
                if nw != item.tuning.width || nh != item.tuning.height {
                    changes.push(format!(
                        "{}: resolution {}x{} -> {}x{} ({grid}px grid)",
                        item.name, item.tuning.width, item.tuning.height, nw, nh
                    ));
                    item.tuning.width = nw;
                    item.tuning.height = nh;
                }
                if let Some(frames) = item.tuning.num_frames
                    && (frames < 9 || (frames - 1) % 4 != 0)
                {
                    let snapped = (((frames.saturating_sub(1) + 2) / 4) * 4 + 1).max(9);
                    changes.push(format!(
                        "{}: frames {frames} -> {snapped} (4n+1)",
                        item.name
                    ));
                    item.tuning.num_frames = Some(snapped);
                }
            }
            ModelAdapter::VideoPostProcess => {
                let pp = &mut item.tuning.post_process;
                if pp.needs_tiling_hint(vram_gb) {
                    pp.upscale.tile_size = crate::project::TileSizeMode::Auto;
                    changes.push(format!("{}: Tile Size Off -> Auto", item.name));
                }
                if pp.needs_diffusion_vsr() {
                    let chunk = pp.upscale.diffusion_chunk_frames;
                    let snapped = crate::project::snap_diffusion_chunk_frames(chunk);
                    if snapped != chunk {
                        pp.upscale.diffusion_chunk_frames = snapped;
                        changes.push(format!(
                            "{}: Diffusion VSR chunk {chunk} -> {snapped} (4n+1)",
                            item.name
                        ));
                    }
                    if hw.backend != GpuBackend::CpuOnly && vram_gb > 0.0 && vram_gb < 12.0 {
                        need_offload_upgrade = true;
                    }
                }
            }
            ModelAdapter::Story => {}
            ModelAdapter::LoraTrain => {
                let lt = &mut item.tuning.lora_train;
                lt.sanitize();
                if hw.backend != GpuBackend::CpuOnly
                    && vram_gb > 0.0
                    && vram_gb < 32.0
                    && !lt.gradient_checkpointing
                {
                    lt.gradient_checkpointing = true;
                    changes.push(format!("{}: enabled Gradient Checkpointing", item.name));
                }
                if hw.backend != GpuBackend::CpuOnly
                    && vram_gb > 0.0
                    && vram_gb < 18.0
                    && lt.resolution > 768
                {
                    lt.resolution = 768;
                    changes.push(format!("{}: Training Resolution -> 768 px", item.name));
                }
                if hw.backend == GpuBackend::Cuda
                    && vram_gb > 0.0
                    && vram_gb < 20.0
                    && !item.model_id.to_ascii_lowercase().contains("4b")
                    && crate::models::adapter_supports_bnb_nf4(
                        ModelAdapter::LoraTrain,
                        &item.model_id,
                    )
                    && system.quantization == QuantizationMode::None
                {
                    system.quantization = QuantizationMode::BnbNf4;
                    changes.push("Quantization -> 4-bit NF4 (QLoRA)".to_owned());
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
    }

    if need_offload_upgrade
        && matches!(
            system.offload_mode,
            OffloadMode::None | OffloadMode::ModelCpu
        )
    {
        if hw.backend == GpuBackend::Mps {
            system.offload_mode = OffloadMode::StagedUnload;
            changes.push("Offload Mode -> Staged Unload (Unified Memory)".to_owned());
        } else {
            system.offload_mode = OffloadMode::GroupLeaf;
            changes.push("Offload Mode -> Group Leaf Offload".to_owned());
        }
    }
    if need_vae_opts && (!system.vae_tiling || !system.vae_slicing) {
        system.vae_tiling = true;
        system.vae_slicing = true;
        changes.push("Enabled VAE Tiling & Slicing".to_owned());
    }

    changes
}
