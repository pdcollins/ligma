use super::*;
use crate::project::{
    DTypeMode, ModelAdapter, OffloadMode, QuantizationMode, SystemConfig, WorkItem,
};
use crate::queue::PlannedStep;

fn rtx_3080_ti() -> HardwareProfile {
    parse_nvidia_smi_csv("NVIDIA GeForce RTX 3080 Ti, 12288, 8.6", 65_536).unwrap()
}

#[test]
fn parses_nvidia_smi_and_classifies_rtx_3080_ti() {
    let hw = rtx_3080_ti();
    assert_eq!(hw.backend, GpuBackend::Cuda);
    assert_eq!(hw.vram_mb, 12_288);
    assert_eq!(hw.compute_cap, Some((8, 6)));
    assert!(hw.supports_bf16);
    assert!(!hw.supports_fp8);
    assert_eq!(hw.tier, HardwareTier::MidVram);
    assert!(hw.title_bar_warning().is_none());
}

#[test]
fn cpu_only_and_low_vram_emit_title_bar_warnings() {
    let cpu = HardwareProfile::default();
    assert!(cpu.title_bar_warning().is_some());

    let low = parse_nvidia_smi_csv("NVIDIA GeForce RTX 2060, 6144, 7.5", 16_384).unwrap();
    assert!(!low.supports_bf16);
    assert!(low.title_bar_warning().is_some());
}

#[test]
fn preflight_flags_oom_offload_and_passes_healthy_3080_ti_config() {
    let hw = rtx_3080_ti();
    let mut sys = SystemConfig {
        offload_mode: OffloadMode::SequentialCpu,
        ..SystemConfig::default()
    };

    // Healthy FLUX.2-klein setup on RTX 3080 Ti -> zero warnings.
    let step_ok = PlannedStep {
        item: WorkItem::new_image("img-1", "Shot 1"),
        resolved_inputs: Vec::new(),
        audio_resolved_inputs: Vec::new(),
        skip_unchanged_output: None,
        skip_unchanged_backup: None,
        variation_of: None,
        source_work_item_id: None,
        character_shot_id: None,
    };
    assert!(evaluate_queue_compatibility(&hw, &sys, &[step_ok]).is_empty());

    // Ideogram 4.6 with ModelCpu and no NF4 on 12 GB -> Critical warning.
    let mut ideo = WorkItem::new_image("img-2", "Ideo");
    ideo.adapter = ModelAdapter::Ideogram46;
    ideo.model_id = "ideogram-ai/Ideogram-4.6-dev".to_owned();
    sys.offload_mode = OffloadMode::ModelCpu;
    sys.quantization = QuantizationMode::None;
    let warnings = evaluate_queue_compatibility(
        &hw,
        &sys,
        &[PlannedStep {
            item: ideo,
            resolved_inputs: Vec::new(),
            audio_resolved_inputs: Vec::new(),
            skip_unchanged_output: None,
            skip_unchanged_backup: None,
            variation_of: None,
            source_work_item_id: None,
            character_shot_id: None,
        }],
    );
    assert!(
        warnings
            .iter()
            .any(|w| w.severity == WarningSeverity::Critical)
    );
}

#[test]
fn preflight_flags_large_audio_models_on_low_vram() {
    let low_hw = HardwareProfile {
        backend: GpuBackend::Cuda,
        gpu_name: Some("RTX 2060".to_owned()),
        vram_mb: 6_144,
        system_ram_mb: 32_768,
        compute_cap: Some((7, 5)),
        supports_bf16: false,
        supports_fp8: false,
        unified_memory: false,
        tier: HardwareTier::LowVram,
    };
    let sys = SystemConfig {
        dtype: DTypeMode::Float16,
        offload_mode: OffloadMode::None,
        ..SystemConfig::default()
    };

    let mut vid = WorkItem::new_video("vid-a", "Clip With Audio");
    vid.adapter = ModelAdapter::Mock;
    vid.audio.enabled = true;
    vid.audio
        .select_model("facebook/musicgen-stereo-large".to_owned());

    let warnings = evaluate_queue_compatibility(
        &low_hw,
        &sys,
        &[PlannedStep {
            item: vid,
            resolved_inputs: Vec::new(),
            audio_resolved_inputs: Vec::new(),
            skip_unchanged_output: None,
            skip_unchanged_backup: None,
            variation_of: None,
            source_work_item_id: None,
            character_shot_id: None,
        }],
    );
    assert!(warnings.iter().any(|w| w.scope.contains("Audio")));
}

#[test]
fn preflight_and_auto_adjust_handle_ltx_8n_plus_1_and_new_models() {
    let hw = rtx_3080_ti();
    let mut project = crate::project::Project::new("Video Test");
    let mut ltx = WorkItem::new_video("vid-ltx", "LTX Clip");
    ltx.adapter = ModelAdapter::LtxVideo;
    ltx.model_id = "Lightricks/LTX-2.5-Diffusers".to_owned();
    ltx.tuning.width = 700;
    ltx.tuning.height = 500;
    ltx.tuning.num_frames = Some(100);
    project.system.offload_mode = OffloadMode::None;
    project.work_items.push(ltx.clone());

    let warnings = evaluate_queue_compatibility(
        &hw,
        &project.system,
        &[PlannedStep {
            item: ltx,
            resolved_inputs: Vec::new(),
            audio_resolved_inputs: Vec::new(),
            skip_unchanged_output: None,
            skip_unchanged_backup: None,
            variation_of: None,
            source_work_item_id: None,
            character_shot_id: None,
        }],
    );
    assert!(warnings.iter().any(|w| w.title.contains("8n+1")));
    assert!(warnings.iter().any(|w| w.title.contains("divisible by 32")));
    assert!(
        warnings
            .iter()
            .any(|w| w.severity == WarningSeverity::Critical)
    );

    let changes = auto_adjust_project_for_preflight(&hw, &mut project, &[]);
    assert!(!changes.is_empty());
    let fixed = &project.work_items[0];
    assert_eq!(fixed.tuning.width % 32, 0);
    assert_eq!(fixed.tuning.height % 32, 0);
    let nf = fixed.tuning.num_frames.unwrap();
    assert_eq!((nf - 1) % 8, 0);
    assert_eq!(project.system.offload_mode, OffloadMode::GroupLeaf);
}

#[test]
fn preflight_warns_on_wan22_ti2v_5b_last_frame_and_last_without_first() {
    let hw = rtx_3080_ti();
    let sys = SystemConfig {
        offload_mode: OffloadMode::GroupLeaf,
        vae_tiling: true,
        vae_slicing: true,
        ..Default::default()
    };

    let mut ti2v = WorkItem::new_video("vid-wan5b", "Wan 5B Bridge");
    ti2v.adapter = ModelAdapter::Wan22;
    ti2v.model_id = "Wan-AI/Wan2.2-TI2V-5B-Diffusers".to_owned();
    ti2v.tuning.width = 704;
    ti2v.tuning.height = 1280;
    ti2v.tuning.num_frames = Some(81);

    let w_ti2v = evaluate_queue_compatibility(
        &hw,
        &sys,
        &[PlannedStep {
            item: ti2v.clone(),
            resolved_inputs: vec![
                crate::queue::ResolvedInput {
                    path: "assets/start.png".to_owned(),
                    role: crate::project::InputRole::FirstFrame,
                    from_work_item: None,
                },
                crate::queue::ResolvedInput {
                    path: "assets/end.png".to_owned(),
                    role: crate::project::InputRole::LastFrame,
                    from_work_item: None,
                },
            ],
            audio_resolved_inputs: Vec::new(),
            skip_unchanged_output: None,
            skip_unchanged_backup: None,
            variation_of: None,
            source_work_item_id: None,
            character_shot_id: None,
        }],
    );
    assert!(
        w_ti2v
            .iter()
            .any(|w| w.title.contains("TI2V-5B ignores Last Frame")),
        "expected TI2V-5B last-frame warning, got: {w_ti2v:?}"
    );

    let mut a14b = ti2v;
    a14b.model_id = "QuantStack/Wan2.2-I2V-A14B-GGUF".to_owned();
    a14b.tuning.width = 480;
    a14b.tuning.height = 832;

    // A14B with both First + Last Frame has no last-frame warning
    let w_a14b_ok = evaluate_queue_compatibility(
        &hw,
        &sys,
        &[PlannedStep {
            item: a14b.clone(),
            resolved_inputs: vec![
                crate::queue::ResolvedInput {
                    path: "assets/start.png".to_owned(),
                    role: crate::project::InputRole::FirstFrame,
                    from_work_item: None,
                },
                crate::queue::ResolvedInput {
                    path: "assets/end.png".to_owned(),
                    role: crate::project::InputRole::LastFrame,
                    from_work_item: None,
                },
            ],
            audio_resolved_inputs: Vec::new(),
            skip_unchanged_output: None,
            skip_unchanged_backup: None,
            variation_of: None,
            source_work_item_id: None,
            character_shot_id: None,
        }],
    );
    assert!(
        !w_a14b_ok.iter().any(|w| w.title.contains("Last Frame")),
        "unexpected last-frame warning on A14B GGUF: {w_a14b_ok:?}"
    );

    // Last Frame without First Frame emits a Critical warning
    let w_missing_first = evaluate_queue_compatibility(
        &hw,
        &sys,
        &[PlannedStep {
            item: a14b,
            resolved_inputs: vec![crate::queue::ResolvedInput {
                path: "assets/end.png".to_owned(),
                role: crate::project::InputRole::LastFrame,
                from_work_item: None,
            }],
            audio_resolved_inputs: Vec::new(),
            skip_unchanged_output: None,
            skip_unchanged_backup: None,
            variation_of: None,
            source_work_item_id: None,
            character_shot_id: None,
        }],
    );
    assert!(
        w_missing_first.iter().any(|w| {
            w.severity == WarningSeverity::Critical
                && w.title.contains("Last Frame requires a First Frame")
        }),
        "expected critical warning for Last Frame without First Frame, got: {w_missing_first:?}"
    );
}

#[test]
fn preflight_and_auto_adjust_guard_bitsandbytes_and_offload_on_apple_silicon_mps() {
    let m5_max_128 = HardwareProfile {
        backend: GpuBackend::Mps,
        gpu_name: Some("Apple M5 Max".to_owned()),
        vram_mb: 98_304,
        system_ram_mb: 131_072,
        compute_cap: None,
        supports_bf16: true,
        supports_fp8: false,
        unified_memory: true,
        tier: HardwareTier::Workstation,
    };

    let mut project = crate::project::Project::new("Apple MPS Test");
    project.system.offload_mode = OffloadMode::None;
    project.system.quantization = QuantizationMode::BnbNf4;

    let mut flux2_bnb = WorkItem::new_image("img-bnb", "FLUX.2 BnB");
    flux2_bnb.adapter = ModelAdapter::Flux2Dev;
    flux2_bnb.model_id = "diffusers/FLUX.2-dev-bnb-4bit".to_owned();
    project.work_items.push(flux2_bnb.clone());

    let warnings = evaluate_queue_compatibility(
        &m5_max_128,
        &project.system,
        &[PlannedStep {
            item: flux2_bnb,
            resolved_inputs: Vec::new(),
            audio_resolved_inputs: Vec::new(),
            skip_unchanged_output: None,
            skip_unchanged_backup: None,
            variation_of: None,
            source_work_item_id: None,
            character_shot_id: None,
        }],
    );
    assert!(
        warnings.iter().any(|w| {
            w.severity == WarningSeverity::Critical && w.title.contains("bitsandbytes")
        }),
        "expected Critical bitsandbytes warning on MPS, got: {warnings:?}"
    );
    assert!(
        warnings.iter().any(|w| {
            w.severity == WarningSeverity::Critical
                && w.title.contains("diffusers/FLUX.2-dev-bnb-4bit")
        }),
        "expected Critical pre-quantized BnB repo warning on MPS, got: {warnings:?}"
    );

    let changes = auto_adjust_project_for_preflight(&m5_max_128, &mut project, &[]);
    assert_eq!(project.system.quantization, QuantizationMode::None);
    assert!(
        changes.iter().any(|c| c.contains("bitsandbytes")),
        "expected Quantization auto-fix log, got: {changes:?}"
    );

    // FLUX.2-dev BF16 without offload + without staged text encoder exceeds the 96 GB Metal
    // wired cap on a 128 GB Mac and triggers Critical preflight + StagedUnload auto-fix.
    let mut f2_proj = crate::project::Project::new("FLUX2 Dev MPS");
    f2_proj.system.offload_mode = OffloadMode::None;
    f2_proj.system.precompute_and_unload_text_encoder = false;
    let mut f2_item = WorkItem::new_image("img-f2", "FLUX.2-dev");
    f2_item.adapter = ModelAdapter::Flux2Dev;
    f2_item.model_id = "black-forest-labs/FLUX.2-dev".to_owned();
    f2_proj.work_items.push(f2_item.clone());
    let f2_warnings = evaluate_queue_compatibility(
        &m5_max_128,
        &f2_proj.system,
        &[PlannedStep {
            item: f2_item,
            resolved_inputs: Vec::new(),
            audio_resolved_inputs: Vec::new(),
            skip_unchanged_output: None,
            skip_unchanged_backup: None,
            variation_of: None,
            source_work_item_id: None,
            character_shot_id: None,
        }],
    );
    assert!(
        f2_warnings
            .iter()
            .any(|w| { w.severity == WarningSeverity::Critical && w.title.contains("FLUX.2-dev") }),
        "expected Critical FLUX.2-dev BF16 memory warning on 128 GB Mac without staging, got: {f2_warnings:?}"
    );
    let _ = auto_adjust_project_for_preflight(&m5_max_128, &mut f2_proj, &[]);
    assert!(f2_proj.system.precompute_and_unload_text_encoder);
    assert_eq!(f2_proj.system.offload_mode, OffloadMode::StagedUnload);

    // On a smaller 24 GB Mac, Auto-Fix selects unified-memory StagedUnload (NOT CUDA GroupLeaf).
    let m4_24 = HardwareProfile {
        backend: GpuBackend::Mps,
        gpu_name: Some("Apple M4".to_owned()),
        vram_mb: 18_432,
        system_ram_mb: 24_576,
        compute_cap: None,
        supports_bf16: true,
        supports_fp8: false,
        unified_memory: true,
        tier: HardwareTier::MidVram,
    };
    let mut small_proj = crate::project::Project::new("Small Mac");
    small_proj.system.offload_mode = OffloadMode::None;
    let mut wan = WorkItem::new_video("vid-wan", "Wan 5B");
    wan.adapter = ModelAdapter::Wan22;
    wan.model_id = "Wan-AI/Wan2.2-TI2V-5B-Diffusers".to_owned();
    small_proj.work_items.push(wan);
    let _ = auto_adjust_project_for_preflight(&m4_24, &mut small_proj, &[]);
    assert_eq!(small_proj.system.offload_mode, OffloadMode::StagedUnload);

    // On NVIDIA CUDA, selecting DeviceMode::Mlx, Mlx4Bit, or an MLX repo emits Critical warnings
    // and Auto-Fix restores Device -> Auto and Quantization -> None.
    let cuda_hw = rtx_3080_ti();
    let mut cuda_proj = crate::project::Project::new("CUDA MLX Guard");
    cuda_proj.system.device = crate::project::DeviceMode::Mlx;
    cuda_proj.system.quantization = QuantizationMode::Mlx4Bit;
    let mut mlx_img = WorkItem::new_image("img-mlx", "MLX Shot");
    mlx_img.adapter = ModelAdapter::Flux2KleinKv;
    mlx_img.model_id = "mflux-community/FLUX.2-klein-9B-mlx-8bit".to_owned();
    cuda_proj.work_items.push(mlx_img.clone());
    let cuda_warnings = evaluate_queue_compatibility(
        &cuda_hw,
        &cuda_proj.system,
        &[PlannedStep {
            item: mlx_img,
            resolved_inputs: Vec::new(),
            audio_resolved_inputs: Vec::new(),
            skip_unchanged_output: None,
            skip_unchanged_backup: None,
            variation_of: None,
            source_work_item_id: None,
            character_shot_id: None,
        }],
    );
    assert!(
        cuda_warnings.iter().any(|w| {
            w.severity == WarningSeverity::Critical && w.title.contains("Apple Silicon")
        })
    );
    let _ = auto_adjust_project_for_preflight(&cuda_hw, &mut cuda_proj, &[]);
    assert_eq!(cuda_proj.system.device, crate::project::DeviceMode::Auto);
    assert_eq!(cuda_proj.system.quantization, QuantizationMode::None);
}

#[test]
fn high_res_max_presets_and_ideogram_bounds_emit_preflight_warnings() {
    let rtx_4090 = HardwareProfile {
        backend: GpuBackend::Cuda,
        gpu_name: Some("NVIDIA GeForce RTX 4090".to_owned()),
        vram_mb: 24_576,
        system_ram_mb: 65_536,
        compute_cap: Some((8, 9)),
        supports_bf16: true,
        supports_fp8: true,
        unified_memory: false,
        tier: HardwareTier::HighVram,
    };
    let mut proj = crate::project::Project::new("Max Res Check");
    proj.system.vae_tiling = false;
    proj.system.vae_slicing = false;
    proj.system.offload_mode = OffloadMode::GroupLeaf;

    // 1. Ideogram 4.6 at exact Max (4096x4096) passes hard pipeline limits,
    //    but triggers VAE tiling + ultra-high-res warnings on 24 GB VRAM.
    let mut ok_max = WorkItem::new_image("img-id-max", "Ideogram Max");
    ok_max.adapter = ModelAdapter::Ideogram46;
    ok_max.model_id = "ideogram-ai/Ideogram-4.6-dev".to_owned();
    ok_max.tuning.width = 4096;
    ok_max.tuning.height = 4096;
    let warnings_ok = evaluate_queue_compatibility(
        &rtx_4090,
        &proj.system,
        &[PlannedStep {
            item: ok_max.clone(),
            resolved_inputs: Vec::new(),
            audio_resolved_inputs: Vec::new(),
            skip_unchanged_output: None,
            skip_unchanged_backup: None,
            variation_of: None,
            source_work_item_id: None,
            character_shot_id: None,
        }],
    );
    assert!(
        !warnings_ok
            .iter()
            .any(|w| w.title.contains("exceeds pipeline limits")),
        "4096x4096 is within Ideogram 4.6 hard limits: {warnings_ok:?}"
    );
    assert!(
        warnings_ok
            .iter()
            .any(|w| w.title.contains("VAE Tiling/Slicing disabled")),
        "expected VAE tiling warning at 4096x4096: {warnings_ok:?}"
    );
    assert!(
        warnings_ok
            .iter()
            .any(|w| w.title.contains("Ultra-high resolution")),
        "expected ultra-high-res warning on 24 GB VRAM: {warnings_ok:?}"
    );

    // 2. Ideogram 4.6 exceeding 4096*4096 triggers Critical pipeline limits warning.
    let mut over_max = ok_max.clone();
    over_max.tuning.height = 4128;
    let warnings_over = evaluate_queue_compatibility(
        &rtx_4090,
        &proj.system,
        &[PlannedStep {
            item: over_max,
            resolved_inputs: Vec::new(),
            audio_resolved_inputs: Vec::new(),
            skip_unchanged_output: None,
            skip_unchanged_backup: None,
            variation_of: None,
            source_work_item_id: None,
            character_shot_id: None,
        }],
    );
    assert!(
        warnings_over.iter().any(|w| {
            w.severity == WarningSeverity::Critical && w.title.contains("exceeds pipeline limits")
        }),
        "expected Critical bounds warning for 4096x4128: {warnings_over:?}"
    );

    // 3. Auto-Fix automatically enables VAE Tiling & Slicing for >3.5 MP Max presets.
    proj.work_items.push(ok_max);
    let _ = auto_adjust_project_for_preflight(&rtx_4090, &mut proj, &[]);
    assert!(proj.system.vae_tiling && proj.system.vae_slicing);
}

#[test]
fn parses_macos_ioaccelerator_apple_silicon_stats() {
    let m5_max = r#"
+-o AGXAcceleratorG17X  <class AGXAcceleratorG17X, id 0x1000006bb, registered, matched, active>
    {
      "model" = "Apple M5 Max"
      "PerformanceStatistics" = {"In use system memory (driver)"=0,"Alloc system memory"=32198819840,"Tiler Utilization %"=6,"recoveryCount"=0,"Renderer Utilization %"=93,"Device Utilization %"=95,"In use system memory"=24547950592}
    }
"#;
    let sample = parse_macos_ioaccelerator_stats(m5_max).expect("apple silicon sample");
    assert_eq!(sample.util_pct, Some(95.0));
    // 24547950592 bytes / 1048576 = 23410 MiB (must NOT match "In use system memory (driver)"=0).
    assert_eq!(sample.mem_used_mb, Some(23_410));
    assert_eq!(sample.mem_total_mb, None);

    // Fallback to Renderer Utilization % and Alloc system memory when primary keys are absent.
    let fallback = r#""PerformanceStatistics" = {"Renderer Utilization %"=42,"Alloc system memory"=8589934592}"#;
    let sample = parse_macos_ioaccelerator_stats(fallback).expect("fallback sample");
    assert_eq!(sample.util_pct, Some(42.0));
    assert_eq!(sample.mem_used_mb, Some(8_192));
    assert_eq!(sample.mem_total_mb, None);

    // Discrete macOS GPU exposing vramUsedBytes + vramFreeBytes.
    let discrete = r#""PerformanceStatistics" = {"Device Utilization %"=60,"vramUsedBytes"=4294967296,"vramFreeBytes"=4294967296}"#;
    let sample = parse_macos_ioaccelerator_stats(discrete).expect("discrete sample");
    assert_eq!(sample.util_pct, Some(60.0));
    assert_eq!(sample.mem_used_mb, Some(4_096));
    assert_eq!(sample.mem_total_mb, Some(8_192));

    // Dual-GPU output picks peak utilization and active GPU memory.
    let dual = format!("{fallback}\n{m5_max}");
    let sample = parse_macos_ioaccelerator_stats(&dual).expect("dual sample");
    assert_eq!(sample.util_pct, Some(95.0));
    assert_eq!(sample.mem_used_mb, Some(23_410));

    // Empty / sandboxed ioreg output yields None cleanly.
    assert_eq!(
        parse_macos_ioaccelerator_stats("+-o AGXAcceleratorG17X\n{\n}\n"),
        None
    );
}

#[test]
fn parses_macos_ps_cpu_and_vm_stat_and_gpu_budget() {
    let ps_out = " %CPU\n  0.0\n 12.6\n 114.1\n  0.0\n";
    let pct = parse_macos_ps_cpu_pct(ps_out, 18).expect("cpu pct");
    assert!((pct - (126.7 / 18.0)).abs() < 0.05);

    // Clamps above 100% and accepts locale comma decimals.
    assert_eq!(
        parse_macos_ps_cpu_pct(" %CPU\n450,5\n450,5\n", 8),
        Some(100.0)
    );
    assert_eq!(parse_macos_ps_cpu_pct(" %CPU\n", 8), None);

    let vm_out = "\
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                   290307.
Pages active:                                2647719.
Pages wired down:                            1809220.
Pages occupied by compressor:                 131072.
";
    let used_mb = parse_macos_vm_stat_used_mb(vm_out).expect("vm_stat used mb");
    let expected_mb = (2_647_719u64 + 1_809_220 + 131_072) * 16_384 / (1024 * 1024);
    assert_eq!(used_mb, expected_mb);
    assert_eq!(parse_macos_vm_stat_used_mb(""), None);

    // Unified memory Metal budget: default ~75% of RAM, or custom iogpu.wired_limit_mb clamped to RAM.
    assert_eq!(apple_silicon_gpu_budget_mb(131_072, None), 98_304);
    assert_eq!(apple_silicon_gpu_budget_mb(131_072, Some(0)), 98_304);
    assert_eq!(apple_silicon_gpu_budget_mb(131_072, Some(114_688)), 114_688);
    assert_eq!(apple_silicon_gpu_budget_mb(131_072, Some(200_000)), 131_072);
}

#[test]
fn parses_rocm_smi_csv_by_headers_not_column_position() {
    let csv = "\
device,VRAM Total Memory (B),VRAM Total Used Memory (B),Card Series,Card Model
card0,25753026560,104857600,AMD Radeon RX 7900 XTX,0x744c
";
    let hw = parse_rocm_smi_csv(csv, 65_536).expect("rocm parsed");
    assert_eq!(hw.backend, GpuBackend::Rocm);
    assert_eq!(hw.gpu_name.as_deref(), Some("AMD Radeon RX 7900 XTX"));
    assert_eq!(hw.vram_mb, 24_560);
    assert_eq!(hw.tier, HardwareTier::HighVram);
}

#[test]
fn preflight_guards_rocm_nf4_flux2_klein_4b_and_mlx_repos() {
    let rocm_hw = HardwareProfile {
        backend: GpuBackend::Rocm,
        gpu_name: Some("AMD Radeon RX 7900 XTX".to_owned()),
        vram_mb: 24_576,
        system_ram_mb: 65_536,
        compute_cap: None,
        supports_bf16: true,
        supports_fp8: false,
        unified_memory: false,
        tier: HardwareTier::HighVram,
    };
    let mut sys = SystemConfig {
        quantization: QuantizationMode::BnbNf4,
        ..Default::default()
    };
    let rocm_item = WorkItem::new_image("img-rocm", "ROCm Shot");
    let rocm_w = evaluate_queue_compatibility(
        &rocm_hw,
        &sys,
        &[PlannedStep {
            item: rocm_item,
            resolved_inputs: Vec::new(),
            audio_resolved_inputs: Vec::new(),
            skip_unchanged_output: None,
            skip_unchanged_backup: None,
            variation_of: None,
            source_work_item_id: None,
            character_shot_id: None,
        }],
    );
    assert!(
        rocm_w
            .iter()
            .any(|w| w.severity == WarningSeverity::Critical && w.title.contains("ROCm")),
        "expected Critical ROCm NF4 warning, got: {rocm_w:?}"
    );
    let changes = auto_adjust_system_and_items(&rocm_hw, &mut sys, &mut []);
    assert_eq!(sys.quantization, QuantizationMode::None);
    assert!(!changes.is_empty());

    // FLUX.2-klein-4B fits without offload on 16 GB CUDA (unlike 9B ~29 GB).
    let cuda_16 = HardwareProfile {
        backend: GpuBackend::Cuda,
        gpu_name: Some("NVIDIA GeForce RTX 4080".to_owned()),
        vram_mb: 16_384,
        system_ram_mb: 32_768,
        compute_cap: Some((8, 9)),
        supports_bf16: true,
        supports_fp8: true,
        unified_memory: false,
        tier: HardwareTier::MidVram,
    };
    let mut item_4b = WorkItem::new_image("img-4b", "Klein 4B");
    item_4b.adapter = ModelAdapter::Flux2KleinKv;
    item_4b.model_id = "black-forest-labs/FLUX.2-klein-4B".to_owned();
    let no_off_sys = SystemConfig {
        offload_mode: OffloadMode::None,
        quantization: QuantizationMode::None,
        ..Default::default()
    };
    let w_4b = evaluate_queue_compatibility(
        &cuda_16,
        &no_off_sys,
        &[PlannedStep {
            item: item_4b,
            resolved_inputs: Vec::new(),
            audio_resolved_inputs: Vec::new(),
            skip_unchanged_output: None,
            skip_unchanged_backup: None,
            variation_of: None,
            source_work_item_id: None,
            character_shot_id: None,
        }],
    );
    assert!(
        !w_4b.iter().any(|w| w.severity == WarningSeverity::Critical),
        "4B model should not emit Critical 29 GB OOM on 16 GB GPU: {w_4b:?}"
    );

    // Curated Apple Silicon MLX repo should not trigger Critical BF16 OOM warnings.
    let mps_16 = HardwareProfile {
        backend: GpuBackend::Mps,
        gpu_name: Some("Apple Silicon".to_owned()),
        vram_mb: 16_384,
        system_ram_mb: 24_576,
        compute_cap: None,
        supports_bf16: true,
        supports_fp8: false,
        unified_memory: true,
        tier: HardwareTier::MidVram,
    };
    let mut mlx_item = WorkItem::new_image("img-mlx", "Klein MLX");
    mlx_item.adapter = ModelAdapter::Flux2KleinKv;
    mlx_item.model_id = "mflux-community/FLUX.2-klein-4B-mlx-4bit".to_owned();
    let w_mlx = evaluate_queue_compatibility(
        &mps_16,
        &no_off_sys,
        &[PlannedStep {
            item: mlx_item,
            resolved_inputs: Vec::new(),
            audio_resolved_inputs: Vec::new(),
            skip_unchanged_output: None,
            skip_unchanged_backup: None,
            variation_of: None,
            source_work_item_id: None,
            character_shot_id: None,
        }],
    );
    assert!(
        !w_mlx
            .iter()
            .any(|w| w.severity == WarningSeverity::Critical),
        "MLX 4-bit repo should not trigger Critical BF16 OOM: {w_mlx:?}"
    );
}

#[test]
fn minimax_h3_preflight_requires_staged_unload_on_128gb_mac_and_flags_64gb_mac() {
    let mac_128 = HardwareProfile {
        backend: GpuBackend::Mps,
        gpu_name: Some("Apple M5 Max".to_owned()),
        vram_mb: 98_304,
        system_ram_mb: 131_072,
        unified_memory: true,
        compute_cap: None,
        supports_bf16: true,
        supports_fp8: false,
        tier: HardwareTier::Workstation,
    };
    let mut item = WorkItem::new_video("vid-h3", "MiniMax H3");
    item.adapter = ModelAdapter::MiniMaxH3;
    item.model_id = "MiniMaxAI/MiniMax-H3".to_owned();
    item.tuning.width = 1024;
    item.tuning.height = 576;
    item.tuning.num_frames = Some(124);
    item.tuning.fps = Some(24);

    // Without offload on 128 GB Mac (96 GB Metal budget), ~129 GB simultaneous weights must warn Critical.
    let mut proj = crate::project::Project::new("H3 Test");
    proj.system.offload_mode = OffloadMode::None;
    proj.system.precompute_and_unload_text_encoder = false;
    proj.work_items = vec![item.clone()];
    let step = PlannedStep {
        item: item.clone(),
        resolved_inputs: Vec::new(),
        audio_resolved_inputs: Vec::new(),
        skip_unchanged_output: None,
        skip_unchanged_backup: None,
        variation_of: None,
        source_work_item_id: None,
        character_shot_id: None,
    };
    let w_none = evaluate_queue_compatibility(&mac_128, &proj.system, std::slice::from_ref(&step));
    assert!(
        w_none
            .iter()
            .any(|w| w.severity == WarningSeverity::Critical),
        "expected Critical warning for MiniMax-H3 with Offload=None on 128 GB Mac: {w_none:?}"
    );

    // Auto-adjust enables StagedUnload + precompute_and_unload_text_encoder -> zero Critical warnings on 128 GB Mac.
    let changes = auto_adjust_project_for_preflight(&mac_128, &mut proj, &[]);
    assert!(!changes.is_empty());
    assert_eq!(proj.system.offload_mode, OffloadMode::StagedUnload);
    assert!(proj.system.precompute_and_unload_text_encoder);
    let w_fixed = evaluate_queue_compatibility(&mac_128, &proj.system, std::slice::from_ref(&step));
    assert!(
        !w_fixed
            .iter()
            .any(|w| w.severity == WarningSeverity::Critical),
        "expected zero Critical warnings after StagedUnload auto-fix on 128 GB Mac: {w_fixed:?}"
    );

    // Even with StagedUnload, a 64 GB Mac cannot fit a 62 GB DiT + activations (~70-77 GB peak).
    let mac_64 = HardwareProfile {
        vram_mb: 49_152,
        system_ram_mb: 65_536,
        ..mac_128
    };
    let w_64 = evaluate_queue_compatibility(&mac_64, &proj.system, &[step]);
    assert!(
        w_64.iter().any(|w| w.severity == WarningSeverity::Critical),
        "expected Critical warning for MiniMax-H3 on 64 GB Mac: {w_64:?}"
    );
}
