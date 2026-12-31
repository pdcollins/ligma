//! Simple System Config form (device, offload, quantization, Local LLM, Vision LLM, LAN server).

use rune::tok::{Theme, type_};
use rune::{Color, Cursor, El, ScrollSpec, col, el, hairline, row, text};

use crate::hf::cache::{self, ModelCategory};
use crate::project::{DTypeMode, DeviceMode, OffloadMode, QuantizationMode};
use crate::ui::widgets::{
    section_header_with_help, simple_dropdown, simple_field_row, simple_slider_row,
    simple_toggle_row, tip,
};
use crate::workspace;
use crate::{RemoteServerState, State};

pub(super) fn simple_system_config_view(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let Some(handle) = &s.active_project else {
        return col();
    };
    let sys = &handle.project.system;

    let device_opts: Vec<(String, String, String)> = vec![
        (
            "Auto".to_owned(),
            DeviceMode::Auto.label().to_owned(),
            "Automatically selects CUDA on NVIDIA Linux/Windows, MPS on Apple Silicon macOS, or CPU fallback.".to_owned(),
        ),
        (
            "Cuda".to_owned(),
            DeviceMode::Cuda.label().to_owned(),
            "Force NVIDIA CUDA GPU acceleration (requires CUDA-enabled PyTorch and NVIDIA drivers).".to_owned(),
        ),
        (
            "Mps".to_owned(),
            DeviceMode::Mps.label().to_owned(),
            "Force Apple Silicon Metal Performance Shaders via PyTorch (M-series Macs with unified memory).".to_owned(),
        ),
        (
            "Mlx".to_owned(),
            DeviceMode::Mlx.label().to_owned(),
            "Run Apple Silicon native MLX pipelines (`mflux`, `mlx-video`, `mlx-audio`) with native Metal graph fusion and 4/8-bit MLX quantization.".to_owned(),
        ),
        (
            "Cpu".to_owned(),
            DeviceMode::Cpu.label().to_owned(),
            "Run strictly on CPU RAM. Extremely slow for diffusion—only useful for debugging.".to_owned(),
        ),
    ];
    let dtype_opts: Vec<(String, String, String)> = vec![
        (
            "Bfloat16".to_owned(),
            DTypeMode::Bfloat16.label().to_owned(),
            "Brain Float 16 (Recommended on RTX 30xx/40xx/50xx & M2+): wide exponent range avoids NaN/black outputs at half the VRAM of float32.".to_owned(),
        ),
        (
            "Float16".to_owned(),
            DTypeMode::Float16.label().to_owned(),
            "Half Precision FP16: best choice for older GPUs without native BF16 (RTX 20xx Turing, Apple M1). Can occasionally overflow on heavy video/edit models.".to_owned(),
        ),
        (
            "Float32".to_owned(),
            DTypeMode::Float32.label().to_owned(),
            "Full 32-bit Precision: maximum numerical precision (Wan 2.2 already uses FP32 for its VAE automatically), but doubles VRAM usage and runs much slower.".to_owned(),
        ),
    ];
    let offload_opts: Vec<(String, String, String)> = vec![
        (
            "SequentialCpu".to_owned(),
            OffloadMode::SequentialCpu.label().to_owned(),
            "Streams one sublayer at a time between RAM and VRAM. Lowest peak VRAM (fits 12 GB GPUs reliably), slower per step due to PCIe transfers.".to_owned(),
        ),
        (
            "GroupLeaf".to_owned(),
            OffloadMode::GroupLeaf.label().to_owned(),
            "Streams leaf module groups asynchronously from pinned CPU RAM. Much faster than Sequential on 12 GB GPUs when you have 48–64 GB system RAM.".to_owned(),
        ),
        (
            "ModelCpu".to_owned(),
            OffloadMode::ModelCpu.label().to_owned(),
            "Moves whole components (Text Encoder, Transformer, VAE) onto GPU one at a time. Ideal for 16–24 GB VRAM, or 12 GB VRAM with 4-bit NF4 quantization.".to_owned(),
        ),
        (
            "None".to_owned(),
            OffloadMode::None.label().to_owned(),
            "Keeps the entire pipeline resident in GPU VRAM. Fastest throughput; requires 24–48+ GB VRAM depending on model.".to_owned(),
        ),
        (
            "StagedUnload".to_owned(),
            OffloadMode::StagedUnload.label().to_owned(),
            "True disk-backed stage-by-stage load/unload: loads only one heavy component (Text Encoder, Transformer, Transformer 2, VAE) into RAM/Metal at a time and evicts previous stages completely from RAM (also enables MLX `--low-ram`). Prevents unified-memory swap panics on large models like MiniMax-H3, FLUX.2-dev, and Wan 2.2.".to_owned(),
        ),
    ];
    let quant_opts: Vec<(String, String, String)> = vec![
        (
            "None".to_owned(),
            QuantizationMode::None.label().to_owned(),
            "Full unquantized checkpoint weights (highest visual fidelity, largest VRAM/RAM footprint).".to_owned(),
        ),
        (
            "BnbNf4".to_owned(),
            QuantizationMode::BnbNf4.label().to_owned(),
            "4-bit NormalFloat quantization via bitsandbytes (~4x smaller VRAM, fits Ideogram 4.6 & FLUX.2 in 12 GB VRAM with Model Offload). NVIDIA CUDA only (not supported on Apple Silicon MPS); skips adaln_modulation to prevent color drift.".to_owned(),
        ),
        (
            "Gguf".to_owned(),
            QuantizationMode::Gguf.label().to_owned(),
            "Loads pre-quantized .gguf transformer weights (Q4_K_M–Q8_0) for GGUF checkpoints like Qwen-Image-Edit-2511-GGUF or Wan2.2-GGUF.".to_owned(),
        ),
        (
            "Mlx4Bit".to_owned(),
            QuantizationMode::Mlx4Bit.label().to_owned(),
            "Apple Silicon native 4-bit MLX quantization (`mflux` / `mlx`): ~4x smaller unified memory footprint with native Metal kernels (Apple Silicon only).".to_owned(),
        ),
        (
            "Mlx8Bit".to_owned(),
            QuantizationMode::Mlx8Bit.label().to_owned(),
            "Apple Silicon native 8-bit MLX quantization (`mflux` / `mlx`): near-lossless fidelity at half memory footprint with fast Metal kernels (Apple Silicon only).".to_owned(),
        ),
    ];

    // Execution Target dropdown options: Local Machine + all remembered LAN servers.
    let mut target_opts: Vec<(String, String, String)> = vec![(
        String::new(),
        "Local Machine".to_owned(),
        "Run work items locally on this computer using local GPU/CPU and local .venv.".to_owned(),
    )];
    for srv in &s.config.remembered_servers {
        let (status_tag, detail_tip) = match s.remote_server_states.get(&srv.id) {
            Some(RemoteServerState::Connected(info)) => (
                "Online",
                format!(
                    "Connected LAN server at {}:{} — {}. Hardware warnings, installed models, and execution run on this server.",
                    srv.host,
                    srv.port,
                    info.hardware.summary()
                ),
            ),
            Some(RemoteServerState::Connecting) => (
                "Connecting...",
                format!("Probing LAN server at {}:{}...", srv.host, srv.port),
            ),
            _ => (
                "Offline",
                format!(
                    "Remembered LAN server at {}:{} ({}). Currently offline — reconnect in Settings -> Client / Server Networking.",
                    srv.host, srv.port, srv.last_gpu_summary
                ),
            ),
        };
        target_opts.push((
            srv.id.clone(),
            format!("{} ({status_tag})", srv.display_name()),
            detail_tip,
        ));
    }
    let current_target_label = match sys.execution_server_id.as_deref() {
        None => "Local Machine".to_owned(),
        Some(id) => s
            .config
            .remembered_servers
            .iter()
            .find(|srv| srv.id == id)
            .map(|srv| {
                let tag = match s.remote_server_states.get(&srv.id) {
                    Some(RemoteServerState::Connected(_)) => "Online",
                    Some(RemoteServerState::Connecting) => "Connecting...",
                    _ => "Offline",
                };
                format!("{} ({tag})", srv.display_name())
            })
            .unwrap_or_else(|| format!("Unknown Server ({id})")),
    };

    // Installed local LLM models from active target's HF cache (server or local) for llama-server.
    let eff_models = s.effective_cached_models();
    let mut llm_model_opts: Vec<(String, String, String)> = eff_models
        .iter()
        .filter(|m| {
            m.supports_category(ModelCategory::LocalInference)
                && m.supported
                && m.detected_adapter.is_none()
        })
        .map(|m| {
            let size_str = cache::format_bytes(m.size_bytes);
            (
                m.repo_id.clone(),
                format!("{} ({size_str})", m.repo_id),
                format!("Installed local LLM ({size_str}). Served by llama-server during Phase 1 prompt expansion, then unloaded before diffusion."),
            )
        })
        .collect();
    if llm_model_opts.is_empty() {
        llm_model_opts.push((
            "Qwen/Qwen3-8B-GGUF".to_owned(),
            "Qwen/Qwen3-8B-GGUF (not cached)".to_owned(),
            "Download a Local Inference GGUF model in the Hugging Face drawer to enable offline prompt expansion.".to_owned(),
        ));
    }

    let selected_llm_model = eff_models
        .iter()
        .find(|m| m.repo_id == sys.local_llm.model_id);
    let selected_llm_ggufs: Vec<(String, String, String)> = selected_llm_model
        .map(|m| {
            let mut v = vec![(
                String::new(),
                "Auto-select first GGUF".to_owned(),
                "Automatically picks the first valid .gguf model shard in the cached snapshot (ignoring mmproj files).".to_owned(),
            )];
            v.extend(m.gguf_files.iter().map(|f| {
                let label = m.format_gguf_option_label(f);
                (
                    f.clone(),
                    label,
                    format!("Use quantization file `{f}` with llama-server (higher Q number = better quality, more VRAM/RAM)."),
                )
            }));
            v
        })
        .unwrap_or_default();

    let mut form = col()
        .key("simple-system-config")
        .grow(1.0)
        .w_full()
        .min_h(0.0)
        .scroll(ScrollSpec::default())
        .padding(12.0)
        .gap(10.0)
        .child(section_header_with_help(
            "EXECUTION TARGET",
            "networking",
            "Open Knowledge Base: Client / Server LAN Execution Mode & Bundling",
            tips,
            t,
            accent,
        ))
        .child(simple_dropdown(
            "sys-exec-target",
            "Run On",
            "Choose whether this project runs on this local computer or offloads bundled work items to a connected LAN ligma server (configure servers in Settings)",
            current_target_label,
            target_opts,
            s.open_dropdown.as_deref() == Some("sys-exec-target"),
            tips,
            t,
            accent,
            |s, val| {
                if let Some(h) = s.active_project.as_mut() {
                    h.project.system.execution_server_id = if val.is_empty() { None } else { Some(val) };
                    s.sync_remote_monitor_targets();
                    s.sync_json_editor_from_selection();
                    s.mark_project_dirty();
                }
            },
        ))
        .child(hairline(t.separator))
        .child(section_header_with_help(
            "COMPUTE & VRAM OFFLOAD",
            "system-config",
            "Open Knowledge Base: Project System Config Reference (precision, offload, quantization)",
            tips,
            t,
            accent,
        ))
        .child(simple_dropdown(
            "sys-device",
            "Device",
            "Compute device passed to PyTorch (Auto selects CUDA on Linux or MPS on Apple Silicon)",
            sys.device.label().to_owned(),
            device_opts,
            s.open_dropdown.as_deref() == Some("sys-device"),
            tips,
            t,
            accent,
            |s, val| {
                if let Some(h) = s.active_project.as_mut() {
                    h.project.system.device = match val.as_str() {
                        "Cuda" => DeviceMode::Cuda,
                        "Mps" => DeviceMode::Mps,
                        "Mlx" => DeviceMode::Mlx,
                        "Cpu" => DeviceMode::Cpu,
                        _ => DeviceMode::Auto,
                    };
                    s.sync_json_editor_from_selection();
                    s.mark_project_dirty();
                }
            },
        ))
        .child(simple_dropdown(
            "sys-dtype",
            "Precision",
            "Tensor floating-point dtype used for diffusion models (bfloat16 recommended on RTX 30xx/40xx)",
            sys.dtype.label().to_owned(),
            dtype_opts,
            s.open_dropdown.as_deref() == Some("sys-dtype"),
            tips,
            t,
            accent,
            |s, val| {
                if let Some(h) = s.active_project.as_mut() {
                    h.project.system.dtype = match val.as_str() {
                        "Float16" => DTypeMode::Float16,
                        "Float32" => DTypeMode::Float32,
                        _ => DTypeMode::Bfloat16,
                    };
                    s.sync_json_editor_from_selection();
                    s.mark_project_dirty();
                }
            },
        ))
        .child(simple_dropdown(
            "sys-offload",
            "Offload Mode",
            "Controls how model layers move between CPU RAM and GPU VRAM (Sequential CPU or Group Leaf fits 12 GB VRAM)",
            sys.offload_mode.label().to_owned(),
            offload_opts,
            s.open_dropdown.as_deref() == Some("sys-offload"),
            tips,
            t,
            accent,
            |s, val| {
                if let Some(h) = s.active_project.as_mut() {
                    h.project.system.offload_mode = match val.as_str() {
                        "None" => OffloadMode::None,
                        "ModelCpu" => OffloadMode::ModelCpu,
                        "GroupLeaf" => OffloadMode::GroupLeaf,
                        "StagedUnload" => OffloadMode::StagedUnload,
                        _ => OffloadMode::SequentialCpu,
                    };
                    s.sync_json_editor_from_selection();
                    s.mark_project_dirty();
                }
            },
        ))
        .child(simple_dropdown(
            "sys-quant",
            "Quantization",
            "Weight quantization mode (None, 4-bit NF4 via bitsandbytes, GGUF, or Apple Silicon 4/8-bit MLX)",
            sys.quantization.label().to_owned(),
            quant_opts,
            s.open_dropdown.as_deref() == Some("sys-quant"),
            tips,
            t,
            accent,
            |s, val| {
                if let Some(h) = s.active_project.as_mut() {
                    h.project.system.quantization = match val.as_str() {
                        "BnbNf4" => QuantizationMode::BnbNf4,
                        "Gguf" => QuantizationMode::Gguf,
                        "Mlx4Bit" => QuantizationMode::Mlx4Bit,
                        "Mlx8Bit" => QuantizationMode::Mlx8Bit,
                        _ => QuantizationMode::None,
                    };
                    s.sync_json_editor_from_selection();
                    s.mark_project_dirty();
                }
            },
        ))
        .child(simple_field_row(
            "sys-python-bin",
            "Python Binary",
            "Path to the Python interpreter with torch/diffusers installed (e.g. .venv/bin/python)",
            &s.simple_sys.python_bin,
            ".venv/bin/python",
            tips,
            t,
            |s| &mut s.simple_sys.python_bin,
        ))
        .child(simple_toggle_row(
            "sys-vae-tiling",
            "sys-vae-tiling-knob",
            "VAE Tiling",
            "Decodes high-resolution latents in tiles to avoid VRAM spikes during VAE decode",
            sys.vae_tiling,
            tips,
            t,
            accent,
            |s| {
                if let Some(h) = s.active_project.as_mut() {
                    h.project.system.vae_tiling = !h.project.system.vae_tiling;
                    s.sync_json_editor_from_selection();
                    s.mark_project_dirty();
                }
            },
        ))
        .child(simple_toggle_row(
            "sys-vae-slicing",
            "sys-vae-slicing-knob",
            "VAE Slicing",
            "Processes batch latents one slice at a time to reduce peak VAE memory",
            sys.vae_slicing,
            tips,
            t,
            accent,
            |s| {
                if let Some(h) = s.active_project.as_mut() {
                    h.project.system.vae_slicing = !h.project.system.vae_slicing;
                    s.sync_json_editor_from_selection();
                    s.mark_project_dirty();
                }
            },
        ))
        .child(simple_toggle_row(
            "sys-reuse-pipe",
            "sys-reuse-pipe-knob",
            "Reuse Pipeline",
            "Keeps the loaded pipeline in memory across consecutive queued items sharing the same model",
            sys.reuse_pipeline_across_items,
            tips,
            t,
            accent,
            |s| {
                if let Some(h) = s.active_project.as_mut() {
                    h.project.system.reuse_pipeline_across_items =
                        !h.project.system.reuse_pipeline_across_items;
                    s.sync_json_editor_from_selection();
                    s.mark_project_dirty();
                }
            },
        ))
        .child(simple_toggle_row(
            "sys-skip-existing",
            "sys-skip-existing-knob",
            "Skip Existing Outputs",
            "Skips regenerating a work item if its output file already exists on disk",
            sys.skip_existing_outputs,
            tips,
            t,
            accent,
            |s| {
                if let Some(h) = s.active_project.as_mut() {
                    h.project.system.skip_existing_outputs =
                        !h.project.system.skip_existing_outputs;
                    s.sync_json_editor_from_selection();
                    s.mark_project_dirty();
                }
            },
        ))
        .child(hairline(t.separator))
        .child(section_header_with_help(
            "LOCAL INFERENCE (LLAMA-SERVER)",
            "local-llm",
            "Open Knowledge Base: Local LLMs & Prompt Expansion guide",
            tips,
            t,
            accent,
        ))
        .child(simple_toggle_row(
            "sys-llm-enabled",
            "sys-llm-enabled-knob",
            "Enable Local LLM",
            "Starts llama-server at queue start to expand opted-in prompts using packaged model guides, then shuts it down to free GPU VRAM before generation",
            sys.local_llm.enabled,
            tips,
            t,
            accent,
            |s| s.toggle_local_llm_enabled(),
        ));

    if sys.local_llm.enabled {
        let current_llm_label = if sys.local_llm.model_id.is_empty() {
            "Select installed text model...".to_owned()
        } else {
            sys.local_llm.model_id.clone()
        };
        form = form.child(simple_dropdown(
            "sys-llm-model",
            "LLM Model",
            "Installed Hugging Face local inference GGUF model to serve with llama-server (to enter a custom path, switch to Advanced JSON)",
            current_llm_label,
            llm_model_opts,
            s.open_dropdown.as_deref() == Some("sys-llm-model"),
            tips,
            t,
            accent,
            |s, val| {
                if let Some(h) = s.active_project.as_mut() {
                    h.project.system.local_llm.model_id = val.clone();
                    h.project.system.local_llm.gguf_file = None;
                    s.sync_json_editor_from_selection();
                    s.mark_project_dirty();
                    s.spawn_save_project();
                }
            },
        ));

        if selected_llm_ggufs.len() > 1 {
            let cur_gguf = sys
                .local_llm
                .gguf_file
                .as_deref()
                .map(|f| {
                    selected_llm_model
                        .map(|m| m.format_gguf_option_label(f))
                        .unwrap_or_else(|| crate::hf::variants::friendly_gguf_label(f))
                })
                .unwrap_or_else(|| "Auto-select first GGUF".to_owned());
            form = form.child(simple_dropdown(
                "sys-llm-gguf",
                "GGUF Quant",
                "Specific GGUF quantization file inside the selected cached model repository",
                cur_gguf,
                selected_llm_ggufs,
                s.open_dropdown.as_deref() == Some("sys-llm-gguf"),
                tips,
                t,
                accent,
                |s, val| {
                    if let Some(h) = s.active_project.as_mut() {
                        h.project.system.local_llm.gguf_file = (!val.is_empty()).then_some(val);
                        s.sync_json_editor_from_selection();
                        s.mark_project_dirty();
                        s.spawn_save_project();
                    }
                },
            ));
        }

        // Guided Local LLM presets & sliders (#31)
        let ctx_val = sys.local_llm.ctx_size;
        let max_tok_val = sys.local_llm.max_tokens;
        let temp_val = sys.local_llm.temperature;
        let ngl_val = sys.local_llm.gpu_layers.trim().to_ascii_lowercase();

        let mut ctx_pills = row().flex_wrap().items_center().gap(4.0);
        for &c in &[4096u32, 8192, 16384] {
            let active = ctx_val == c;
            ctx_pills = ctx_pills.child(
                el().key(format!("sys-llm-ctx-{c}"))
                    .role("radio")
                    .checked(active)
                    .label(format!("{c} context"))
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .px(7.0)
                    .py(3.0)
                    .radius(4.0)
                    .fill(if active { accent } else { t.control_track })
                    .hover_fill(if active { accent } else { t.hover })
                    .on_press(move |s: &mut State| {
                        if let Some(h) = s.active_project.as_mut() {
                            h.project.system.local_llm.ctx_size = c;
                            s.sync_json_editor_from_selection();
                            s.mark_project_dirty();
                            s.spawn_save_project();
                        }
                    })
                    .child(
                        text(if c == 8192 {
                            "8K (rec)".to_owned()
                        } else {
                            format!("{}K", c / 1024)
                        })
                        .font(type_::MONO_CAPTION)
                        .color(if active { t.knob } else { t.text }),
                    ),
            );
        }

        let mut tok_pills = row().flex_wrap().items_center().gap(4.0);
        for &mt in &[512u32, 1024, 2048, 4096] {
            let active = max_tok_val == mt;
            tok_pills = tok_pills.child(
                el().key(format!("sys-llm-tok-{mt}"))
                    .role("radio")
                    .checked(active)
                    .label(format!("{mt} max tokens"))
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .px(7.0)
                    .py(3.0)
                    .radius(4.0)
                    .fill(if active { accent } else { t.control_track })
                    .hover_fill(if active { accent } else { t.hover })
                    .on_press(move |s: &mut State| {
                        if let Some(h) = s.active_project.as_mut() {
                            h.project.system.local_llm.max_tokens = mt;
                            s.sync_json_editor_from_selection();
                            s.mark_project_dirty();
                            s.spawn_save_project();
                        }
                    })
                    .child(
                        text(if mt == 2048 {
                            "2048 (Rec)".to_owned()
                        } else {
                            mt.to_string()
                        })
                        .font(type_::MONO_CAPTION)
                        .color(if active { Color::WHITE } else { t.text }),
                    ),
            );
        }

        let mut ngl_pills = row().flex_wrap().items_center().gap(4.0);
        for (val, label) in [
            ("auto", "Auto"),
            ("all", "All GPU"),
            ("24", "24 Layers"),
            ("0", "CPU Only"),
        ] {
            let active = ngl_val == val;
            ngl_pills = ngl_pills.child(
                el().key(format!("sys-llm-ngl-{val}"))
                    .role("radio")
                    .checked(active)
                    .label(label)
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .px(7.0)
                    .py(3.0)
                    .radius(4.0)
                    .fill(if active { accent } else { t.control_track })
                    .hover_fill(if active { accent } else { t.hover })
                    .on_press(move |s: &mut State| {
                        if let Some(h) = s.active_project.as_mut() {
                            h.project.system.local_llm.gpu_layers = val.to_owned();
                            s.sync_json_editor_from_selection();
                            s.mark_project_dirty();
                            s.spawn_save_project();
                        }
                    })
                    .child(text(label).font(type_::MONO_CAPTION).color(if active {
                        t.knob
                    } else {
                        t.text
                    })),
            );
        }

        form = form
            .child(tip(
                row()
                    .key("sys-llm-ctx-row")
                    .w_full()
                    .flex_wrap()
                    .justify_between()
                    .items_center()
                    .gap(8.0)
                    .child(text("Context Size").w(120.0).font(type_::LABEL).color(t.text))
                    .child(ctx_pills),
                tips,
                "Context window (-c) for llama-server. 8192 is recommended so packaged model prompting guides + user prompt + thinking + JSON output fit comfortably.",
            ))
            .child(tip(
                row()
                    .key("sys-llm-tok-row")
                    .w_full()
                    .flex_wrap()
                    .justify_between()
                    .items_center()
                    .gap(8.0)
                    .child(text("Max Tokens").w(120.0).font(type_::LABEL).color(t.text))
                    .child(tok_pills),
                tips,
                "Maximum tokens generated per expanded prompt. 2048 is recommended for thinking models (Qwen3) and structured video/JSON prompts.",
            ))
            .child(simple_slider_row(
                "sys-llm-temp-slider",
                "Temperature",
                "Sampling temperature for prompt expansion (0.3–0.5 keeps results faithful and creative)",
                temp_val,
                0.0,
                1.5,
                0.1,
                false,
                false,
                !(0.0..=1.5).contains(&temp_val),
                "0.4".to_owned(),
                tips,
                t,
                accent,
                |s: &mut State, v: f32| {
                    let snapped = workspace::round_tenth(v);
                    if let Some(h) = s.active_project.as_mut() {
                        h.project.system.local_llm.temperature = snapped;
                        s.sync_json_editor_from_selection();
                        s.mark_project_dirty();
                        s.spawn_save_project();
                    }
                },
                Option::<fn(&mut State)>::None,
            ))
            .child(tip(
                row()
                    .key("sys-llm-ngl-row")
                    .w_full()
                    .flex_wrap()
                    .justify_between()
                    .items_center()
                    .gap(8.0)
                    .child(text("GPU Layers").w(120.0).font(type_::LABEL).color(t.text))
                    .child(ngl_pills),
                tips,
                "Number of LLM layers offloaded to GPU (-ngl). Use 'All GPU' for fast expansion or '24 Layers'/'Auto' if VRAM is tight.",
            ));
    }

    // --- Vision LLM (Image-to-Text Reference Descriptions) ---
    let mut vision_model_opts: Vec<(String, String, String)> = s
        .effective_cached_models()
        .iter()
        .filter(|m| {
            m.supports_category(ModelCategory::LocalInference)
                && m.supported
                && m.detected_adapter.is_none()
        })
        .map(|m| {
            let sz = cache::format_bytes(m.size_bytes);
            (
                m.repo_id.clone(),
                format!("{} ({sz})", m.repo_id),
                format!("Cached local model ({sz}) for llama-server Vision I2T"),
            )
        })
        .collect();
    if vision_model_opts.is_empty() {
        vision_model_opts.push((
            String::new(),
            "No local vision GGUF models downloaded — install via HF menu".to_owned(),
            "Download a vision-capable GGUF model (e.g. Qwen2.5-VL / Qwen3-VL / Gemma-3 with mmproj) from the Hugging Face menu".to_owned(),
        ));
    }
    let selected_vision_model = s
        .effective_cached_models()
        .iter()
        .find(|m| m.repo_id == sys.vision_llm.model_id);
    let selected_vision_ggufs: Vec<(String, String, String)> = selected_vision_model
        .map(|m| {
            let mut opts = vec![(
                String::new(),
                "Auto-select first GGUF".to_owned(),
                "Automatically pick the first non-mmproj GGUF file in the cached repository"
                    .to_owned(),
            )];
            for f in &m.gguf_files {
                if !f.to_ascii_lowercase().contains("mmproj") {
                    let label = m.format_gguf_option_label(f);
                    opts.push((f.clone(), label, format!("Use quantization file `{f}`")));
                }
            }
            opts
        })
        .unwrap_or_default();

    form = form
        .child(hairline(t.separator))
        .child(section_header_with_help(
            "VISION LLM (IMAGE-TO-TEXT REFERENCES)",
            "local-llm",
            "Open Knowledge Base: Vision I2T Reference Descriptions & Local LLM guide",
            tips,
            t,
            accent,
        ))
        .child(simple_toggle_row(
            "sys-vision-llm-enabled",
            "sys-vision-llm-enabled-knob",
            "Enable Vision LLM (I2T)",
            "Enables local image-to-text analysis via llama-server (--mmproj) to generate model-tailored reference image descriptions",
            sys.vision_llm.enabled,
            tips,
            t,
            accent,
            |s| s.toggle_vision_llm_enabled(),
        ));

    if sys.vision_llm.enabled {
        let current_vision_label = if sys.vision_llm.model_id.is_empty() {
            "Select installed vision GGUF model...".to_owned()
        } else {
            sys.vision_llm.model_id.clone()
        };
        form = form
            .child(simple_toggle_row(
                "sys-vision-auto-queue",
                "sys-vision-auto-queue-knob",
                "Auto-Generate on Queue",
                "When running the queue, automatically generate missing reference image descriptions in Phase 0 before prompt expansion and image/video generation",
                sys.vision_llm.auto_generate_on_queue,
                tips,
                t,
                accent,
                |s| {
                    if let Some(h) = s.active_project.as_mut() {
                        h.project.system.vision_llm.auto_generate_on_queue =
                            !h.project.system.vision_llm.auto_generate_on_queue;
                        s.sync_json_editor_from_selection();
                        s.mark_project_dirty();
                        s.spawn_save_project();
                    }
                },
            ))
            .child(simple_dropdown(
                "sys-vision-llm-model",
                "Vision Model",
                "Installed vision-capable GGUF model (companion *mmproj*.gguf is auto-detected from the HF cache snapshot)",
                current_vision_label,
                vision_model_opts,
                s.open_dropdown.as_deref() == Some("sys-vision-llm-model"),
                tips,
                t,
                accent,
                |s, val| {
                    if let Some(h) = s.active_project.as_mut() {
                        h.project.system.vision_llm.model_id = val;
                        h.project.system.vision_llm.gguf_file = None;
                        s.sync_json_editor_from_selection();
                        s.mark_project_dirty();
                        s.spawn_save_project();
                    }
                },
            ));

        if selected_vision_ggufs.len() > 1 {
            let cur_v_gguf = sys
                .vision_llm
                .gguf_file
                .as_deref()
                .map(|f| {
                    selected_vision_model
                        .map(|m| m.format_gguf_option_label(f))
                        .unwrap_or_else(|| crate::hf::variants::friendly_gguf_label(f))
                })
                .unwrap_or_else(|| "Auto-select first GGUF".to_owned());
            form = form.child(simple_dropdown(
                "sys-vision-llm-gguf",
                "Vision GGUF",
                "Specific GGUF quantization file inside the selected vision model repository",
                cur_v_gguf,
                selected_vision_ggufs,
                s.open_dropdown.as_deref() == Some("sys-vision-llm-gguf"),
                tips,
                t,
                accent,
                |s, val| {
                    if let Some(h) = s.active_project.as_mut() {
                        h.project.system.vision_llm.gguf_file =
                            if val.is_empty() { None } else { Some(val) };
                        s.sync_json_editor_from_selection();
                        s.mark_project_dirty();
                        s.spawn_save_project();
                    }
                },
            ));
        }

        let v_ctx = sys.vision_llm.ctx_size;
        let mut v_ctx_pills = row().gap(4.0).flex_wrap();
        for (val, label) in [(4096u32, "4K"), (8192, "8K (rec)"), (16384, "16K")] {
            let active = v_ctx == val;
            v_ctx_pills = v_ctx_pills.child(
                el().key(format!("sys-vision-ctx-{val}"))
                    .role("radio")
                    .checked(active)
                    .label(format!("Vision context {label}"))
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .px(8.0)
                    .py(3.0)
                    .radius(4.0)
                    .fill(if active { accent } else { t.control_track })
                    .hover_fill(if active { accent } else { t.hover })
                    .on_press(move |s: &mut State| {
                        if let Some(h) = s.active_project.as_mut() {
                            h.project.system.vision_llm.ctx_size = val;
                            s.sync_json_editor_from_selection();
                            s.mark_project_dirty();
                            s.spawn_save_project();
                        }
                    })
                    .child(text(label).font(type_::MONO_CAPTION).color(if active {
                        t.knob
                    } else {
                        t.text
                    })),
            );
        }

        let v_tok = sys.vision_llm.max_tokens;
        let mut v_tok_pills = row().gap(4.0).flex_wrap();
        for (val, label) in [(256u32, "256"), (512, "512 (rec)"), (1024, "1024")] {
            let active = v_tok == val;
            v_tok_pills = v_tok_pills.child(
                el().key(format!("sys-vision-tok-{val}"))
                    .role("radio")
                    .checked(active)
                    .label(format!("Vision max tokens {label}"))
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .px(8.0)
                    .py(3.0)
                    .radius(4.0)
                    .fill(if active { accent } else { t.control_track })
                    .hover_fill(if active { accent } else { t.hover })
                    .on_press(move |s: &mut State| {
                        if let Some(h) = s.active_project.as_mut() {
                            h.project.system.vision_llm.max_tokens = val;
                            s.sync_json_editor_from_selection();
                            s.mark_project_dirty();
                            s.spawn_save_project();
                        }
                    })
                    .child(text(label).font(type_::MONO_CAPTION).color(if active {
                        t.knob
                    } else {
                        t.text
                    })),
            );
        }

        let v_ngl = sys.vision_llm.gpu_layers.trim().to_ascii_lowercase();
        let mut v_ngl_pills = row().gap(4.0).flex_wrap();
        for (val, label) in [
            ("auto", "Auto"),
            ("all", "All GPU"),
            ("24", "24 Layers"),
            ("0", "CPU Only"),
        ] {
            let active = v_ngl == val;
            v_ngl_pills = v_ngl_pills.child(
                el().key(format!("sys-vision-ngl-{val}"))
                    .role("radio")
                    .checked(active)
                    .label(format!("Vision GPU layers {label}"))
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .px(8.0)
                    .py(3.0)
                    .radius(4.0)
                    .fill(if active { accent } else { t.control_track })
                    .hover_fill(if active { accent } else { t.hover })
                    .on_press(move |s: &mut State| {
                        if let Some(h) = s.active_project.as_mut() {
                            h.project.system.vision_llm.gpu_layers = val.to_owned();
                            s.sync_json_editor_from_selection();
                            s.mark_project_dirty();
                            s.spawn_save_project();
                        }
                    })
                    .child(text(label).font(type_::MONO_CAPTION).color(if active {
                        t.knob
                    } else {
                        t.text
                    })),
            );
        }

        let v_temp = sys.vision_llm.temperature;
        form = form
            .child(tip(
                row()
                    .key("sys-vision-ctx-row")
                    .w_full()
                    .flex_wrap()
                    .justify_between()
                    .items_center()
                    .gap(8.0)
                    .child(text("Context Size").w(120.0).font(type_::LABEL).color(t.text))
                    .child(v_ctx_pills),
                tips,
                "Context window (-c) for Vision llama-server. 8192 leaves room for image patches + instructions + description.",
            ))
            .child(tip(
                row()
                    .key("sys-vision-tok-row")
                    .w_full()
                    .flex_wrap()
                    .justify_between()
                    .items_center()
                    .gap(8.0)
                    .child(text("Max Tokens").w(120.0).font(type_::LABEL).color(t.text))
                    .child(v_tok_pills),
                tips,
                "Maximum tokens generated per reference description (512 is ideal for concise 1–3 sentence descriptions).",
            ))
            .child(simple_slider_row(
                "sys-vision-temp-slider",
                "Temperature",
                "Sampling temperature for reference descriptions (0.2–0.4 keeps descriptions faithful to the image)",
                v_temp,
                0.0,
                1.0,
                0.1,
                false,
                false,
                !(0.0..=1.0).contains(&v_temp),
                "0.3".to_owned(),
                tips,
                t,
                accent,
                |s: &mut State, v: f32| {
                    let snapped = workspace::round_tenth(v);
                    if let Some(h) = s.active_project.as_mut() {
                        h.project.system.vision_llm.temperature = snapped;
                        s.sync_json_editor_from_selection();
                        s.mark_project_dirty();
                        s.spawn_save_project();
                    }
                },
                Option::<fn(&mut State)>::None,
            ))
            .child(tip(
                row()
                    .key("sys-vision-ngl-row")
                    .w_full()
                    .flex_wrap()
                    .justify_between()
                    .items_center()
                    .gap(8.0)
                    .child(text("GPU Layers").w(120.0).font(type_::LABEL).color(t.text))
                    .child(v_ngl_pills),
                tips,
                "Number of Vision LLM layers offloaded to GPU (-ngl).",
            ));
    }

    form
}
