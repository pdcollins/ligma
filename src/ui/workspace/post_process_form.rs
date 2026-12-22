//! Dedicated Simple Tuning form for standalone Video Post-Processing work items
//! (`ModelAdapter::VideoPostProcess`).

use std::path::PathBuf;

use rune::tok::{self, Theme, radius, type_};
use rune::{
    Color, Cursor, El, PayloadHoverPhase, ScrollSpec, Tx, col, el, hairline, row, text, text_input,
};

use crate::hf::cache::{self, ModelCategory};
use crate::project::{
    ColorLookPreset, DebandMode, FaceRestoreEngine, FilmGrainPreset, PostProcessAudioMode,
    PostProcessPreset, SharpenMode, TemporalCleanupMode, TileSizeMode, UpscaleEngine,
    UpscaleTargetMode, VfiEngine, VfiRateMode, VideoCodec, VideoPostProcessConfig,
    VideoQualityPreset, WorkInput, sync_video_output_extension,
};
use crate::ui::widgets::{
    secondary_button_tx, section_header_with_help, simple_dropdown, simple_field_row,
    simple_slider_row, simple_toggle_row, tip,
};
use crate::workspace;
use crate::{DragHoverTarget, LigmaDragItem, State};

pub(super) fn simple_post_process_view(s: &State, item_id: &str, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let Some(handle) = &s.active_project else {
        return col();
    };
    let Some(item) = handle.project.work_items.iter().find(|w| w.id == item_id) else {
        return col();
    };

    let pp = &item.tuning.post_process;
    let id_base = item.id.clone();
    let eff_models = s.effective_cached_models();

    let mut form = col()
        .key("simple-post-process-config")
        .grow(1.0)
        .w_full()
        .min_h(0.0)
        .scroll(ScrollSpec::default())
        .padding(12.0)
        .gap(10.0)
        .child(section_header_with_help(
            "VIDEO POST-PROCESSING (POST)".to_owned(),
            "post-process",
            "Open Knowledge Base: Video Post-Processing guide (upscaling, RIFE interpolation, face restoration, deflicker, film grain, encoding)",
            tips,
            t,
            accent,
        ));

    // Preset selector + compact live recipe summary banner
    let preset_opts: Vec<(String, String, String)> = PostProcessPreset::ALL_RECIPES
        .iter()
        .map(|p| {
            (
                p.id().to_owned(),
                p.label().to_owned(),
                p.tooltip().to_owned(),
            )
        })
        .collect();
    let id_preset = id_base.clone();
    form = form.child(simple_dropdown(
        "pp-preset",
        "Recipe Preset",
        "Apply a curated post-processing recipe for realistic video, anime/2D animation, slow-motion, diffusion VSR, or zero-download FFmpeg polish",
        pp.preset.label().to_owned(),
        preset_opts,
        s.open_dropdown.as_deref() == Some("pp-preset"),
        tips,
        t,
        accent,
        move |s, val| {
            let preset = PostProcessPreset::from_id(&val);
            let next_pp = VideoPostProcessConfig::from_preset(preset);
            let next_codec = next_pp.encoding.codec;
            s.mutate_work_item_autosave(&id_preset, |wi| {
                wi.tuning.post_process = next_pp;
                wi.output_path = sync_video_output_extension(&wi.output_path, next_codec);
            });
            s.sync_simple_edits_from_selection();
        },
    ));

    // Live recipe summary card
    let summary_text = format!(
        "{} · {} · {}",
        pp.compact_summary(),
        pp.encoding.codec.short_label(),
        pp.encoding.audio_mode.label()
    );
    form = form.child(
        row()
            .key("pp-summary-banner")
            .w_full()
            .px(10.0)
            .py(6.0)
            .radius(radius::SM)
            .fill(accent.alpha(0.10))
            .border(1.0, accent.alpha(0.32))
            .items_center()
            .justify_between()
            .gap(8.0)
            .child(text("Pipeline").font(type_::MONO_CAPTION).color(accent))
            .child(
                text(summary_text)
                    .shrink()
                    .min_w(0.0)
                    .font(type_::MONO_CAPTION)
                    .color(t.text)
                    .truncate(),
            ),
    );

    // Output Path (auto-synced with codec extension)
    form = form.child(simple_field_row(
        "wi-output-path",
        "Output Path",
        "Project-relative path where the post-processed video will be saved (extension syncs automatically when switching codecs)",
        &s.simple_tuning.output_path,
        "outputs/post-process-1.mp4",
        tips,
        t,
        |s| &mut s.simple_tuning.output_path,
    ));

    // Input Video section (prominent at the top so users immediately attach a video!)
    form = form.child(input_video_card(s, handle, item, tips, t, accent));

    // =========================================================================
    // STAGE 1: SPATIAL UPSCALING
    // =========================================================================
    let up_status = if pp.upscale.enabled {
        let tgt = match pp.upscale.target_mode {
            UpscaleTargetMode::ScaleFactor => format!("{:.1}×", pp.upscale.scale_factor),
            UpscaleTargetMode::TargetResolution => format!("{}p", pp.upscale.target_height),
        };
        format!("ON · {tgt} {}", pp.upscale.engine.short_label())
    } else {
        "OFF".to_owned()
    };
    let mut up_body = col().w_full().gap(8.0);
    let id_up_en = id_base.clone();
    up_body = up_body.child(simple_toggle_row(
        "pp-upscale-enable",
        "pp-upscale-enable-knob",
        "Enable Upscaling",
        "Upscale video resolution using neural Spandrel SR, Phase 2 Diffusion VSR (SeedVR2 / FlashVSR), or classical FFmpeg scalers",
        pp.upscale.enabled,
        tips,
        t,
        accent,
        move |s| {
            s.mutate_work_item_autosave(&id_up_en, |wi| {
                wi.tuning.post_process.upscale.enabled = !wi.tuning.post_process.upscale.enabled;
                wi.tuning.post_process.preset = PostProcessPreset::Custom;
            });
        },
    ));

    if pp.upscale.enabled {
        let engine_opts: Vec<(String, String, String)> = UpscaleEngine::ALL
            .iter()
            .map(|e| {
                (
                    e.id().to_owned(),
                    e.label().to_owned(),
                    e.tooltip().to_owned(),
                )
            })
            .collect();
        let id_eng = id_base.clone();
        up_body = up_body.child(simple_dropdown(
            "pp-upscale-engine",
            "Upscaler Model",
            "Choose a realistic, anime/2D, Phase 2 Diffusion VSR (SeedVR2 / FlashVSR), custom Spandrel, or classical FFmpeg upscaler",
            pp.upscale.engine.label().to_owned(),
            engine_opts,
            s.open_dropdown.as_deref() == Some("pp-upscale-engine"),
            tips,
            t,
            accent,
            move |s, val| {
                let eng = UpscaleEngine::from_id(&val);
                s.mutate_work_item_autosave(&id_eng, |wi| {
                    wi.tuning.post_process.upscale.engine = eng;
                    wi.tuning.post_process.preset = PostProcessPreset::Custom;
                });
            },
        ));

        // Custom Spandrel model picker or Diffusion VSR repo override
        if pp.upscale.engine == UpscaleEngine::CustomSpandrel
            || pp.upscale.engine.is_diffusion_vsr()
        {
            let cached_pp: Vec<(String, String, String)> = eff_models
                .iter()
                .filter(|m| m.category == ModelCategory::PostProcessing)
                .map(|m| {
                    (
                        m.repo_id.clone(),
                        format!("{} ({})", m.repo_id, cache::format_bytes(m.size_bytes)),
                        format!("Use cached post-processing repo `{}`", m.repo_id),
                    )
                })
                .collect();
            if !cached_pp.is_empty() {
                let mut opts = vec![(
                    String::new(),
                    if pp.upscale.engine.is_diffusion_vsr() {
                        format!(
                            "Default ({})",
                            pp.upscale.engine.default_hf_repo().unwrap_or("auto")
                        )
                    } else {
                        "Select cached model...".to_owned()
                    },
                    "Use default repo or enter a custom repo ID / local weight path below"
                        .to_owned(),
                )];
                opts.extend(cached_pp);
                let cur_lbl = pp
                    .upscale
                    .custom_model_repo
                    .clone()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| opts[0].1.clone());
                let id_cust = id_base.clone();
                up_body = up_body.child(simple_dropdown(
                    "pp-upscale-custom-dd",
                    "Cached Weight",
                    "Pick a downloaded Hugging Face Post-Processing checkpoint",
                    cur_lbl,
                    opts,
                    s.open_dropdown.as_deref() == Some("pp-upscale-custom-dd"),
                    tips,
                    t,
                    accent,
                    move |s, val| {
                        s.mutate_work_item_autosave(&id_cust, |wi| {
                            wi.tuning.post_process.upscale.custom_model_repo =
                                (!val.trim().is_empty()).then_some(val);
                            wi.tuning.post_process.preset = PostProcessPreset::Custom;
                        });
                        s.sync_simple_edits_from_selection();
                    },
                ));
            }
            up_body = up_body.child(simple_field_row(
                "pp-custom-model-repo",
                "Repo / File",
                "Hugging Face repo ID (e.g. Kim2091/UltraSharp) or project-relative .safetensors/.pth weight path",
                &s.simple_tuning.pp_custom_model_repo,
                pp.upscale
                    .engine
                    .default_hf_repo()
                    .unwrap_or("org/upscaler-repo or assets/model.safetensors"),
                tips,
                t,
                |s| &mut s.simple_tuning.pp_custom_model_repo,
            ));
        }

        // Target Mode pills (Scale Factor vs Resolution Preset)
        let id_tm_scale = id_base.clone();
        let id_tm_res = id_base.clone();
        up_body = up_body.child(pill_row(
            "Target Mode",
            "Choose relative scale multiplier (e.g. 2×) or a standard target resolution height (e.g. 1080p, 4K) preserving aspect ratio",
            vec![
                pill_button(
                    "pp-tm-scale",
                    "Scale Factor",
                    pp.upscale.target_mode == UpscaleTargetMode::ScaleFactor,
                    "Scale video width & height by a relative factor (1.5×, 2×, 3×, 4×)",
                    tips,
                    t,
                    accent,
                    move |s| {
                        s.mutate_work_item_autosave(&id_tm_scale, |wi| {
                            wi.tuning.post_process.upscale.target_mode =
                                UpscaleTargetMode::ScaleFactor;
                            wi.tuning.post_process.preset = PostProcessPreset::Custom;
                        });
                    },
                ),
                pill_button(
                    "pp-tm-res",
                    "Target Resolution",
                    pp.upscale.target_mode == UpscaleTargetMode::TargetResolution,
                    "Scale to a standard vertical resolution (720p, 1080p, 1440p, 4K) preserving aspect ratio",
                    tips,
                    t,
                    accent,
                    move |s| {
                        s.mutate_work_item_autosave(&id_tm_res, |wi| {
                            wi.tuning.post_process.upscale.target_mode =
                                UpscaleTargetMode::TargetResolution;
                            wi.tuning.post_process.preset = PostProcessPreset::Custom;
                        });
                    },
                ),
            ],
            tips,
            t,
        ));

        match pp.upscale.target_mode {
            UpscaleTargetMode::ScaleFactor => {
                let mut pills = Vec::new();
                for (lbl, val) in [("1.5×", 1.5f32), ("2×", 2.0), ("3×", 3.0), ("4×", 4.0)] {
                    let id_sc = id_base.clone();
                    let sel = (pp.upscale.scale_factor - val).abs() < 0.05;
                    pills.push(pill_button(
                        format!("pp-scale-{lbl}"),
                        lbl,
                        sel,
                        format!("Scale output dimensions by {lbl} (even H.264-aligned pixels)"),
                        tips,
                        t,
                        accent,
                        move |s| {
                            s.mutate_work_item_autosave(&id_sc, |wi| {
                                wi.tuning.post_process.upscale.scale_factor = val;
                                wi.tuning.post_process.preset = PostProcessPreset::Custom;
                            });
                        },
                    ));
                }
                up_body = up_body.child(pill_row(
                    "Scale Factor",
                    "Multiplier relative to input video dimensions",
                    pills,
                    tips,
                    t,
                ));
            }
            UpscaleTargetMode::TargetResolution => {
                let mut pills = Vec::new();
                for (lbl, h) in [
                    ("720p", 720u32),
                    ("1080p", 1080),
                    ("1440p (2K)", 1440),
                    ("2160p (4K)", 2160),
                ] {
                    let id_h = id_base.clone();
                    let sel = pp.upscale.target_height == h;
                    pills.push(pill_button(
                        format!("pp-res-{h}"),
                        lbl,
                        sel,
                        format!("Target short/standard resolution {lbl} preserving original aspect ratio"),
                        tips,
                        t,
                        accent,
                        move |s| {
                            s.mutate_work_item_autosave(&id_h, |wi| {
                                wi.tuning.post_process.upscale.target_height = h;
                                wi.tuning.post_process.preset = PostProcessPreset::Custom;
                            });
                        },
                    ));
                }
                up_body = up_body.child(pill_row(
                    "Resolution",
                    "Target resolution preset (aspect ratio preserved; supersamples cleanly down if neural model outputs higher)",
                    pills,
                    tips,
                    t,
                ));
            }
        }

        if !pp.upscale.engine.is_classical() {
            let cur_blend = pp.upscale.detail_blend;
            let id_bl_set = id_base.clone();
            let id_bl_def = id_base.clone();
            up_body = up_body.child(simple_slider_row(
                "pp-detail-blend",
                "Detail Blend",
                "Mix between neural upscaler (1.00) and smooth Lanczos reference (0.00). 0.80–0.90 tames over-sharpened skin textures.",
                cur_blend,
                0.0,
                1.0,
                0.05,
                false,
                (cur_blend - 1.0).abs() < 0.005,
                !(0.0..=1.0).contains(&cur_blend),
                "1.00".to_owned(),
                tips,
                t,
                accent,
                move |s, v| {
                    let snapped = ((v * 20.0).round() / 20.0).clamp(0.0, 1.0);
                    s.mutate_work_item_autosave(&id_bl_set, |wi| {
                        wi.tuning.post_process.upscale.detail_blend = snapped;
                        wi.tuning.post_process.preset = PostProcessPreset::Custom;
                    });
                },
                Some(move |s: &mut State| {
                    s.mutate_work_item_autosave(&id_bl_def, |wi| {
                        wi.tuning.post_process.upscale.detail_blend = 1.0;
                    });
                }),
            ));
        }

        if pp.upscale.engine.is_spandrel() {
            let mut tile_pills = Vec::new();
            for mode in TileSizeMode::ALL {
                let id_t = id_base.clone();
                tile_pills.push(pill_button(
                    format!("pp-tile-{}", mode.label()),
                    mode.label(),
                    pp.upscale.tile_size == mode,
                    "Cosine-blended tile size for VRAM-safe 1080p/4K neural upscaling (Auto adapts to your GPU)",
                    tips,
                    t,
                    accent,
                    move |s| {
                        s.mutate_work_item_autosave(&id_t, |wi| {
                            wi.tuning.post_process.upscale.tile_size = mode;
                            wi.tuning.post_process.preset = PostProcessPreset::Custom;
                        });
                    },
                ));
            }
            up_body = up_body.child(pill_row(
                "Tile Size",
                "Split large frames into overlapping tiles to avoid GPU OOM on 8–16 GB cards",
                tile_pills,
                tips,
                t,
            ));

            let id_fp16 = id_base.clone();
            up_body = up_body.child(simple_toggle_row(
                "pp-half-precision",
                "pp-half-precision-knob",
                "Half Precision (FP16)",
                "Run neural upscaler in FP16/BF16 when supported for ~2× faster speed and half the VRAM (automatically falls back to FP32 if needed)",
                pp.upscale.half_precision,
                tips,
                t,
                accent,
                move |s| {
                    s.mutate_work_item_autosave(&id_fp16, |wi| {
                        wi.tuning.post_process.upscale.half_precision =
                            !wi.tuning.post_process.upscale.half_precision;
                        wi.tuning.post_process.preset = PostProcessPreset::Custom;
                    });
                },
            ));
        }

        if pp.upscale.engine.is_diffusion_vsr() {
            let mut chunk_pills = Vec::new();
            for ch in [9u32, 13, 17, 21, 33] {
                let id_ch = id_base.clone();
                chunk_pills.push(pill_button(
                    format!("pp-vsr-chunk-{ch}"),
                    format!("{ch}f"),
                    pp.upscale.diffusion_chunk_frames == ch,
                    format!("Process {ch} frames per temporal 4n+1 diffusion chunk (smaller uses less VRAM)"),
                    tips,
                    t,
                    accent,
                    move |s| {
                        s.mutate_work_item_autosave(&id_ch, |wi| {
                            wi.tuning.post_process.upscale.diffusion_chunk_frames = ch;
                            wi.tuning.post_process.preset = PostProcessPreset::Custom;
                        });
                    },
                ));
            }
            up_body = up_body.child(pill_row(
                "Chunk Frames",
                "Temporal 4n+1 window size for SeedVR2 / FlashVSR diffusion upscaling (lower = less VRAM)",
                chunk_pills,
                tips,
                t,
            ));

            let mut step_pills = Vec::new();
            for st in [1u32, 2, 4] {
                let id_st = id_base.clone();
                step_pills.push(pill_button(
                    format!("pp-vsr-steps-{st}"),
                    format!("{st} step{}", if st == 1 { "" } else { "s" }),
                    pp.upscale.diffusion_steps == st,
                    "One-step diffusion is default for SeedVR2 & FlashVSR; 2–4 steps add extra detail on hero shots",
                    tips,
                    t,
                    accent,
                    move |s| {
                        s.mutate_work_item_autosave(&id_st, |wi| {
                            wi.tuning.post_process.upscale.diffusion_steps = st;
                            wi.tuning.post_process.preset = PostProcessPreset::Custom;
                        });
                    },
                ));
            }
            up_body = up_body.child(pill_row(
                "VSR Steps",
                "Diffusion restoration steps (1 step is native for SeedVR2 / FlashVSR)",
                step_pills,
                tips,
                t,
            ));
        }
    }

    form = form.child(collapsible_stage_card(
        s,
        "upscale",
        "SPATIAL UPSCALING",
        up_status,
        pp.upscale.enabled,
        up_body,
        tips,
        t,
        accent,
    ));

    // =========================================================================
    // STAGE 2: FRAME INTERPOLATION & SPEED
    // =========================================================================
    let vfi_active = pp.interpolation.engine != VfiEngine::Off
        || (pp.interpolation.speed_factor - 1.0).abs() > 0.02;
    let vfi_status = if pp.interpolation.engine != VfiEngine::Off {
        let rate = match pp.interpolation.rate_mode {
            VfiRateMode::Multiplier => format!("{}×", pp.interpolation.multiplier),
            VfiRateMode::TargetFps => format!("{}fps", pp.interpolation.target_fps),
        };
        if (pp.interpolation.speed_factor - 1.0).abs() > 0.02 {
            format!(
                "ON · {rate} {} · {:.2}× spd",
                pp.interpolation.engine.short_label(),
                pp.interpolation.speed_factor
            )
        } else {
            format!("ON · {rate} {}", pp.interpolation.engine.short_label())
        }
    } else if (pp.interpolation.speed_factor - 1.0).abs() > 0.02 {
        format!("SPEED · {:.2}×", pp.interpolation.speed_factor)
    } else {
        "OFF".to_owned()
    };

    let mut vfi_body = col().w_full().gap(8.0);
    let vfi_opts: Vec<(String, String, String)> = VfiEngine::ALL
        .iter()
        .map(|e| {
            (
                e.id().to_owned(),
                e.label().to_owned(),
                e.tooltip().to_owned(),
            )
        })
        .collect();
    let id_vfi = id_base.clone();
    vfi_body = vfi_body.child(simple_dropdown(
        "pp-vfi-engine",
        "Interpolation",
        "Choose neural RIFE v4.x frame interpolation or zero-download FFmpeg optical flow / blending",
        pp.interpolation.engine.label().to_owned(),
        vfi_opts,
        s.open_dropdown.as_deref() == Some("pp-vfi-engine"),
        tips,
        t,
        accent,
        move |s, val| {
            let eng = VfiEngine::from_id(&val);
            s.mutate_work_item_autosave(&id_vfi, |wi| {
                wi.tuning.post_process.interpolation.engine = eng;
                wi.tuning.post_process.preset = PostProcessPreset::Custom;
            });
        },
    ));

    if pp.interpolation.engine != VfiEngine::Off {
        let id_rm_fps = id_base.clone();
        let id_rm_mult = id_base.clone();
        vfi_body = vfi_body.child(pill_row(
            "Rate Mode",
            "Target an exact output FPS (arbitrary timestep) or multiply source frame count (2×/3×/4×)",
            vec![
                pill_button(
                    "pp-vfi-mode-fps",
                    "Target FPS",
                    pp.interpolation.rate_mode == VfiRateMode::TargetFps,
                    "Interpolate smoothly to exact target FPS (e.g. 16fps -> 24/30/60fps)",
                    tips,
                    t,
                    accent,
                    move |s| {
                        s.mutate_work_item_autosave(&id_rm_fps, |wi| {
                            wi.tuning.post_process.interpolation.rate_mode = VfiRateMode::TargetFps;
                            wi.tuning.post_process.preset = PostProcessPreset::Custom;
                        });
                    },
                ),
                pill_button(
                    "pp-vfi-mode-mult",
                    "Multiplier",
                    pp.interpolation.rate_mode == VfiRateMode::Multiplier,
                    "Multiply frame count by 2×, 3×, or 4× (ideal for slow-motion)",
                    tips,
                    t,
                    accent,
                    move |s| {
                        s.mutate_work_item_autosave(&id_rm_mult, |wi| {
                            wi.tuning.post_process.interpolation.rate_mode =
                                VfiRateMode::Multiplier;
                            wi.tuning.post_process.preset = PostProcessPreset::Custom;
                        });
                    },
                ),
            ],
            tips,
            t,
        ));

        match pp.interpolation.rate_mode {
            VfiRateMode::TargetFps => {
                let mut fps_pills = Vec::new();
                for fps in [24u32, 30, 48, 60, 120] {
                    let id_f = id_base.clone();
                    fps_pills.push(pill_button(
                        format!("pp-vfi-fps-{fps}"),
                        format!("{fps} fps"),
                        pp.interpolation.target_fps == fps,
                        format!("Interpolate output stream to {fps} fps"),
                        tips,
                        t,
                        accent,
                        move |s| {
                            s.mutate_work_item_autosave(&id_f, |wi| {
                                wi.tuning.post_process.interpolation.target_fps = fps;
                                wi.tuning.post_process.preset = PostProcessPreset::Custom;
                            });
                        },
                    ));
                }
                vfi_body = vfi_body.child(pill_row(
                    "Target FPS",
                    "Output frames per second",
                    fps_pills,
                    tips,
                    t,
                ));
            }
            VfiRateMode::Multiplier => {
                let mut mult_pills = Vec::new();
                for mult in [2u32, 3, 4] {
                    let id_m = id_base.clone();
                    mult_pills.push(pill_button(
                        format!("pp-vfi-mult-{mult}"),
                        format!("{mult}×"),
                        pp.interpolation.multiplier == mult,
                        format!("Generate {mult}× frames from input clip"),
                        tips,
                        t,
                        accent,
                        move |s| {
                            s.mutate_work_item_autosave(&id_m, |wi| {
                                wi.tuning.post_process.interpolation.multiplier = mult;
                                wi.tuning.post_process.preset = PostProcessPreset::Custom;
                            });
                        },
                    ));
                }
                vfi_body = vfi_body.child(pill_row(
                    "Multiplier",
                    "Frame count multiplier",
                    mult_pills,
                    tips,
                    t,
                ));
            }
        }

        if pp.interpolation.engine.is_rife() {
            let cur_sc = pp.interpolation.scene_cut_threshold;
            let id_sc_set = id_base.clone();
            let id_sc_def = id_base.clone();
            vfi_body = vfi_body.child(simple_slider_row(
                "pp-vfi-scenecut",
                "Scene-Cut Guard",
                "Skips morphing across hard cuts when frame change exceeds threshold (0.00 = off, 0.30 = balanced)",
                cur_sc,
                0.0,
                0.8,
                0.05,
                false,
                (cur_sc - 0.30).abs() < 0.005,
                !(0.0..=1.0).contains(&cur_sc),
                "0.30".to_owned(),
                tips,
                t,
                accent,
                move |s, v| {
                    let snapped = ((v * 20.0).round() / 20.0).clamp(0.0, 0.8);
                    s.mutate_work_item_autosave(&id_sc_set, |wi| {
                        wi.tuning.post_process.interpolation.scene_cut_threshold = snapped;
                        wi.tuning.post_process.preset = PostProcessPreset::Custom;
                    });
                },
                Some(move |s: &mut State| {
                    s.mutate_work_item_autosave(&id_sc_def, |wi| {
                        wi.tuning.post_process.interpolation.scene_cut_threshold = 0.30;
                    });
                }),
            ));

            let id_ad = id_base.clone();
            vfi_body = vfi_body.child(simple_toggle_row(
                "pp-vfi-anime-dedup",
                "pp-vfi-anime-dedup-knob",
                "Anime Duplicate Dedup",
                "Detects repeated static frames ('animated on twos/threes') and interpolates cleanly between unique drawings",
                pp.interpolation.anime_dedup,
                tips,
                t,
                accent,
                move |s| {
                    s.mutate_work_item_autosave(&id_ad, |wi| {
                        wi.tuning.post_process.interpolation.anime_dedup =
                            !wi.tuning.post_process.interpolation.anime_dedup;
                        wi.tuning.post_process.preset = PostProcessPreset::Custom;
                    });
                },
            ));

            let id_ens = id_base.clone();
            vfi_body = vfi_body.child(simple_toggle_row(
                "pp-vfi-ensemble",
                "pp-vfi-ensemble-knob",
                "Ensemble / TTA Mode",
                "Runs bidirectional optical-flow averaging for higher quality on tricky fast motion (~2× RIFE time)",
                pp.interpolation.ensemble,
                tips,
                t,
                accent,
                move |s| {
                    s.mutate_work_item_autosave(&id_ens, |wi| {
                        wi.tuning.post_process.interpolation.ensemble =
                            !wi.tuning.post_process.interpolation.ensemble;
                        wi.tuning.post_process.preset = PostProcessPreset::Custom;
                    });
                },
            ));
        }
    }

    // Speed / Slow-motion control (works standalone or paired with RIFE)
    let mut speed_pills = Vec::new();
    for (lbl, spd) in [
        ("0.25×", 0.25f32),
        ("0.5×", 0.5),
        ("0.75×", 0.75),
        ("1.0×", 1.0),
        ("1.5×", 1.5),
        ("2.0×", 2.0),
    ] {
        let id_sp = id_base.clone();
        speed_pills.push(pill_button(
            format!("pp-speed-{lbl}"),
            lbl,
            (pp.interpolation.speed_factor - spd).abs() < 0.02,
            format!("Set playback speed to {lbl} (pair 0.5× with 2× RIFE for smooth slow-motion)"),
            tips,
            t,
            accent,
            move |s| {
                s.mutate_work_item_autosave(&id_sp, |wi| {
                    wi.tuning.post_process.interpolation.speed_factor = spd;
                    wi.tuning.post_process.preset = PostProcessPreset::Custom;
                });
            },
        ));
    }
    vfi_body = vfi_body.child(pill_row(
        "Playback Speed",
        "Slow-motion (<1.0×) or time-lapse (>1.0×); audio is pitch-preserved via atempo when Keep Audio is active",
        speed_pills,
        tips,
        t,
    ));

    form = form.child(collapsible_stage_card(
        s,
        "vfi",
        "FRAME INTERPOLATION & SPEED",
        vfi_status,
        vfi_active,
        vfi_body,
        tips,
        t,
        accent,
    ));

    // =========================================================================
    // STAGE 3: FACE RESTORATION
    // =========================================================================
    let face_on = pp.face_restore.engine != FaceRestoreEngine::Off;
    let face_status = if face_on {
        format!(
            "ON · {} ({:.0}%)",
            match pp.face_restore.engine {
                FaceRestoreEngine::CodeFormer => "CodeFormer",
                FaceRestoreEngine::GfpganV14 => "GFPGAN",
                FaceRestoreEngine::Off => "",
            },
            pp.face_restore.blend_strength * 100.0
        )
    } else {
        "OFF".to_owned()
    };
    let mut face_body = col().w_full().gap(8.0);
    let face_opts: Vec<(String, String, String)> = FaceRestoreEngine::ALL
        .iter()
        .map(|e| {
            (
                e.id().to_owned(),
                e.label().to_owned(),
                e.tooltip().to_owned(),
            )
        })
        .collect();
    let id_face = id_base.clone();
    face_body = face_body.child(simple_dropdown(
        "pp-face-engine",
        "Face Restorer",
        "Restore soft or warped faces in realistic video using Spandrel CodeFormer / GFPGAN + OpenCV YuNet 5-point alignment",
        pp.face_restore.engine.label().to_owned(),
        face_opts,
        s.open_dropdown.as_deref() == Some("pp-face-engine"),
        tips,
        t,
        accent,
        move |s, val| {
            let eng = FaceRestoreEngine::from_id(&val);
            s.mutate_work_item_autosave(&id_face, |wi| {
                wi.tuning.post_process.face_restore.engine = eng;
                wi.tuning.post_process.preset = PostProcessPreset::Custom;
            });
        },
    ));

    if face_on {
        if pp.face_restore.engine == FaceRestoreEngine::CodeFormer {
            let cur_fid = pp.face_restore.fidelity;
            let id_fid_set = id_base.clone();
            let id_fid_def = id_base.clone();
            face_body = face_body.child(simple_slider_row(
                "pp-face-fidelity",
                "Fidelity (w)",
                "CodeFormer balance: 1.00 = strictly preserve source identity, 0.00 = maximum detail reconstruction (0.70–0.85 recommended for video)",
                cur_fid,
                0.0,
                1.0,
                0.05,
                false,
                (cur_fid - 0.75).abs() < 0.005,
                !(0.0..=1.0).contains(&cur_fid),
                "0.75".to_owned(),
                tips,
                t,
                accent,
                move |s, v| {
                    let snapped = ((v * 20.0).round() / 20.0).clamp(0.0, 1.0);
                    s.mutate_work_item_autosave(&id_fid_set, |wi| {
                        wi.tuning.post_process.face_restore.fidelity = snapped;
                        wi.tuning.post_process.preset = PostProcessPreset::Custom;
                    });
                },
                Some(move |s: &mut State| {
                    s.mutate_work_item_autosave(&id_fid_def, |wi| {
                        wi.tuning.post_process.face_restore.fidelity = 0.75;
                    });
                }),
            ));
        }

        let cur_fb = pp.face_restore.blend_strength;
        let id_fb_set = id_base.clone();
        let id_fb_def = id_base.clone();
        face_body = face_body.child(simple_slider_row(
            "pp-face-blend",
            "Blend Strength",
            "Feathered elliptical alpha blend of restored face back into frame (0.70–0.85 preserves natural skin lighting)",
            cur_fb,
            0.1,
            1.0,
            0.05,
            false,
            (cur_fb - 0.80).abs() < 0.005,
            !(0.0..=1.0).contains(&cur_fb),
            "0.80".to_owned(),
            tips,
            t,
            accent,
            move |s, v| {
                let snapped = ((v * 20.0).round() / 20.0).clamp(0.1, 1.0);
                s.mutate_work_item_autosave(&id_fb_set, |wi| {
                    wi.tuning.post_process.face_restore.blend_strength = snapped;
                    wi.tuning.post_process.preset = PostProcessPreset::Custom;
                });
            },
            Some(move |s: &mut State| {
                s.mutate_work_item_autosave(&id_fb_def, |wi| {
                    wi.tuning.post_process.face_restore.blend_strength = 0.80;
                });
            }),
        ));

        let id_ts = id_base.clone();
        face_body = face_body.child(simple_toggle_row(
            "pp-face-temporal",
            "pp-face-temporal-knob",
            "Temporal Landmark Smooth",
            "Applies exponential moving average (EMA) across frames to prevent restored face bounding-box jitter",
            pp.face_restore.temporal_smoothing,
            tips,
            t,
            accent,
            move |s| {
                s.mutate_work_item_autosave(&id_ts, |wi| {
                    wi.tuning.post_process.face_restore.temporal_smoothing =
                        !wi.tuning.post_process.face_restore.temporal_smoothing;
                    wi.tuning.post_process.preset = PostProcessPreset::Custom;
                });
            },
        ));

        let mut min_pills = Vec::new();
        for px in [16u32, 32, 48, 64] {
            let id_px = id_base.clone();
            min_pills.push(pill_button(
                format!("pp-face-min-{px}"),
                format!("{px} px"),
                pp.face_restore.min_face_px == px,
                format!("Ignore detected faces smaller than {px}×{px} pixels"),
                tips,
                t,
                accent,
                move |s| {
                    s.mutate_work_item_autosave(&id_px, |wi| {
                        wi.tuning.post_process.face_restore.min_face_px = px;
                        wi.tuning.post_process.preset = PostProcessPreset::Custom;
                    });
                },
            ));
        }
        face_body = face_body.child(pill_row(
            "Min Face Size",
            "Skip tiny background crowd faces to prevent flicker",
            min_pills,
            tips,
            t,
        ));
    }

    form = form.child(collapsible_stage_card(
        s,
        "face",
        "FACE RESTORATION",
        face_status,
        face_on,
        face_body,
        tips,
        t,
        accent,
    ));

    // =========================================================================
    // STAGE 4: TEMPORAL CLEANUP & STABILIZATION
    // =========================================================================
    let clean_on =
        pp.temporal_cleanup.mode != TemporalCleanupMode::Off || pp.temporal_cleanup.stabilize;
    let clean_status = match (
        pp.temporal_cleanup.mode != TemporalCleanupMode::Off,
        pp.temporal_cleanup.stabilize,
    ) {
        (true, true) => format!("ON · {} + Stabilize", pp.temporal_cleanup.mode.label()),
        (true, false) => format!("ON · {}", pp.temporal_cleanup.mode.label()),
        (false, true) => "ON · Stabilize".to_owned(),
        (false, false) => "OFF".to_owned(),
    };
    let mut clean_body = col().w_full().gap(8.0);
    let clean_opts: Vec<(String, String, String)> = TemporalCleanupMode::ALL
        .iter()
        .map(|m| {
            (
                m.id().to_owned(),
                m.label().to_owned(),
                m.tooltip().to_owned(),
            )
        })
        .collect();
    let id_cl = id_base.clone();
    clean_body = clean_body.child(simple_dropdown(
        "pp-clean-mode",
        "Deflicker / Denoise",
        "Pre-upscale temporal flicker & diffusion noise reduction (runs at native resolution)",
        pp.temporal_cleanup.mode.label().to_owned(),
        clean_opts,
        s.open_dropdown.as_deref() == Some("pp-clean-mode"),
        tips,
        t,
        accent,
        move |s, val| {
            let m = TemporalCleanupMode::from_id(&val);
            s.mutate_work_item_autosave(&id_cl, |wi| {
                wi.tuning.post_process.temporal_cleanup.mode = m;
                wi.tuning.post_process.preset = PostProcessPreset::Custom;
            });
        },
    ));
    if pp.temporal_cleanup.mode != TemporalCleanupMode::Off {
        let cur_cs = pp.temporal_cleanup.strength;
        let id_cs_set = id_base.clone();
        let id_cs_def = id_base.clone();
        clean_body = clean_body.child(simple_slider_row(
            "pp-clean-strength",
            "Cleanup Strength",
            "Intensity of temporal deflicker / denoising (0.3–0.5 preserves fine motion detail)",
            cur_cs,
            0.05,
            1.0,
            0.05,
            false,
            (cur_cs - 0.50).abs() < 0.005,
            !(0.0..=1.0).contains(&cur_cs),
            "0.50".to_owned(),
            tips,
            t,
            accent,
            move |s, v| {
                let snapped = ((v * 20.0).round() / 20.0).clamp(0.05, 1.0);
                s.mutate_work_item_autosave(&id_cs_set, |wi| {
                    wi.tuning.post_process.temporal_cleanup.strength = snapped;
                    wi.tuning.post_process.preset = PostProcessPreset::Custom;
                });
            },
            Some(move |s: &mut State| {
                s.mutate_work_item_autosave(&id_cs_def, |wi| {
                    wi.tuning.post_process.temporal_cleanup.strength = 0.50;
                });
            }),
        ));
    }

    let id_stab = id_base.clone();
    clean_body = clean_body.child(simple_toggle_row(
        "pp-stabilize",
        "pp-stabilize-knob",
        "Camera Stabilization",
        "Smooths micro-jitter on locked-off or panning AI video shots using OpenCV optical-flow trajectory smoothing + edge crop-zoom",
        pp.temporal_cleanup.stabilize,
        tips,
        t,
        accent,
        move |s| {
            s.mutate_work_item_autosave(&id_stab, |wi| {
                wi.tuning.post_process.temporal_cleanup.stabilize =
                    !wi.tuning.post_process.temporal_cleanup.stabilize;
                wi.tuning.post_process.preset = PostProcessPreset::Custom;
            });
        },
    ));
    if pp.temporal_cleanup.stabilize {
        let cur_st = pp.temporal_cleanup.stabilize_smoothing;
        let id_st_set = id_base.clone();
        let id_st_def = id_base.clone();
        clean_body = clean_body.child(simple_slider_row(
            "pp-stab-smooth",
            "Stabilize Smooth",
            "Higher values lock camera more firmly (with slightly more edge zoom to hide borders)",
            cur_st,
            0.1,
            1.0,
            0.05,
            false,
            (cur_st - 0.50).abs() < 0.005,
            !(0.0..=1.0).contains(&cur_st),
            "0.50".to_owned(),
            tips,
            t,
            accent,
            move |s, v| {
                let snapped = ((v * 20.0).round() / 20.0).clamp(0.1, 1.0);
                s.mutate_work_item_autosave(&id_st_set, |wi| {
                    wi.tuning.post_process.temporal_cleanup.stabilize_smoothing = snapped;
                    wi.tuning.post_process.preset = PostProcessPreset::Custom;
                });
            },
            Some(move |s: &mut State| {
                s.mutate_work_item_autosave(&id_st_def, |wi| {
                    wi.tuning.post_process.temporal_cleanup.stabilize_smoothing = 0.50;
                });
            }),
        ));
    }

    form = form.child(collapsible_stage_card(
        s,
        "cleanup",
        "TEMPORAL CLEANUP & STABILIZATION",
        clean_status,
        clean_on,
        clean_body,
        tips,
        t,
        accent,
    ));

    // =========================================================================
    // STAGE 5: LOOK, COLOR & FILM GRAIN
    // =========================================================================
    let polish_on = pp.polish.deband != DebandMode::Off
        || pp.polish.sharpen_mode != SharpenMode::Off
        || pp.polish.color_preset != ColorLookPreset::None
        || pp.polish.film_grain != FilmGrainPreset::Off
        || pp.polish.lut_path.is_some()
        || pp.polish.brightness.abs() > 0.01
        || (pp.polish.contrast - 1.0).abs() > 0.01
        || (pp.polish.saturation - 1.0).abs() > 0.01
        || (pp.polish.gamma - 1.0).abs() > 0.01
        || pp.polish.temperature.abs() > 0.01
        || pp.polish.vignette > 0.01;
    let mut polish_tags = Vec::new();
    if pp.polish.deband != DebandMode::Off {
        polish_tags.push("Deband");
    }
    if pp.polish.sharpen_mode != SharpenMode::Off {
        polish_tags.push(match pp.polish.sharpen_mode {
            SharpenMode::Cas => "CAS",
            SharpenMode::Unsharp => "Unsharp",
            SharpenMode::Off => "",
        });
    }
    if pp.polish.color_preset != ColorLookPreset::None || pp.polish.lut_path.is_some() {
        polish_tags.push("Grade");
    }
    if pp.polish.film_grain != FilmGrainPreset::Off {
        polish_tags.push("Grain");
    }
    let polish_status = if polish_on {
        if polish_tags.is_empty() {
            "ON · Custom Tone".to_owned()
        } else {
            format!("ON · {}", polish_tags.join(" + "))
        }
    } else {
        "OFF".to_owned()
    };

    let mut polish_body = col().w_full().gap(8.0);
    // Debanding pills
    let mut db_pills = Vec::new();
    for db in DebandMode::ALL {
        let id_db = id_base.clone();
        db_pills.push(pill_button(
            format!("pp-deband-{}", db.label()),
            db.label(),
            pp.polish.deband == db,
            "Smooth 8-bit gradient banding in skies, shadows, and flat anime backgrounds",
            tips,
            t,
            accent,
            move |s| {
                s.mutate_work_item_autosave(&id_db, |wi| {
                    wi.tuning.post_process.polish.deband = db;
                    wi.tuning.post_process.preset = PostProcessPreset::Custom;
                });
            },
        ));
    }
    polish_body = polish_body.child(pill_row(
        "Debanding",
        "Removes 8-bit gradient banding artifacts",
        db_pills,
        tips,
        t,
    ));

    // Sharpening pills + slider
    let mut sh_pills = Vec::new();
    for sh in SharpenMode::ALL {
        let id_sh = id_base.clone();
        sh_pills.push(pill_button(
            format!("pp-sharpen-{}", sh.label()),
            sh.label(),
            pp.polish.sharpen_mode == sh,
            "CAS adds halo-free micro-contrast (best for realistic video); Unsharp enhances crisp cel edges",
            tips,
            t,
            accent,
            move |s| {
                s.mutate_work_item_autosave(&id_sh, |wi| {
                    wi.tuning.post_process.polish.sharpen_mode = sh;
                    wi.tuning.post_process.preset = PostProcessPreset::Custom;
                });
            },
        ));
    }
    polish_body = polish_body.child(pill_row(
        "Sharpening",
        "Post-upscale adaptive sharpening",
        sh_pills,
        tips,
        t,
    ));
    if pp.polish.sharpen_mode != SharpenMode::Off {
        let cur_sh = pp.polish.sharpen_strength;
        let id_sh_set = id_base.clone();
        let id_sh_def = id_base.clone();
        polish_body = polish_body.child(simple_slider_row(
            "pp-sharpen-str",
            "Sharpen Amount",
            "Sharpening intensity (0.15–0.35 recommended to avoid crunchy halos)",
            cur_sh,
            0.05,
            1.0,
            0.05,
            false,
            (cur_sh - 0.25).abs() < 0.005,
            !(0.0..=1.0).contains(&cur_sh),
            "0.25".to_owned(),
            tips,
            t,
            accent,
            move |s, v| {
                let snapped = ((v * 20.0).round() / 20.0).clamp(0.05, 1.0);
                s.mutate_work_item_autosave(&id_sh_set, |wi| {
                    wi.tuning.post_process.polish.sharpen_strength = snapped;
                    wi.tuning.post_process.preset = PostProcessPreset::Custom;
                });
            },
            Some(move |s: &mut State| {
                s.mutate_work_item_autosave(&id_sh_def, |wi| {
                    wi.tuning.post_process.polish.sharpen_strength = 0.25;
                });
            }),
        ));
    }

    // Color Look dropdown
    let color_opts: Vec<(String, String, String)> = ColorLookPreset::ALL
        .iter()
        .map(|c| {
            (
                c.id().to_owned(),
                c.label().to_owned(),
                format!("Apply {} color grade preset", c.label()),
            )
        })
        .collect();
    let id_col = id_base.clone();
    polish_body = polish_body.child(simple_dropdown(
        "pp-color-look",
        "Color Look",
        "Built-in film & animation color grading looks (stackable with fine sliders and custom .cube LUTs)",
        pp.polish.color_preset.label().to_owned(),
        color_opts,
        s.open_dropdown.as_deref() == Some("pp-color-look"),
        tips,
        t,
        accent,
        move |s, val| {
            let c = ColorLookPreset::from_id(&val);
            s.mutate_work_item_autosave(&id_col, |wi| {
                wi.tuning.post_process.polish.color_preset = c;
                wi.tuning.post_process.preset = PostProcessPreset::Custom;
            });
        },
    ));

    // Tone sliders (Contrast, Saturation, Brightness, Gamma, Temperature, Vignette)
    {
        let cur_con = pp.polish.contrast;
        let id_set = id_base.clone();
        let id_def = id_base.clone();
        polish_body = polish_body.child(simple_slider_row(
            "pp-contrast",
            "Contrast",
            "Midtone contrast multiplier (1.00 = neutral)",
            cur_con,
            0.5,
            1.5,
            0.05,
            false,
            (cur_con - 1.0).abs() < 0.005,
            !(0.5..=1.5).contains(&cur_con),
            "1.00".to_owned(),
            tips,
            t,
            accent,
            move |s, v| {
                let snapped = ((v * 20.0).round() / 20.0).clamp(0.5, 1.5);
                s.mutate_work_item_autosave(&id_set, |wi| {
                    wi.tuning.post_process.polish.contrast = snapped;
                    wi.tuning.post_process.preset = PostProcessPreset::Custom;
                });
            },
            Some(move |s: &mut State| {
                s.mutate_work_item_autosave(&id_def, |wi| {
                    wi.tuning.post_process.polish.contrast = 1.0;
                });
            }),
        ));

        let cur_sat = pp.polish.saturation;
        let id_set = id_base.clone();
        let id_def = id_base.clone();
        polish_body = polish_body.child(simple_slider_row(
            "pp-saturation",
            "Saturation",
            "Color vibrancy multiplier (0.00 = B&W, 1.00 = neutral, 1.15–1.30 = vivid)",
            cur_sat,
            0.0,
            2.0,
            0.05,
            false,
            (cur_sat - 1.0).abs() < 0.005,
            !(0.0..=2.0).contains(&cur_sat),
            "1.00".to_owned(),
            tips,
            t,
            accent,
            move |s, v| {
                let snapped = ((v * 20.0).round() / 20.0).clamp(0.0, 2.0);
                s.mutate_work_item_autosave(&id_set, |wi| {
                    wi.tuning.post_process.polish.saturation = snapped;
                    wi.tuning.post_process.preset = PostProcessPreset::Custom;
                });
            },
            Some(move |s: &mut State| {
                s.mutate_work_item_autosave(&id_def, |wi| {
                    wi.tuning.post_process.polish.saturation = 1.0;
                });
            }),
        ));

        let cur_bri = pp.polish.brightness;
        let id_set = id_base.clone();
        let id_def = id_base.clone();
        polish_body = polish_body.child(simple_slider_row(
            "pp-brightness",
            "Exposure",
            "Brightness / exposure lift (-0.30 darker to +0.30 brighter, 0.00 neutral)",
            cur_bri,
            -0.3,
            0.3,
            0.02,
            false,
            cur_bri.abs() < 0.005,
            !(-0.5..=0.5).contains(&cur_bri),
            "0.00".to_owned(),
            tips,
            t,
            accent,
            move |s, v| {
                let snapped = ((v * 50.0).round() / 50.0).clamp(-0.3, 0.3);
                s.mutate_work_item_autosave(&id_set, |wi| {
                    wi.tuning.post_process.polish.brightness = snapped;
                    wi.tuning.post_process.preset = PostProcessPreset::Custom;
                });
            },
            Some(move |s: &mut State| {
                s.mutate_work_item_autosave(&id_def, |wi| {
                    wi.tuning.post_process.polish.brightness = 0.0;
                });
            }),
        ));

        let cur_gam = pp.polish.gamma;
        let id_set = id_base.clone();
        let id_def = id_base.clone();
        polish_body = polish_body.child(simple_slider_row(
            "pp-gamma",
            "Gamma",
            "Midtone brightness curve (1.00 = neutral, >1.0 lifts shadows)",
            cur_gam,
            0.5,
            1.8,
            0.05,
            false,
            (cur_gam - 1.0).abs() < 0.005,
            !(0.5..=2.0).contains(&cur_gam),
            "1.00".to_owned(),
            tips,
            t,
            accent,
            move |s, v| {
                let snapped = ((v * 20.0).round() / 20.0).clamp(0.5, 1.8);
                s.mutate_work_item_autosave(&id_set, |wi| {
                    wi.tuning.post_process.polish.gamma = snapped;
                    wi.tuning.post_process.preset = PostProcessPreset::Custom;
                });
            },
            Some(move |s: &mut State| {
                s.mutate_work_item_autosave(&id_def, |wi| {
                    wi.tuning.post_process.polish.gamma = 1.0;
                });
            }),
        ));

        let cur_tmp = pp.polish.temperature;
        let id_set = id_base.clone();
        let id_def = id_base.clone();
        polish_body = polish_body.child(simple_slider_row(
            "pp-temperature",
            "Temperature",
            "Color balance shift: negative = cool blue, positive = warm golden",
            cur_tmp,
            -0.5,
            0.5,
            0.05,
            false,
            cur_tmp.abs() < 0.005,
            !(-1.0..=1.0).contains(&cur_tmp),
            "0.00".to_owned(),
            tips,
            t,
            accent,
            move |s, v| {
                let snapped = ((v * 20.0).round() / 20.0).clamp(-0.5, 0.5);
                s.mutate_work_item_autosave(&id_set, |wi| {
                    wi.tuning.post_process.polish.temperature = snapped;
                    wi.tuning.post_process.preset = PostProcessPreset::Custom;
                });
            },
            Some(move |s: &mut State| {
                s.mutate_work_item_autosave(&id_def, |wi| {
                    wi.tuning.post_process.polish.temperature = 0.0;
                });
            }),
        ));

        let cur_vig = pp.polish.vignette;
        let id_set = id_base.clone();
        let id_def = id_base.clone();
        polish_body = polish_body.child(simple_slider_row(
            "pp-vignette",
            "Vignette",
            "Subtle lens edge darkening (0.00 = off)",
            cur_vig,
            0.0,
            1.0,
            0.05,
            false,
            cur_vig.abs() < 0.005,
            !(0.0..=1.0).contains(&cur_vig),
            "0.00".to_owned(),
            tips,
            t,
            accent,
            move |s, v| {
                let snapped = ((v * 20.0).round() / 20.0).clamp(0.0, 1.0);
                s.mutate_work_item_autosave(&id_set, |wi| {
                    wi.tuning.post_process.polish.vignette = snapped;
                    wi.tuning.post_process.preset = PostProcessPreset::Custom;
                });
            },
            Some(move |s: &mut State| {
                s.mutate_work_item_autosave(&id_def, |wi| {
                    wi.tuning.post_process.polish.vignette = 0.0;
                });
            }),
        ));
    }

    // Custom 3D LUT (.cube) row
    let id_lut_browse = id_base.clone();
    let id_lut_clear = id_base.clone();
    let mut lut_row = row()
        .w_full()
        .items_center()
        .gap(6.0)
        .child(
            text("3D LUT (.cube)")
                .w(108.0)
                .font(type_::LABEL)
                .color(t.text),
        )
        .child(
            text_input(&s.simple_tuning.pp_lut_path, type_::MONO_CAPTION)
                .key("pp-lut-path")
                .label("Optional 3D LUT file path")
                .single_line()
                .placeholder("optional assets/look.cube", t.text_secondary)
                .grow(1.0)
                .min_w(60.0)
                .px(8.0)
                .py(4.0)
                .radius(radius::SM)
                .fill(t.card)
                .border(1.0, t.card_border)
                .color(t.text)
                .on_edit(|s: &mut State| &mut s.simple_tuning.pp_lut_path)
                .on_submit(|s: &mut State, _tx: &mut Tx| s.autosave_simple_tuning_from_edits()),
        )
        .child(tip(
            secondary_button_tx(
                "pp-lut-browse",
                "Browse...",
                t,
                accent,
                move |s: &mut State, tx: &mut Tx| {
                    s.open_lut_file_picker(id_lut_browse.clone(), tx);
                },
            ),
            tips,
            "Select a .cube 3D LUT file (copied into project assets/ so it bundles cleanly over LAN)",
        ));
    if pp.polish.lut_path.is_some() {
        lut_row = lut_row.child(tip(
            el().key("pp-lut-clear")
                .role("button")
                .label("Clear 3D LUT")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(6.0)
                .py(4.0)
                .radius(radius::SM)
                .fill(t.control_track)
                .hover_fill(t.hover)
                .on_press(move |s: &mut State| {
                    s.mutate_work_item_autosave(&id_lut_clear, |wi| {
                        wi.tuning.post_process.polish.lut_path = None;
                    });
                    s.sync_simple_edits_from_selection();
                })
                .child(text("x").font(type_::MONO_CAPTION).color(t.text_secondary)),
            tips,
            "Remove the attached 3D LUT",
        ));
    }
    polish_body = polish_body.child(lut_row);

    // Film Grain pills + strength slider
    let mut fg_pills = Vec::new();
    for fg in FilmGrainPreset::ALL {
        let id_fg = id_base.clone();
        fg_pills.push(pill_button(
            format!("pp-grain-{}", fg.label()),
            fg.label(),
            pp.polish.film_grain == fg,
            "Adds subtle organic film grain AFTER upscaling & interpolation to eliminate glossy 'AI plastic' texture",
            tips,
            t,
            accent,
            move |s| {
                s.mutate_work_item_autosave(&id_fg, |wi| {
                    wi.tuning.post_process.polish.film_grain = fg;
                    wi.tuning.post_process.preset = PostProcessPreset::Custom;
                });
            },
        ));
    }
    polish_body = polish_body.child(pill_row(
        "Film Grain",
        "Organic film texture applied as a final finishing pass",
        fg_pills,
        tips,
        t,
    ));
    if pp.polish.film_grain != FilmGrainPreset::Off {
        let cur_fg = pp.polish.film_grain_strength;
        let id_fg_set = id_base.clone();
        let id_fg_def = id_base.clone();
        polish_body = polish_body.child(simple_slider_row(
            "pp-grain-str",
            "Grain Strength",
            "Film grain visibility (0.20–0.40 is subtle and photographic)",
            cur_fg,
            0.05,
            1.0,
            0.05,
            false,
            (cur_fg - 0.35).abs() < 0.005,
            !(0.0..=1.0).contains(&cur_fg),
            "0.35".to_owned(),
            tips,
            t,
            accent,
            move |s, v| {
                let snapped = ((v * 20.0).round() / 20.0).clamp(0.05, 1.0);
                s.mutate_work_item_autosave(&id_fg_set, |wi| {
                    wi.tuning.post_process.polish.film_grain_strength = snapped;
                    wi.tuning.post_process.preset = PostProcessPreset::Custom;
                });
            },
            Some(move |s: &mut State| {
                s.mutate_work_item_autosave(&id_fg_def, |wi| {
                    wi.tuning.post_process.polish.film_grain_strength = 0.35;
                });
            }),
        ));
    }

    form = form.child(collapsible_stage_card(
        s,
        "polish",
        "LOOK, COLOR & FILM GRAIN",
        polish_status,
        polish_on,
        polish_body,
        tips,
        t,
        accent,
    ));

    // =========================================================================
    // STAGE 6: ENCODING & AUDIO
    // =========================================================================
    let enc_status = format!(
        "{} · {}",
        pp.encoding.codec.short_label(),
        if pp.encoding.codec.supports_crf() {
            format!("CRF {}", pp.encoding.crf)
        } else {
            "422 HQ".to_owned()
        }
    );
    let mut enc_body = col().w_full().gap(8.0);
    let codec_opts: Vec<(String, String, String)> = VideoCodec::ALL
        .iter()
        .map(|c| {
            (
                c.id().to_owned(),
                c.label().to_owned(),
                format!(
                    "Encode with {} (auto-syncs output file extension to .{})",
                    c.label(),
                    c.extension()
                ),
            )
        })
        .collect();
    let id_cod = id_base.clone();
    enc_body = enc_body.child(simple_dropdown(
        "pp-codec",
        "Video Codec",
        "Output video codec & container (auto-updates output path extension to match)",
        pp.encoding.codec.label().to_owned(),
        codec_opts,
        s.open_dropdown.as_deref() == Some("pp-codec"),
        tips,
        t,
        accent,
        move |s, val| {
            let codec = VideoCodec::from_id(&val);
            s.mutate_work_item_autosave(&id_cod, |wi| {
                wi.tuning.post_process.encoding.codec = codec;
                if !codec.supports_10bit() {
                    wi.tuning.post_process.encoding.bit_depth_10bit = false;
                }
                wi.output_path = sync_video_output_extension(&wi.output_path, codec);
            });
            s.sync_simple_edits_from_selection();
        },
    ));

    if pp.encoding.codec.supports_crf() {
        let mut q_pills = Vec::new();
        for q in VideoQualityPreset::ALL {
            let id_q = id_base.clone();
            q_pills.push(pill_button(
                format!("pp-qual-{}", q.label()),
                q.label(),
                pp.encoding.quality == q,
                "Constant Rate Factor quality preset (lower CRF = higher fidelity & larger file)",
                tips,
                t,
                accent,
                move |s| {
                    s.mutate_work_item_autosave(&id_q, |wi| {
                        wi.tuning.post_process.encoding.quality = q;
                        if q != VideoQualityPreset::Custom {
                            wi.tuning.post_process.encoding.crf = q.default_crf();
                        }
                    });
                },
            ));
        }
        enc_body = enc_body.child(pill_row(
            "Quality",
            "Output compression quality preset",
            q_pills,
            tips,
            t,
        ));

        if pp.encoding.quality == VideoQualityPreset::Custom {
            let cur_crf = pp.encoding.crf;
            let id_crf_set = id_base.clone();
            let id_crf_def = id_base.clone();
            enc_body = enc_body.child(simple_slider_row(
                "pp-crf",
                "Custom CRF",
                "Constant Rate Factor (10 = near-lossless, 18 = high quality, 23 = compact web)",
                cur_crf as f32,
                10.0,
                30.0,
                1.0,
                true,
                cur_crf == 18,
                !(10..=30).contains(&cur_crf),
                "18".to_owned(),
                tips,
                t,
                accent,
                move |s, v| {
                    let crf = v.round().clamp(10.0, 30.0) as u32;
                    s.mutate_work_item_autosave(&id_crf_set, |wi| {
                        wi.tuning.post_process.encoding.crf = crf;
                    });
                },
                Some(move |s: &mut State| {
                    s.mutate_work_item_autosave(&id_crf_def, |wi| {
                        wi.tuning.post_process.encoding.crf = 18;
                    });
                }),
            ));
        }
    }

    if pp.encoding.codec.supports_10bit() {
        let id_10b = id_base.clone();
        enc_body = enc_body.child(simple_toggle_row(
            "pp-10bit",
            "pp-10bit-knob",
            "10-bit Color Depth",
            "Encode in 10-bit pixel format (yuv420p10le / yuv422p10le) to prevent gradient banding in archival exports",
            pp.encoding.bit_depth_10bit,
            tips,
            t,
            accent,
            move |s| {
                s.mutate_work_item_autosave(&id_10b, |wi| {
                    wi.tuning.post_process.encoding.bit_depth_10bit =
                        !wi.tuning.post_process.encoding.bit_depth_10bit;
                });
            },
        ));
    }

    let id_aud_keep = id_base.clone();
    let id_aud_strip = id_base.clone();
    enc_body = enc_body.child(pill_row(
        "Source Audio",
        "Preserve source video's audio track (stream-copied at 1.0× or pitch-preserved atempo for slow-mo) or strip it. You can still toggle the Audio sub-section in the tree to layer/replace with generated Foley or music.",
        vec![
            pill_button(
                "pp-audio-keep",
                PostProcessAudioMode::KeepOriginal.label(),
                pp.encoding.audio_mode == PostProcessAudioMode::KeepOriginal,
                "Keep source video's original audio (time-stretched smoothly when speed != 1.0×)",
                tips,
                t,
                accent,
                move |s| {
                    s.mutate_work_item_autosave(&id_aud_keep, |wi| {
                        wi.tuning.post_process.encoding.audio_mode =
                            PostProcessAudioMode::KeepOriginal;
                    });
                },
            ),
            pill_button(
                "pp-audio-strip",
                PostProcessAudioMode::StripAudio.label(),
                pp.encoding.audio_mode == PostProcessAudioMode::StripAudio,
                "Drop source audio track and write a silent video",
                tips,
                t,
                accent,
                move |s| {
                    s.mutate_work_item_autosave(&id_aud_strip, |wi| {
                        wi.tuning.post_process.encoding.audio_mode =
                            PostProcessAudioMode::StripAudio;
                    });
                },
            ),
        ],
        tips,
        t,
    ));

    form.child(collapsible_stage_card(
        s,
        "encoding",
        "ENCODING & AUDIO",
        enc_status,
        true,
        enc_body,
        tips,
        t,
        accent,
    ))
}

fn input_video_card(
    s: &State,
    handle: &crate::project::ProjectHandle,
    item: &crate::project::WorkItem,
    tips: bool,
    t: Theme,
    accent: Color,
) -> El {
    let id_base = item.id.clone();
    let drop_target = DragHoverTarget::WorkItemRefs(item.id.clone());
    let drop_p = drop_target.clone();
    let drop_f = drop_target.clone();
    let id_drop_p = item.id.clone();
    let id_drop_f = item.id.clone();
    let is_hovered = s.drag_hover_target.as_ref() == Some(&drop_target);

    let mut card = col()
        .key("pp-input-video-card")
        .w_full()
        .gap(8.0)
        .padding(8.0)
        .radius(radius::SM)
        .fill(if is_hovered {
            accent.alpha(0.14)
        } else {
            t.card.alpha(0.45)
        })
        .border(1.0, if is_hovered { accent } else { t.card_border })
        .accepts_payload(|_: &State, payload| {
            payload
                .downcast_ref::<LigmaDragItem>()
                .is_some_and(|d| !matches!(d, LigmaDragItem::Folder { .. }))
        })
        .on_payload_hover(move |s: &mut State, hover, _tx: &mut Tx| {
            if hover.phase() == PayloadHoverPhase::Leave {
                if s.drag_hover_target.as_ref() == Some(&drop_p) {
                    s.drag_hover_target = None;
                }
            } else {
                s.drag_hover_target = Some(drop_p.clone());
            }
        })
        .on_payload_drop_as(
            move |s: &mut State, dragged: &LigmaDragItem, _pt, _tx: &mut Tx| {
                s.attach_dropped_item_to_work_item(&id_drop_p, dragged);
            },
        )
        .on_drop_hover(move |s: &mut State, hovered: bool, _tx: &mut Tx| {
            if hovered {
                s.drag_hover_target = Some(drop_f.clone());
            } else if s.drag_hover_target.as_ref() == Some(&drop_f) {
                s.drag_hover_target = None;
            }
        })
        .on_drop_files(move |s: &mut State, files: &[PathBuf], _tx: &mut Tx| {
            s.drag_hover_target = None;
            if !files.is_empty() {
                s.spawn_import_reference_files(id_drop_f.clone(), files.to_vec());
            }
        })
        .child(
            row()
                .w_full()
                .justify_between()
                .items_center()
                .child(
                    text(format!("INPUT VIDEO ({})", item.inputs.len()))
                        .font(type_::SECTION)
                        .color(t.text_secondary),
                )
                .child(
                    text("Drag from Outputs, Assets, or Work Items")
                        .shrink()
                        .min_w(0.0)
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary)
                        .truncate(),
                ),
        );

    if item.inputs.is_empty() {
        card = card.child(
            text("Attach a source video clip (.mp4, .mov, .mkv, .webm) to post-process — drag one here, chain an upstream Video/Concat work item below, or click Browse.")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        );
    } else {
        let danger = tok::accent(2, s.config.dark_mode);
        for (inp_idx, inp) in item.inputs.iter().enumerate() {
            let desc = match inp {
                WorkInput::AssetFile { path, .. } => {
                    if crate::project::is_preserved_input_path(path) {
                        format!(
                            "{} (preserved)",
                            crate::project::display_name_for_input_path(path)
                        )
                    } else {
                        handle.project.asset_display_name(path)
                    }
                }
                WorkInput::OutputRef { output_id, .. } => handle
                    .project
                    .output_record_by_id(output_id)
                    .map(|r| handle.project.output_display_name(r))
                    .unwrap_or_else(|| "missing output".to_owned()),
                WorkInput::WorkItemOutput { work_item_id, .. } => {
                    let up_name = handle
                        .project
                        .work_items
                        .iter()
                        .find(|w| w.id == *work_item_id)
                        .map(|w| w.name.as_str())
                        .unwrap_or(work_item_id.as_str());
                    format!("Upstream: {up_name}")
                }
            };
            let id_rm = id_base.clone();
            card = card.child(
                row()
                    .w_full()
                    .items_center()
                    .justify_between()
                    .gap(6.0)
                    .px(8.0)
                    .py(4.0)
                    .radius(radius::SM)
                    .fill(t.card)
                    .border(1.0, t.card_border)
                    .child(
                        text(format!("[Video Clip] {desc}"))
                            .shrink()
                            .min_w(0.0)
                            .font(type_::MONO_CAPTION)
                            .color(t.text)
                            .truncate(),
                    )
                    .child(tip(
                        el().key(format!("pp-rm-input-{inp_idx}"))
                            .role("button")
                            .label("Remove input video")
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .size(18.0, 18.0)
                            .radius(4.0)
                            .center()
                            .hover_fill(danger.alpha(0.25))
                            .on_press(move |s: &mut State| {
                                s.mutate_work_item_autosave(&id_rm, |wi| {
                                    wi.remove_input(inp_idx);
                                });
                                s.spawn_prune_provenance_and_rescan();
                            })
                            .child(text("x").font(type_::MONO_CAPTION).color(t.text_secondary)),
                        tips,
                        "Detach this video input",
                    )),
            );
        }
    }

    let upstream_opts: Vec<(String, String, String)> = handle
        .project
        .work_items
        .iter()
        .filter(|w| {
            w.id != item.id
                && matches!(
                    w.kind,
                    crate::project::WorkItemKind::VideoGenerate
                        | crate::project::WorkItemKind::VideoConcat
                )
        })
        .map(|w| {
            (
                w.id.clone(),
                format!("{} ({})", w.name, w.badge()),
                format!(
                    "Feed `{}` (`{}`) into this post-processing pass",
                    w.name, w.output_path
                ),
            )
        })
        .collect();
    if !upstream_opts.is_empty() {
        let id_up = id_base.clone();
        card = card.child(simple_dropdown(
            "pp-add-upstream",
            "Chain Video",
            "Chain an upstream Video or Concat work item's output into this post-process pass",
            "Select upstream video...".to_owned(),
            upstream_opts,
            s.open_dropdown.as_deref() == Some("pp-add-upstream"),
            tips,
            t,
            accent,
            move |s, up_id| {
                if let Some(h) = s.active_project.as_mut()
                    && let Some(wi) = h.project.work_items.iter_mut().find(|w| w.id == id_up)
                {
                    let role = workspace::default_chain_role(wi);
                    let next = WorkInput::WorkItemOutput {
                        work_item_id: up_id,
                        role,
                    };
                    if !wi.inputs.contains(&next) {
                        wi.inputs.push(next);
                        s.sync_json_editor_from_selection();
                        s.mark_project_dirty();
                        s.schedule_autosave();
                    }
                }
            },
        ));
    }

    let id_browse = id_base.clone();
    card.child(tip(
        secondary_button_tx(
            "pp-browse-video-btn",
            "+ Browse Video File...",
            t,
            accent,
            move |s: &mut State, tx: &mut Tx| {
                s.open_reference_file_picker(id_browse.clone(), tx);
            },
        )
        .w_full(),
        tips,
        "Choose a video file (.mp4, .mov, .mkv, .webm) from disk to copy into assets/ and post-process",
    ))
}

#[allow(clippy::too_many_arguments)]
fn collapsible_stage_card(
    s: &State,
    section_id: &'static str,
    title: &'static str,
    status_badge: String,
    active: bool,
    body: El,
    tips: bool,
    t: Theme,
    accent: Color,
) -> El {
    let expanded = s.expanded_post_process_sections.contains(section_id);
    let chevron = if expanded { "▾" } else { "▸" };
    let sec_key = section_id.to_owned();

    let header = tip(
        el().key(format!("pp-sec-toggle-{section_id}"))
            .role("button")
            .label(format!("Toggle {title} section"))
            .focusable(true)
            .cursor(Cursor::Pointer)
            .w_full()
            .px(8.0)
            .py(6.0)
            .radius(radius::SM)
            .fill(if expanded {
                t.card.alpha(0.8)
            } else {
                t.card.alpha(0.45)
            })
            .hover_fill(t.hover)
            .on_press(move |s: &mut State| {
                if !s.expanded_post_process_sections.remove(&sec_key) {
                    s.expanded_post_process_sections.insert(sec_key.clone());
                }
            })
            .child(
                row()
                    .w_full()
                    .items_center()
                    .justify_between()
                    .gap(8.0)
                    .child(
                        text(format!("{chevron} {title}"))
                            .shrink()
                            .min_w(0.0)
                            .font(type_::SECTION)
                            .color(if active { t.text } else { t.text_secondary })
                            .truncate(),
                    )
                    .child(
                        el().px(6.0)
                            .py(2.0)
                            .radius(4.0)
                            .fill(if active {
                                accent.alpha(0.16)
                            } else {
                                t.control_track
                            })
                            .child(
                                text(status_badge)
                                    .font(type_::MONO_CAPTION)
                                    .color(if active { accent } else { t.text_secondary }),
                            ),
                    ),
            ),
        tips,
        format!("Expand or collapse {title} options"),
    );

    let mut card = col()
        .key(format!("pp-stage-{section_id}"))
        .w_full()
        .radius(radius::SM)
        .border(
            1.0,
            if active {
                accent.alpha(0.35)
            } else {
                t.card_border
            },
        )
        .child(header);

    if expanded {
        card = card
            .child(hairline(t.separator))
            .child(col().w_full().padding(8.0).gap(8.0).child(body));
    }
    card
}

fn pill_row(
    label: &'static str,
    tooltip: &'static str,
    pills: Vec<El>,
    tips: bool,
    t: Theme,
) -> El {
    let mut strip = row()
        .shrink()
        .min_w(0.0)
        .max_w_full()
        .items_center()
        .flex_wrap()
        .gap(4.0);
    for p in pills {
        strip = strip.child(p);
    }
    tip(
        row()
            .w_full()
            .flex_wrap()
            .justify_between()
            .items_center()
            .gap(8.0)
            .child(text(label).w(108.0).font(type_::LABEL).color(t.text))
            .child(strip),
        tips,
        tooltip,
    )
}

#[allow(clippy::too_many_arguments)]
fn pill_button(
    key: impl Into<String>,
    label: impl Into<String>,
    selected: bool,
    tooltip: impl Into<String>,
    tips: bool,
    t: Theme,
    accent: Color,
    on_press: impl Fn(&mut State) + 'static,
) -> El {
    let lbl: String = label.into();
    tip(
        el().key(key.into())
            .role("radio")
            .checked(selected)
            .label(lbl.clone())
            .focusable(true)
            .cursor(Cursor::Pointer)
            .px(8.0)
            .py(3.0)
            .radius(radius::SM)
            .fill(if selected { accent } else { t.control_track })
            .hover_fill(if selected { accent } else { t.hover })
            .on_press(on_press)
            .child(text(lbl).font(type_::MONO_CAPTION).color(if selected {
                Color::WHITE
            } else {
                t.text
            })),
        tips,
        tooltip.into(),
    )
}
