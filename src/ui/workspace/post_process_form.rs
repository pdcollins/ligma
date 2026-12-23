//! Dedicated Simple Tuning form for standalone Video Post-Processing work items
//! (`ModelAdapter::VideoPostProcess`).

use std::path::PathBuf;

use rune::tok::{self, Theme, radius, type_};
use rune::{
    Color, Cursor, El, PayloadHoverPhase, ScrollSpec, Tx, col, el, hairline, row, text, text_input,
};

use crate::hf::cache::{self, ModelCategory};
use crate::project::{
    BRIGHTNESS_RANGE, CONTRAST_RANGE, ColorLookPreset, DebandMode, FaceRestoreEngine,
    FilmGrainPreset, GAMMA_RANGE, PostProcessAudioMode, PostProcessPreset, SATURATION_RANGE,
    SCENE_CUT_RANGE, SharpenMode, TEMPERATURE_RANGE, TemporalCleanupMode, TileSizeMode,
    UNIT_STRENGTH_RANGE, UpscaleEngine, UpscaleTargetMode, VfiEngine, VfiRateMode, VideoCodec,
    VideoPostProcessConfig, VideoQualityPreset, WorkInput, WorkItemKind, is_video_path,
    sync_video_output_extension,
};
use crate::ui::widgets::{
    secondary_button_tx, section_header_with_help, simple_dropdown, simple_field_row,
    simple_slider_row, simple_toggle_row, tip,
};
use crate::workspace;
use crate::{DragHoverTarget, LigmaDragItem, State};

const LABEL_W: f32 = 108.0;

/// Applies a mutation to a work item's `VideoPostProcessConfig`, sanitizing numeric bounds,
/// updating `preset` automatically (matching recipe or `Custom`), and syncing the output
/// container extension whenever `encoding.codec` changes.
fn mutate_pp(s: &mut State, item_id: &str, f: impl FnOnce(&mut VideoPostProcessConfig)) {
    let mut codec_changed = false;
    s.mutate_work_item_autosave(item_id, |wi| {
        let prev_codec = wi.tuning.post_process.encoding.codec;
        f(&mut wi.tuning.post_process);
        wi.tuning.post_process.sanitize();
        wi.tuning.post_process.sync_preset_match();
        let next_codec = wi.tuning.post_process.encoding.codec;
        if next_codec != prev_codec {
            wi.output_path = sync_video_output_extension(&wi.output_path, next_codec);
            codec_changed = true;
        }
    });
    if codec_changed {
        s.sync_simple_edits_from_selection();
    }
}

/// Returns true if a cached `PostProcessing` repo matches the selected upscaler family
/// (excluding RIFE, Face Restoration, and YuNet repos from Spandrel SR dropdowns).
fn cached_repo_matches_upscaler(repo_id: &str, engine: UpscaleEngine) -> bool {
    let lower = repo_id.to_ascii_lowercase();
    let is_vsr = lower.contains("seedvr2") || lower.contains("flashvsr");
    let is_non_sr = lower.contains("rife")
        || lower.contains("codeformer")
        || lower.contains("gfpgan")
        || lower.contains("yunet");
    if engine.is_diffusion_vsr() {
        is_vsr
    } else {
        !is_vsr && !is_non_sr
    }
}

#[allow(clippy::too_many_arguments)]
fn pp_toggle(
    item_id: &str,
    key: &'static str,
    knob_key: &'static str,
    label: &'static str,
    tooltip: &'static str,
    value: bool,
    tips: bool,
    t: Theme,
    accent: Color,
    toggle: impl Fn(&mut VideoPostProcessConfig) + 'static,
) -> El {
    let id = item_id.to_owned();
    simple_toggle_row(
        key,
        knob_key,
        label,
        tooltip,
        value,
        tips,
        t,
        accent,
        move |s| {
            mutate_pp(s, &id, |pp| toggle(pp));
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn pp_slider(
    item_id: &str,
    key: &'static str,
    label: &'static str,
    tooltip: &'static str,
    cur: f32,
    range: (f32, f32),
    step: f32,
    default: f32,
    integer: bool,
    tips: bool,
    t: Theme,
    accent: Color,
    set: impl Fn(&mut VideoPostProcessConfig, f32) + Clone + 'static,
) -> El {
    let id_set = item_id.to_owned();
    let id_def = item_id.to_owned();
    let set_def = set.clone();
    let default_label = if integer {
        format!("{}", default.round() as i64)
    } else {
        format!("{default:.2}")
    };
    let is_default = if integer {
        (cur - default).abs() < 0.5
    } else {
        (cur - default).abs() < 0.005
    };
    let out_of_range = !(range.0..=range.1).contains(&cur);
    let inv_step = if step > 0.0 { 1.0 / step } else { 1.0 };

    simple_slider_row(
        key,
        label,
        tooltip,
        cur,
        range.0,
        range.1,
        step,
        integer,
        is_default,
        out_of_range,
        default_label,
        tips,
        t,
        accent,
        move |s, v| {
            let snapped = ((v * inv_step).round() * step).clamp(range.0, range.1);
            mutate_pp(s, &id_set, |pp| set(pp, snapped));
        },
        Some(move |s: &mut State| {
            mutate_pp(s, &id_def, |pp| set_def(pp, default));
        }),
    )
}

#[allow(clippy::too_many_arguments)]
fn pp_pills<T: Copy + PartialEq + 'static>(
    item_id: &str,
    group_label: &'static str,
    group_tooltip: &'static str,
    key_prefix: &'static str,
    current: T,
    options: impl IntoIterator<Item = (T, String, String, String)>,
    tips: bool,
    t: Theme,
    accent: Color,
    set: impl Fn(&mut VideoPostProcessConfig, T) + Clone + 'static,
) -> El {
    let mut pills = Vec::new();
    for (val, id_suffix, lbl, item_tip) in options {
        let wi_id = item_id.to_owned();
        let set_cb = set.clone();
        pills.push(pill_button(
            format!("{key_prefix}-{id_suffix}"),
            format!("{group_label}: {lbl}"),
            lbl,
            current == val,
            item_tip,
            tips,
            t,
            accent,
            move |s| {
                mutate_pp(s, &wi_id, |pp| set_cb(pp, val));
            },
        ));
    }
    pill_row(group_label, group_tooltip, pills, tips, t)
}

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
        "Apply a curated post-processing recipe for realistic video, anime/2D animation, slow-motion, or zero-download FFmpeg polish",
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

    // Input Video section
    form = form.child(input_video_card(s, handle, item, tips, t, accent));

    // =========================================================================
    // STAGE 1: SPATIAL UPSCALING
    // =========================================================================
    let (up_on, up_status) = pp.upscale_status();
    let mut up_body = col().w_full().gap(8.0).child(pp_toggle(
        &id_base,
        "pp-upscale-enable",
        "pp-upscale-enable-knob",
        "Enable Upscaling",
        "Upscale video resolution using neural Spandrel SR, classical FFmpeg scalers, or experimental Diffusion VSR",
        pp.upscale.enabled,
        tips,
        t,
        accent,
        |pp| pp.upscale.enabled = !pp.upscale.enabled,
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
            "Choose a realistic, anime/2D, custom Spandrel, classical FFmpeg, or experimental Diffusion VSR upscaler",
            pp.upscale.engine.label().to_owned(),
            engine_opts,
            s.open_dropdown.as_deref() == Some("pp-upscale-engine"),
            tips,
            t,
            accent,
            move |s, val| {
                let eng = UpscaleEngine::from_id(&val);
                mutate_pp(s, &id_eng, |pp| pp.upscale.engine = eng);
            },
        ));

        // Custom Spandrel model picker or Diffusion VSR repo override (engine-filtered)
        if pp.upscale.engine == UpscaleEngine::CustomSpandrel
            || pp.upscale.engine.is_diffusion_vsr()
        {
            let cached_pp: Vec<(String, String, String)> = eff_models
                .iter()
                .filter(|m| {
                    m.category == ModelCategory::PostProcessing
                        && cached_repo_matches_upscaler(&m.repo_id, pp.upscale.engine)
                })
                .map(|m| {
                    (
                        m.repo_id.clone(),
                        format!("{} ({})", m.repo_id, cache::format_bytes(m.size_bytes)),
                        format!("Use cached checkpoint `{}`", m.repo_id),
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
                    "Pick a downloaded Hugging Face upscaler checkpoint matching this engine",
                    cur_lbl,
                    opts,
                    s.open_dropdown.as_deref() == Some("pp-upscale-custom-dd"),
                    tips,
                    t,
                    accent,
                    move |s, val| {
                        mutate_pp(s, &id_cust, |pp| {
                            pp.upscale.custom_model_repo = (!val.trim().is_empty()).then_some(val);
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

        // Target Mode pills
        up_body = up_body.child(pp_pills(
            &id_base,
            "Target Mode",
            "Choose relative scale multiplier (e.g. 2×) or a standard target resolution height (e.g. 1080p, 4K) preserving aspect ratio",
            "pp-tm",
            pp.upscale.target_mode,
            [
                (
                    UpscaleTargetMode::ScaleFactor,
                    "scale".to_owned(),
                    "Scale Factor".to_owned(),
                    "Scale video width & height by a relative factor (1.5×, 2×, 3×, 4×)".to_owned(),
                ),
                (
                    UpscaleTargetMode::TargetResolution,
                    "res".to_owned(),
                    "Target Resolution".to_owned(),
                    "Scale to a standard vertical resolution (720p, 1080p, 1440p, 4K) preserving aspect ratio".to_owned(),
                ),
            ],
            tips,
            t,
            accent,
            |pp, mode| pp.upscale.target_mode = mode,
        ));

        match pp.upscale.target_mode {
            UpscaleTargetMode::ScaleFactor => {
                let scale_idx = [1.5f32, 2.0, 3.0, 4.0]
                    .iter()
                    .position(|v| (pp.upscale.scale_factor - *v).abs() < 0.05)
                    .unwrap_or(usize::MAX);
                up_body = up_body.child(pp_pills(
                    &id_base,
                    "Scale Factor",
                    "Multiplier relative to input video dimensions",
                    "pp-scale",
                    scale_idx,
                    [
                        (0usize, "1_5x", "1.5×", 1.5f32),
                        (1, "2x", "2×", 2.0),
                        (2, "3x", "3×", 3.0),
                        (3, "4x", "4×", 4.0),
                    ]
                    .into_iter()
                    .map(|(i, key, lbl, _)| {
                        (
                            i,
                            key.to_owned(),
                            lbl.to_owned(),
                            format!("Scale output dimensions by {lbl} (even H.264-aligned pixels)"),
                        )
                    }),
                    tips,
                    t,
                    accent,
                    |pp, idx| {
                        pp.upscale.scale_factor = [1.5f32, 2.0, 3.0, 4.0][idx];
                    },
                ));
            }
            UpscaleTargetMode::TargetResolution => {
                up_body = up_body.child(pp_pills(
                    &id_base,
                    "Resolution",
                    "Target resolution preset (aspect ratio preserved; supersamples cleanly down if neural model outputs higher)",
                    "pp-res",
                    pp.upscale.target_height,
                    [
                        (720u32, "720p"),
                        (1080, "1080p"),
                        (1440, "1440p (2K)"),
                        (2160, "2160p (4K)"),
                    ]
                    .into_iter()
                    .map(|(h, lbl)| {
                        (
                            h,
                            h.to_string(),
                            lbl.to_owned(),
                            format!(
                                "Target short/standard resolution {lbl} preserving original aspect ratio"
                            ),
                        )
                    }),
                    tips,
                    t,
                    accent,
                    |pp, h| pp.upscale.target_height = h,
                ));
            }
        }

        if !pp.upscale.engine.is_classical() {
            up_body = up_body.child(pp_slider(
                &id_base,
                "pp-detail-blend",
                "Detail Blend",
                "Mix between neural upscaler (1.00) and smooth Lanczos reference (0.00). 0.80–0.90 tames over-sharpened skin textures.",
                pp.upscale.detail_blend,
                UNIT_STRENGTH_RANGE,
                0.05,
                1.0,
                false,
                tips,
                t,
                accent,
                |pp, v| pp.upscale.detail_blend = v,
            ));
        }

        if pp.upscale.engine.is_spandrel() {
            up_body = up_body.child(pp_pills(
                &id_base,
                "Tile Size",
                "Split large frames into overlapping tiles to avoid GPU OOM on 8–16 GB cards",
                "pp-tile",
                pp.upscale.tile_size,
                TileSizeMode::ALL.into_iter().map(|mode| {
                    (
                        mode,
                        mode.id().to_owned(),
                        mode.label().to_owned(),
                        "Cosine-blended tile size for VRAM-safe 1080p/4K neural upscaling (Auto adapts to your GPU)".to_owned(),
                    )
                }),
                tips,
                t,
                accent,
                |pp, mode| pp.upscale.tile_size = mode,
            ));

            up_body = up_body.child(pp_toggle(
                &id_base,
                "pp-half-precision",
                "pp-half-precision-knob",
                "Half Precision (FP16)",
                "Run neural upscaler in FP16/BF16 when supported for ~2× faster speed and half the VRAM (automatically falls back to FP32 if needed)",
                pp.upscale.half_precision,
                tips,
                t,
                accent,
                |pp| pp.upscale.half_precision = !pp.upscale.half_precision,
            ));
        }

        if pp.upscale.engine.is_diffusion_vsr() {
            up_body = up_body.child(pp_pills(
                &id_base,
                "Chunk Frames",
                "Temporal 4n+1 window size for experimental Diffusion VSR upscaling (lower = less VRAM)",
                "pp-vsr-chunk",
                pp.upscale.diffusion_chunk_frames,
                [9u32, 13, 17, 21, 33].into_iter().map(|ch| {
                    (
                        ch,
                        ch.to_string(),
                        format!("{ch}f"),
                        format!(
                            "Process {ch} frames per temporal 4n+1 diffusion chunk (smaller uses less VRAM)"
                        ),
                    )
                }),
                tips,
                t,
                accent,
                |pp, ch| pp.upscale.diffusion_chunk_frames = ch,
            ));

            up_body = up_body.child(pp_pills(
                &id_base,
                "VSR Steps",
                "Diffusion restoration steps (1 step is native for SeedVR2 / FlashVSR)",
                "pp-vsr-steps",
                pp.upscale.diffusion_steps,
                [1u32, 2, 4].into_iter().map(|st| {
                    (
                        st,
                        st.to_string(),
                        format!("{st} step{}", if st == 1 { "" } else { "s" }),
                        "One-step diffusion is default for SeedVR2 & FlashVSR; 2–4 steps add extra detail on hero shots".to_owned(),
                    )
                }),
                tips,
                t,
                accent,
                |pp, st| pp.upscale.diffusion_steps = st,
            ));
        }
    }

    form = form.child(collapsible_stage_card(
        s,
        "upscale",
        "SPATIAL UPSCALING",
        up_status,
        up_on,
        up_body,
        tips,
        t,
        accent,
    ));

    // =========================================================================
    // STAGE 2: FRAME INTERPOLATION & SPEED
    // =========================================================================
    let (vfi_active, vfi_status) = pp.vfi_status();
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
    let mut vfi_body = col().w_full().gap(8.0).child(simple_dropdown(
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
            mutate_pp(s, &id_vfi, |pp| pp.interpolation.engine = eng);
        },
    ));

    if pp.interpolation.engine != VfiEngine::Off {
        vfi_body = vfi_body.child(pp_pills(
            &id_base,
            "Rate Mode",
            "Target an exact output FPS (arbitrary timestep) or multiply source frame count (2×/3×/4×)",
            "pp-vfi-mode",
            pp.interpolation.rate_mode,
            [
                (
                    VfiRateMode::TargetFps,
                    "fps".to_owned(),
                    "Target FPS".to_owned(),
                    "Interpolate smoothly to exact target FPS (e.g. 16fps -> 24/30/60fps)".to_owned(),
                ),
                (
                    VfiRateMode::Multiplier,
                    "mult".to_owned(),
                    "Multiplier".to_owned(),
                    "Multiply frame count by 2×, 3×, or 4× (ideal for slow-motion)".to_owned(),
                ),
            ],
            tips,
            t,
            accent,
            |pp, mode| pp.interpolation.rate_mode = mode,
        ));

        match pp.interpolation.rate_mode {
            VfiRateMode::TargetFps => {
                vfi_body = vfi_body.child(pp_pills(
                    &id_base,
                    "Target FPS",
                    "Output frames per second",
                    "pp-vfi-fps",
                    pp.interpolation.target_fps,
                    [24u32, 30, 48, 60, 120].into_iter().map(|fps| {
                        (
                            fps,
                            fps.to_string(),
                            format!("{fps} fps"),
                            format!("Interpolate output stream to {fps} fps"),
                        )
                    }),
                    tips,
                    t,
                    accent,
                    |pp, fps| pp.interpolation.target_fps = fps,
                ));
            }
            VfiRateMode::Multiplier => {
                vfi_body = vfi_body.child(pp_pills(
                    &id_base,
                    "Multiplier",
                    "Frame count multiplier",
                    "pp-vfi-mult",
                    pp.interpolation.multiplier,
                    [2u32, 3, 4].into_iter().map(|mult| {
                        (
                            mult,
                            mult.to_string(),
                            format!("{mult}×"),
                            format!("Generate {mult}× frames from input clip"),
                        )
                    }),
                    tips,
                    t,
                    accent,
                    |pp, mult| pp.interpolation.multiplier = mult,
                ));
            }
        }

        if pp.interpolation.engine.is_rife() {
            vfi_body = vfi_body
                .child(pp_slider(
                    &id_base,
                    "pp-vfi-scenecut",
                    "Scene-Cut Guard",
                    "Skips morphing across hard cuts when frame change exceeds threshold (0.00 = off, 0.30 = balanced)",
                    pp.interpolation.scene_cut_threshold,
                    SCENE_CUT_RANGE,
                    0.05,
                    0.30,
                    false,
                    tips,
                    t,
                    accent,
                    |pp, v| pp.interpolation.scene_cut_threshold = v,
                ))
                .child(pp_toggle(
                    &id_base,
                    "pp-vfi-anime-dedup",
                    "pp-vfi-anime-dedup-knob",
                    "Anime Duplicate Dedup",
                    "Detects repeated static frames ('animated on twos/threes') and interpolates cleanly between unique drawings",
                    pp.interpolation.anime_dedup,
                    tips,
                    t,
                    accent,
                    |pp| pp.interpolation.anime_dedup = !pp.interpolation.anime_dedup,
                ))
                .child(pp_toggle(
                    &id_base,
                    "pp-vfi-ensemble",
                    "pp-vfi-ensemble-knob",
                    "Ensemble / TTA Mode",
                    "Runs bidirectional optical-flow averaging for higher quality on tricky fast motion (~2× RIFE time)",
                    pp.interpolation.ensemble,
                    tips,
                    t,
                    accent,
                    |pp| pp.interpolation.ensemble = !pp.interpolation.ensemble,
                ));
        }
    }

    // Speed / Slow-motion control
    let speed_vals = [0.25f32, 0.5, 0.75, 1.0, 1.5, 2.0];
    let speed_idx = speed_vals
        .iter()
        .position(|v| (pp.interpolation.speed_factor - *v).abs() < 0.02)
        .unwrap_or(usize::MAX);
    vfi_body = vfi_body.child(pp_pills(
        &id_base,
        "Playback Speed",
        "Slow-motion (<1.0×) or time-lapse (>1.0×); audio is pitch-preserved via atempo when Keep Audio is active",
        "pp-speed",
        speed_idx,
        [
            (0usize, "0_25x", "0.25×"),
            (1, "0_5x", "0.5×"),
            (2, "0_75x", "0.75×"),
            (3, "1_0x", "1.0×"),
            (4, "1_5x", "1.5×"),
            (5, "2_0x", "2.0×"),
        ]
        .into_iter()
        .map(|(i, key, lbl)| {
            (
                i,
                key.to_owned(),
                lbl.to_owned(),
                format!("Set playback speed to {lbl} (pair 0.5× with 2× RIFE for smooth slow-motion)"),
            )
        }),
        tips,
        t,
        accent,
        move |pp, idx| pp.interpolation.speed_factor = speed_vals[idx],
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
    let (face_on, face_status) = pp.face_status();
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
    let mut face_body = col().w_full().gap(8.0).child(simple_dropdown(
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
            mutate_pp(s, &id_face, |pp| pp.face_restore.engine = eng);
        },
    ));

    if face_on {
        if pp.face_restore.engine == FaceRestoreEngine::CodeFormer {
            face_body = face_body.child(pp_slider(
                &id_base,
                "pp-face-fidelity",
                "Fidelity (w)",
                "CodeFormer balance: 1.00 = strictly preserve source identity, 0.00 = maximum detail reconstruction (0.70–0.85 recommended for video)",
                pp.face_restore.fidelity,
                UNIT_STRENGTH_RANGE,
                0.05,
                0.75,
                false,
                tips,
                t,
                accent,
                |pp, v| pp.face_restore.fidelity = v,
            ));
        }

        face_body = face_body
            .child(pp_slider(
                &id_base,
                "pp-face-blend",
                "Blend Strength",
                "Feathered elliptical alpha blend of restored face back into frame (0.70–0.85 preserves natural skin lighting)",
                pp.face_restore.blend_strength,
                UNIT_STRENGTH_RANGE,
                0.05,
                0.80,
                false,
                tips,
                t,
                accent,
                |pp, v| pp.face_restore.blend_strength = v,
            ))
            .child(pp_toggle(
                &id_base,
                "pp-face-temporal",
                "pp-face-temporal-knob",
                "Temporal Landmark Smooth",
                "Applies exponential moving average (EMA) across frames to prevent restored face bounding-box jitter",
                pp.face_restore.temporal_smoothing,
                tips,
                t,
                accent,
                |pp| pp.face_restore.temporal_smoothing = !pp.face_restore.temporal_smoothing,
            ))
            .child(pp_pills(
                &id_base,
                "Min Face Size",
                "Skip tiny background crowd faces to prevent flicker",
                "pp-face-min",
                pp.face_restore.min_face_px,
                [16u32, 32, 48, 64].into_iter().map(|px| {
                    (
                        px,
                        px.to_string(),
                        format!("{px} px"),
                        format!("Ignore detected faces smaller than {px}×{px} pixels"),
                    )
                }),
                tips,
                t,
                accent,
                |pp, px| pp.face_restore.min_face_px = px,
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
    let (clean_on, clean_status) = pp.cleanup_status();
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
    let mut clean_body = col().w_full().gap(8.0).child(simple_dropdown(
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
            mutate_pp(s, &id_cl, |pp| pp.temporal_cleanup.mode = m);
        },
    ));
    if pp.temporal_cleanup.mode != TemporalCleanupMode::Off {
        clean_body = clean_body.child(pp_slider(
            &id_base,
            "pp-clean-strength",
            "Cleanup Strength",
            "Intensity of temporal deflicker / denoising (0.3–0.5 preserves fine motion detail)",
            pp.temporal_cleanup.strength,
            UNIT_STRENGTH_RANGE,
            0.05,
            0.50,
            false,
            tips,
            t,
            accent,
            |pp, v| pp.temporal_cleanup.strength = v,
        ));
    }

    clean_body = clean_body.child(pp_toggle(
        &id_base,
        "pp-stabilize",
        "pp-stabilize-knob",
        "Camera Stabilization",
        "Smooths micro-jitter on locked-off or panning AI video shots using OpenCV optical-flow trajectory smoothing + edge crop-zoom",
        pp.temporal_cleanup.stabilize,
        tips,
        t,
        accent,
        |pp| pp.temporal_cleanup.stabilize = !pp.temporal_cleanup.stabilize,
    ));
    if pp.temporal_cleanup.stabilize {
        clean_body = clean_body.child(pp_slider(
            &id_base,
            "pp-stab-smooth",
            "Stabilize Smooth",
            "Higher values lock camera more firmly (with slightly more edge zoom to hide borders)",
            pp.temporal_cleanup.stabilize_smoothing,
            UNIT_STRENGTH_RANGE,
            0.05,
            0.50,
            false,
            tips,
            t,
            accent,
            |pp, v| pp.temporal_cleanup.stabilize_smoothing = v,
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
    let (polish_on, polish_status) = pp.polish_status();
    let mut polish_body = col()
        .w_full()
        .gap(8.0)
        .child(pp_pills(
            &id_base,
            "Debanding",
            "Removes 8-bit gradient banding artifacts",
            "pp-deband",
            pp.polish.deband,
            DebandMode::ALL.into_iter().map(|db| {
                (
                    db,
                    db.id().to_owned(),
                    db.label().to_owned(),
                    "Smooth 8-bit gradient banding in skies, shadows, and flat anime backgrounds"
                        .to_owned(),
                )
            }),
            tips,
            t,
            accent,
            |pp, db| pp.polish.deband = db,
        ))
        .child(pp_pills(
            &id_base,
            "Sharpening",
            "Post-upscale adaptive sharpening",
            "pp-sharpen",
            pp.polish.sharpen_mode,
            SharpenMode::ALL.into_iter().map(|sh| {
                (
                    sh,
                    sh.id().to_owned(),
                    sh.label().to_owned(),
                    "CAS adds halo-free micro-contrast (best for realistic video); Unsharp enhances crisp cel edges".to_owned(),
                )
            }),
            tips,
            t,
            accent,
            |pp, sh| pp.polish.sharpen_mode = sh,
        ));

    if pp.polish.sharpen_mode != SharpenMode::Off {
        polish_body = polish_body.child(pp_slider(
            &id_base,
            "pp-sharpen-str",
            "Sharpen Amount",
            "Sharpening intensity (0.15–0.35 recommended to avoid crunchy halos)",
            pp.polish.sharpen_strength,
            UNIT_STRENGTH_RANGE,
            0.05,
            0.25,
            false,
            tips,
            t,
            accent,
            |pp, v| pp.polish.sharpen_strength = v,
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
    polish_body = polish_body
        .child(simple_dropdown(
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
                mutate_pp(s, &id_col, |pp| pp.polish.color_preset = c);
            },
        ))
        .child(pp_slider(
            &id_base,
            "pp-contrast",
            "Contrast",
            "Midtone contrast multiplier (1.00 = neutral)",
            pp.polish.contrast,
            CONTRAST_RANGE,
            0.05,
            1.0,
            false,
            tips,
            t,
            accent,
            |pp, v| pp.polish.contrast = v,
        ))
        .child(pp_slider(
            &id_base,
            "pp-saturation",
            "Saturation",
            "Color vibrancy multiplier (0.00 = B&W, 1.00 = neutral, 1.15–1.30 = vivid)",
            pp.polish.saturation,
            SATURATION_RANGE,
            0.05,
            1.0,
            false,
            tips,
            t,
            accent,
            |pp, v| pp.polish.saturation = v,
        ))
        .child(pp_slider(
            &id_base,
            "pp-brightness",
            "Exposure",
            "Brightness / exposure lift (-0.50 darker to +0.50 brighter, 0.00 neutral)",
            pp.polish.brightness,
            BRIGHTNESS_RANGE,
            0.02,
            0.0,
            false,
            tips,
            t,
            accent,
            |pp, v| pp.polish.brightness = v,
        ))
        .child(pp_slider(
            &id_base,
            "pp-gamma",
            "Gamma",
            "Midtone brightness curve (1.00 = neutral, >1.0 lifts shadows)",
            pp.polish.gamma,
            GAMMA_RANGE,
            0.05,
            1.0,
            false,
            tips,
            t,
            accent,
            |pp, v| pp.polish.gamma = v,
        ))
        .child(pp_slider(
            &id_base,
            "pp-temperature",
            "Temperature",
            "Color balance shift: negative = cool blue, positive = warm golden",
            pp.polish.temperature,
            TEMPERATURE_RANGE,
            0.05,
            0.0,
            false,
            tips,
            t,
            accent,
            |pp, v| pp.polish.temperature = v,
        ))
        .child(pp_slider(
            &id_base,
            "pp-vignette",
            "Vignette",
            "Subtle lens edge darkening (0.00 = off)",
            pp.polish.vignette,
            UNIT_STRENGTH_RANGE,
            0.05,
            0.0,
            false,
            tips,
            t,
            accent,
            |pp, v| pp.polish.vignette = v,
        ));

    // Custom 3D LUT (.cube) row
    let id_lut_browse = id_base.clone();
    let id_lut_clear = id_base.clone();
    let mut lut_row = row()
        .w_full()
        .items_center()
        .gap(6.0)
        .child(
            text("3D LUT (.cube)")
                .w(LABEL_W)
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
            "Select a .cube 3D LUT file (copied into project assets/ asynchronously so it bundles cleanly over LAN)",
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
                    mutate_pp(s, &id_lut_clear, |pp| pp.polish.lut_path = None);
                    s.sync_simple_edits_from_selection();
                })
                .child(text("x").font(type_::MONO_CAPTION).color(t.text_secondary)),
            tips,
            "Remove the attached 3D LUT",
        ));
    }
    polish_body = polish_body.child(lut_row).child(pp_pills(
        &id_base,
        "Film Grain",
        "Organic film texture applied as a final finishing pass",
        "pp-grain",
        pp.polish.film_grain,
        FilmGrainPreset::ALL.into_iter().map(|fg| {
            (
                fg,
                fg.id().to_owned(),
                fg.label().to_owned(),
                "Adds subtle organic film grain AFTER upscaling & interpolation to eliminate glossy 'AI plastic' texture".to_owned(),
            )
        }),
        tips,
        t,
        accent,
        |pp, fg| pp.polish.film_grain = fg,
    ));
    if pp.polish.film_grain != FilmGrainPreset::Off {
        polish_body = polish_body.child(pp_slider(
            &id_base,
            "pp-grain-str",
            "Grain Strength",
            "Film grain visibility (0.20–0.40 is subtle and photographic)",
            pp.polish.film_grain_strength,
            UNIT_STRENGTH_RANGE,
            0.05,
            0.35,
            false,
            tips,
            t,
            accent,
            |pp, v| pp.polish.film_grain_strength = v,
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
    let enc_status = pp.encoding_status();
    let codec = pp.encoding.codec;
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
    let mut enc_body = col().w_full().gap(8.0).child(simple_dropdown(
        "pp-codec",
        "Video Codec",
        "Output video codec & container (auto-updates output path extension to match)",
        codec.label().to_owned(),
        codec_opts,
        s.open_dropdown.as_deref() == Some("pp-codec"),
        tips,
        t,
        accent,
        move |s, val| {
            let next_codec = VideoCodec::from_id(&val);
            mutate_pp(s, &id_cod, |pp| {
                pp.encoding.codec = next_codec;
            });
        },
    ));

    if codec.supports_crf() {
        enc_body = enc_body.child(pp_pills(
            &id_base,
            "Quality",
            "Output compression quality preset (per-codec CRF scale)",
            "pp-qual",
            pp.encoding.quality,
            VideoQualityPreset::ALL.into_iter().map(|q| {
                (
                    q,
                    q.id().to_owned(),
                    q.label_for(codec),
                    "Constant Rate Factor quality preset (lower CRF = higher fidelity & larger file)".to_owned(),
                )
            }),
            tips,
            t,
            accent,
            |pp, q| {
                pp.encoding.quality = q;
                if q != VideoQualityPreset::Custom {
                    pp.encoding.crf = q.default_crf_for(pp.encoding.codec);
                }
            },
        ));

        if pp.encoding.quality == VideoQualityPreset::Custom {
            let (crf_min, crf_max) = codec.crf_range();
            let def_crf = VideoQualityPreset::HighQuality.default_crf_for(codec);
            enc_body = enc_body.child(pp_slider(
                &id_base,
                "pp-crf",
                "Custom CRF",
                "Constant Rate Factor (lower = higher fidelity & larger file)",
                pp.encoding.crf as f32,
                (crf_min as f32, crf_max as f32),
                1.0,
                def_crf as f32,
                true,
                tips,
                t,
                accent,
                |pp, v| pp.encoding.crf = v.round() as u32,
            ));
        }
    }

    if codec.supports_10bit() {
        enc_body = enc_body.child(pp_toggle(
            &id_base,
            "pp-10bit",
            "pp-10bit-knob",
            "10-bit Color Depth",
            "Encode in 10-bit pixel format (yuv420p10le / yuv422p10le) to preserve Stage 4 deband/color-grade precision and reduce banding",
            pp.encoding.bit_depth_10bit,
            tips,
            t,
            accent,
            |pp| pp.encoding.bit_depth_10bit = !pp.encoding.bit_depth_10bit,
        ));
    }

    enc_body = enc_body.child(pp_pills(
        &id_base,
        "Source Audio",
        "Preserve source video's audio track (stream-copied for MP4-compatible codecs at 1.0× or pitch-preserved atempo for slow-mo) or strip it. You can still toggle the Audio sub-section in the tree to layer/replace with generated Foley or music.",
        "pp-audio",
        pp.encoding.audio_mode,
        PostProcessAudioMode::ALL.into_iter().map(|mode| {
            (
                mode,
                mode.id().to_owned(),
                mode.label().to_owned(),
                match mode {
                    PostProcessAudioMode::KeepOriginal => {
                        "Keep source video's original audio (time-stretched smoothly when speed != 1.0×)".to_owned()
                    }
                    PostProcessAudioMode::StripAudio => {
                        "Drop source audio track and write a silent video".to_owned()
                    }
                },
            )
        }),
        tips,
        t,
        accent,
        |pp, mode| pp.encoding.audio_mode = mode,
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
    let id_accept = item.id.clone();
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
        .accepts_payload(move |st: &State, payload| {
            let Some(dragged) = payload.downcast_ref::<LigmaDragItem>() else {
                return false;
            };
            match dragged {
                LigmaDragItem::Asset { rel_path } | LigmaDragItem::Output { rel_path, .. } => {
                    is_video_path(rel_path)
                }
                LigmaDragItem::WorkItem { work_item_id } => {
                    *work_item_id != id_accept
                        && st.active_project.as_ref().is_some_and(|h| {
                            h.project
                                .work_items
                                .iter()
                                .find(|w| w.id == *work_item_id)
                                .is_some_and(|w| {
                                    matches!(
                                        w.kind,
                                        WorkItemKind::VideoGenerate | WorkItemKind::VideoConcat
                                    )
                                })
                        })
                }
                LigmaDragItem::Folder { .. }
                | LigmaDragItem::MultiAssets { .. }
                | LigmaDragItem::MultiOutputs { .. } => false,
            }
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
                    WorkItemKind::VideoGenerate | WorkItemKind::VideoConcat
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
                s.mutate_work_item_autosave(&id_up, |wi| {
                    let role = workspace::default_chain_role(wi);
                    let next = WorkInput::WorkItemOutput {
                        work_item_id: up_id,
                        role,
                    };
                    wi.inputs.clear();
                    wi.input_descriptions.clear();
                    wi.input_description_hashes.clear();
                    wi.inputs.push(next);
                });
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
    let state_word = if expanded { "expanded" } else { "collapsed" };

    let header = tip(
        el().key(format!("pp-sec-toggle-{section_id}"))
            .role("button")
            .label(format!("{title} section ({state_word})"))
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
                        el().shrink()
                            .min_w(0.0)
                            .px(6.0)
                            .py(2.0)
                            .radius(4.0)
                            .fill(if active {
                                accent.alpha(0.16)
                            } else {
                                t.control_track
                            })
                            .child(
                                text(status_badge)
                                    .shrink()
                                    .min_w(0.0)
                                    .font(type_::MONO_CAPTION)
                                    .color(if active { accent } else { t.text_secondary })
                                    .truncate(),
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
            .child(text(label).w(LABEL_W).font(type_::LABEL).color(t.text))
            .child(strip),
        tips,
        tooltip,
    )
}

#[allow(clippy::too_many_arguments)]
fn pill_button(
    key: impl Into<String>,
    a11y_label: impl Into<String>,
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
            .label(a11y_label.into())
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
