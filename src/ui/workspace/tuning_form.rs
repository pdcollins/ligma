//! Simple Model Tuning form for Image, Video, and Video Concat work items.

use std::path::PathBuf;

use rune::tok::{self, Theme, radius, type_};
use rune::{
    Color, Cursor, El, PayloadHoverPhase, ScrollSpec, Tx, col, el, hairline, icon, row, text,
    text_input,
};

use crate::hf::cache::{self, ModelCategory};
use crate::icons::{ICON_LANDSCAPE, ICON_PORTRAIT, ICON_REFRESH, ICON_SQUARE};
use crate::models::model_option_tooltip;
use crate::project::{InputRole, ModelAdapter, PromptFormat, WorkInput, WorkItemKind};
use crate::ui::widgets::{
    secondary_button_tx, section_header_with_help, simple_dropdown, simple_field_row,
    simple_slider_row, simple_toggle_row, tip,
};
use crate::workspace::{self, AspectPreset, SizePreset};
use crate::{LigmaDragItem, State};

pub(super) fn simple_tuning_view(s: &State, item_id: &str, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let Some(handle) = &s.active_project else {
        return col();
    };
    let Some(item) = handle.project.work_items.iter().find(|w| w.id == item_id) else {
        return col();
    };
    let caps = item.adapter.capabilities(&item.model_id);
    let llm_enabled = handle.project.system.local_llm.enabled;
    let id_for_cb = item.id.clone();

    let target_cat = match item.kind {
        WorkItemKind::ImageGenerate => Some(ModelCategory::ImageGeneration),
        WorkItemKind::VideoGenerate => Some(ModelCategory::VideoGeneration),
        WorkItemKind::AudioGenerate => Some(ModelCategory::AudioGeneration),
        WorkItemKind::VideoConcat => None,
    };

    let eff_models = s.effective_cached_models();
    let mut model_opts: Vec<(String, String, String)> = Vec::new();
    if let Some(cat) = target_cat {
        for m in eff_models.iter().filter(|m| {
            m.supports_category(cat)
                && m.supported
                && (item.kind != WorkItemKind::AudioGenerate
                    || m.detected_adapter
                        .map(|a| a.is_valid_for_kind(WorkItemKind::AudioGenerate))
                        .unwrap_or_else(|| {
                            ModelAdapter::infer_for_audio_model(&m.repo_id)
                                .is_valid_for_kind(WorkItemKind::AudioGenerate)
                        }))
        }) {
            model_opts.push((
                m.repo_id.clone(),
                format!("{} ({})", m.repo_id, cache::format_bytes(m.size_bytes)),
                model_option_tooltip(&m.repo_id, m.size_bytes),
            ));
        }
        let curated: &[&str] = match cat {
            ModelCategory::ImageGeneration => &[
                "black-forest-labs/FLUX.2-klein-9b-kv",
                "black-forest-labs/FLUX.2-klein-4B",
                "black-forest-labs/FLUX.1-dev",
                "black-forest-labs/FLUX.1-schnell",
                "black-forest-labs/FLUX.1-Kontext-dev",
                "black-forest-labs/FLUX.2-dev",
                "Tongyi-MAI/Z-Image-Turbo",
                "Tongyi-MAI/Z-Image",
                "Qwen/Qwen-Image-2.1",
                "Qwen/Qwen-Image-2512",
                "Qwen/Qwen-Image-Edit-2511",
                "ideogram-ai/Ideogram-4.6-dev",
                "stabilityai/stable-diffusion-xl-base-1.0",
                "stabilityai/stable-diffusion-3.5-large",
                "stabilityai/stable-diffusion-3.5-medium",
                "stable-diffusion-v1-5/stable-diffusion-v1-5",
                "HiDream-ai/HiDream-I1-Full",
            ],
            ModelCategory::VideoGeneration => &[
                "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
                "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
                "MiniMaxAI/MiniMax-H3",
                "Lightricks/LTX-2.5-Diffusers",
                "diffusers/LTX-2.3-Diffusers",
                "Lightricks/LTX-Video",
                "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v",
                "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_i2v",
                "zai-org/CogVideoX-5b",
                "zai-org/CogVideoX-5b-I2V",
            ],
            ModelCategory::AudioGeneration => &[
                "cvssp/audioldm2-large",
                "cvssp/audioldm2",
                "cvssp/audioldm2-music",
                "ucsd-reach/musicldm",
                "stabilityai/stable-audio-open-1.0",
                "stabilityai/stable-audio-open-small",
                "facebook/musicgen-stereo-medium",
                "facebook/musicgen-stereo-large",
                "facebook/musicgen-small",
                "facebook/musicgen-stereo-melody",
                "hkchengrex/MMAudio",
                "tencent/HunyuanVideo-Foley",
                "declare-lab/TangoFlux",
                "suno/bark-small",
                "suno/bark",
            ],
            _ => &[],
        };
        for repo in curated {
            if !model_opts.iter().any(|(id, _, _)| id == repo) {
                model_opts.push((
                    (*repo).to_owned(),
                    (*repo).to_owned(),
                    model_option_tooltip(repo, 0),
                ));
            }
        }
        model_opts.push((
            "mock/test".to_owned(),
            "mock/test (Offline Mock)".to_owned(),
            model_option_tooltip("mock/test", 0),
        ));
    }

    let mut form = col()
        .key("simple-tuning-config")
        .grow(1.0)
        .w_full()
        .min_h(0.0)
        .scroll(ScrollSpec::default())
        .padding(12.0)
        .gap(10.0)
        .child(section_header_with_help(
            format!("MODEL & OUTPUT ({})", item.kind.badge()),
            "models",
            "Open Knowledge Base: Supported Models Deep Dive (FLUX, Ideogram 4.6, Qwen-Image, Z-Image, SDXL/3.5/1.5, HiDream-I1, Wan 2.2, LTX, HunyuanVideo, CogVideoX)",
            tips,
            t,
            accent,
        ));

    if item.kind != WorkItemKind::VideoConcat {
        let id_model = id_for_cb.clone();
        form = form.child(simple_dropdown(
            "wi-model",
            "Model",
            "Pick any installed or supported model — ligma automatically chooses the matching Python diffusion pipeline and resets model-specific defaults (hover options for details)",
            item.model_id.clone(),
            model_opts,
            s.open_dropdown.as_deref() == Some("wi-model"),
            tips,
            t,
            accent,
            move |s, val| {
                let detected = s
                    .effective_cached_models()
                    .iter()
                    .find(|m| m.repo_id == val)
                    .and_then(|m| m.detected_adapter);
                if let Some(h) = s.active_project.as_mut()
                    && let Some(wi) = h.project.work_items.iter_mut().find(|w| w.id == id_model)
                {
                    wi.select_model(val, detected);
                    s.sync_simple_edits_from_selection();
                    s.sync_json_editor_from_selection();
                    s.mark_project_dirty();
                    s.schedule_autosave();
                }
            },
        ));

        if caps.uses_gguf_file {
            let gguf_opts: Vec<(String, String, String)> = eff_models
                .iter()
                .find(|m| m.repo_id == item.model_id)
                .map(|m| {
                    let mut v = vec![(
                        String::new(),
                        "Auto-select GGUF".to_owned(),
                        "Automatically chooses the first compatible .gguf transformer file in the cached model.".to_owned(),
                    )];
                    v.extend(m.gguf_files.iter().map(|f| {
                        (
                            f.clone(),
                            f.clone(),
                            format!("Load quantized GGUF weight `{f}` (Q4_K_M is the recommended 12 GB floor; Q6_K/Q8_0 for 24+ GB)."),
                        )
                    }));
                    v
                })
                .unwrap_or_default();
            if !gguf_opts.is_empty() {
                let id_gguf = id_for_cb.clone();
                let cur_gguf = item
                    .tuning
                    .gguf_file
                    .clone()
                    .unwrap_or_else(|| "Auto-select GGUF".to_owned());
                form = form.child(simple_dropdown(
                    "wi-gguf",
                    "GGUF File",
                    "Select which quantized .gguf weight file to load from this cached repository",
                    cur_gguf,
                    gguf_opts,
                    s.open_dropdown.as_deref() == Some("wi-gguf"),
                    tips,
                    t,
                    accent,
                    move |s, val| {
                        if let Some(h) = s.active_project.as_mut()
                            && let Some(wi) =
                                h.project.work_items.iter_mut().find(|w| w.id == id_gguf)
                        {
                            wi.tuning.gguf_file = (!val.is_empty()).then_some(val);
                            s.sync_json_editor_from_selection();
                            s.mark_project_dirty();
                        }
                    },
                ));
            }
        }
    }

    if caps.uses_prompt_format {
        let id_pf = id_for_cb.clone();
        form = form.child(simple_dropdown(
            "wi-prompt-format",
            "Prompt Format",
            "Ideogram 4.6 supports both natural language and structured JSON layout prompts (hover options for details)",
            item.prompt_format.label().to_owned(),
            vec![
                (
                    "plain".to_owned(),
                    PromptFormat::Plain.label().to_owned(),
                    "Natural English description with exact quoted text for typography. Best for quick exploration.".to_owned(),
                ),
                (
                    "ideogram_json".to_owned(),
                    PromptFormat::IdeogramJson.label().to_owned(),
                    "Structured Ideogram 4.6 JSON with 0–1000 bbox grid for precise multi-object & text placement (pairs great with Local LLM Prompt Expansion!).".to_owned(),
                ),
            ],
            s.open_dropdown.as_deref() == Some("wi-prompt-format"),
            tips,
            t,
            accent,
            move |s, val| {
                if let Some(h) = s.active_project.as_mut()
                    && let Some(wi) = h.project.work_items.iter_mut().find(|w| w.id == id_pf)
                {
                    let next_fmt = if val == "ideogram_json" {
                        PromptFormat::IdeogramJson
                    } else {
                        PromptFormat::Plain
                    };
                    if wi.prompt_format != next_fmt {
                        wi.prompt_format = next_fmt;
                        wi.expanded_prompt = None;
                        wi.expanded_negative_prompt = None;
                        wi.expanded_source_hash = None;
                    }
                    s.sync_json_editor_from_selection();
                    s.mark_project_dirty();
                    s.schedule_autosave();
                }
            },
        ));
    }

    if caps.uses_prompt {
        let id_exp = id_for_cb.clone();
        let adapter_name = item.adapter.label();
        let exp_tip = if llm_enabled {
            format!(
                "When queued and run, llama-server autotunes this prompt using the packaged {adapter_name} prompting guide and saves the result in Expanded Prompt while keeping your original prompt verbatim."
            )
        } else {
            format!(
                "Autotune prompt for {adapter_name} at run time via Local LLM (enable Local LLM in the Work Items bar or System Config first)."
            )
        };
        form = form.child(simple_toggle_row(
            "wi-expand-prompt",
            "wi-expand-prompt-knob",
            "Prompt Expansion",
            exp_tip,
            item.expand_prompt,
            tips,
            t,
            accent,
            move |s| {
                s.mutate_work_item_autosave(&id_exp, |wi| {
                    wi.expand_prompt = !wi.expand_prompt;
                });
            },
        ));

        if caps.uses_negative_prompt && item.expand_prompt {
            let id_exp_neg = id_for_cb.clone();
            form = form.child(simple_toggle_row(
                "wi-expand-neg-prompt",
                "wi-expand-neg-prompt-knob",
                "Auto-generate Negative Prompt",
                "Ask the local LLM to also craft a model-tailored negative prompt derived from your positive prompt (saved in Expanded Negative Prompt)",
                item.expand_negative_prompt,
                tips,
                t,
                accent,
                move |s| {
                    s.mutate_work_item_autosave(&id_exp_neg, |wi| {
                        wi.expand_negative_prompt = !wi.expand_negative_prompt;
                    });
                },
            ));
        }
    }

    form = form.child(simple_field_row(
        "wi-output-path",
        "Output Path",
        "Project-relative path where this work item's output image, video, or audio file will be saved",
        &s.simple_tuning.output_path,
        if item.kind == WorkItemKind::AudioGenerate {
            "outputs/audio-1.wav"
        } else {
            "outputs/shot-001.png"
        },
        tips,
        t,
        |s| &mut s.simple_tuning.output_path,
    ));

    if item.kind == WorkItemKind::AudioGenerate {
        let adapter = item.adapter;
        let id_seed = id_for_cb.clone();
        let seed_row = tip(
            row()
                .w_full()
                .items_center()
                .gap(8.0)
                .child(text("Seed").w(120.0).font(type_::LABEL).color(t.text))
                .child(
                    text_input(&s.simple_tuning.seed, type_::MONO_CAPTION)
                        .key("wi-seed")
                        .label("Audio RNG seed")
                        .grow(1.0)
                        .min_w(90.0)
                        .px(8.0)
                        .py(4.0)
                        .radius(radius::SM)
                        .fill(t.card)
                        .border(1.0, t.card_border)
                        .color(t.text)
                        .on_edit(|s: &mut State| &mut s.simple_tuning.seed)
                        .on_submit(|s: &mut State, _tx: &mut Tx| {
                            s.autosave_simple_tuning_from_edits()
                        }),
                )
                .child(tip(
                    el().key("wi-seed-refresh")
                        .role("button")
                        .label("Randomize seed")
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(8.0)
                        .py(4.0)
                        .radius(radius::SM)
                        .fill(t.control_track)
                        .hover_fill(t.hover)
                        .on_press(move |s: &mut State| {
                            let next_seed = workspace::random_valid_seed();
                            s.mutate_work_item_autosave(&id_seed, |wi| {
                                wi.tuning.seed = next_seed;
                            });
                        })
                        .child(
                            row()
                                .items_center()
                                .gap(4.0)
                                .child(icon(&ICON_REFRESH, 13.0).color(accent))
                                .child(text("Random").font(type_::MONO_CAPTION).color(t.text)),
                        ),
                    tips,
                    "Pick a random audio RNG seed and save immediately",
                )),
            tips,
            "Deterministic RNG seed for reproducible standalone audio synthesis",
        );

        form = form
            .child(hairline(t.separator))
            .child(section_header_with_help(
                "AUDIO PARAMETERS",
                "audio",
                "Open Knowledge Base: Audio Generation & Standalone Audio Work Items",
                tips,
                t,
                accent,
            ))
            .child(seed_row);

        // Duration (seconds) slider for standalone audio items
        let (d_min, d_max, d_def) = workspace::audio_duration_range(adapter, &item.model_id);
        let use_def_dur = item.tuning.duration_s.is_none();
        let cur_dur = item.tuning.duration_s.unwrap_or(d_def);
        let dur_out_of_range = !use_def_dur && (cur_dur < d_min || cur_dur > d_max);
        let id_dur_set = id_for_cb.clone();
        let id_dur_def = id_for_cb.clone();
        form = form.child(simple_slider_row(
            "wi-duration",
            "Duration (s)",
            "Target length of the generated audio clip in seconds (if a Video Clip input is attached for a V2A model, video duration is used)",
            cur_dur,
            d_min,
            d_max,
            0.5,
            false,
            use_def_dur,
            dur_out_of_range,
            format!("{d_def:.1}"),
            tips,
            t,
            accent,
            move |s: &mut State, v: f32| {
                let snapped = (v * 2.0).round() / 2.0;
                s.mutate_work_item_autosave(&id_dur_set, |wi| {
                    wi.tuning.duration_s = Some(snapped.clamp(d_min, d_max));
                });
            },
            Some(move |s: &mut State| {
                s.mutate_work_item_autosave(&id_dur_def, |wi| {
                    wi.tuning.duration_s = if wi.tuning.duration_s.is_some() {
                        None
                    } else {
                        Some(d_def)
                    };
                });
            }),
        ));

        if caps.uses_steps {
            let (st_min, st_max, st_def) = workspace::audio_steps_range(adapter, &item.model_id);
            let cur_steps = item.tuning.steps;
            let steps_out_of_range = cur_steps < st_min || cur_steps > st_max;
            let id_st_set = id_for_cb.clone();
            let id_st_def = id_for_cb.clone();
            form = form.child(simple_slider_row(
                "wi-steps",
                "Steps",
                "Denoising / flow-matching steps for this audio model",
                cur_steps as f32,
                st_min as f32,
                st_max as f32,
                1.0,
                true,
                cur_steps == st_def && !steps_out_of_range,
                steps_out_of_range,
                st_def.to_string(),
                tips,
                t,
                accent,
                move |s: &mut State, v: f32| {
                    let stepped = v.round().clamp(st_min as f32, st_max as f32) as u32;
                    s.mutate_work_item_autosave(&id_st_set, |wi| {
                        wi.tuning.steps = stepped;
                    });
                },
                Some(move |s: &mut State| {
                    s.mutate_work_item_autosave(&id_st_def, |wi| {
                        wi.tuning.steps = if wi.tuning.steps == st_def {
                            if st_def < st_max {
                                st_def + 5
                            } else {
                                st_def.saturating_sub(5).max(st_min)
                            }
                        } else {
                            st_def
                        };
                    });
                }),
            ));
        }
    }

    if caps.uses_seed_steps_size && item.kind != WorkItemKind::AudioGenerate {
        let adapter = item.adapter;
        let cur_w = item.tuning.width;
        let cur_h = item.tuning.height;
        let matched_preset = workspace::detect_dimension_preset(adapter, cur_w, cur_h);
        let active_aspect = matched_preset.map(|(a, _)| a);
        let active_size = matched_preset.map(|(_, sz)| sz);

        // Aspect Ratio radio buttons with icons (#14, #17)
        let mut aspect_row = row().items_center().flex_wrap().gap(5.0);
        for aspect in AspectPreset::ALL {
            let selected = active_aspect == Some(aspect);
            let target_size = active_size.unwrap_or(SizePreset::Medium);
            let (pw, ph) = workspace::dimensions_for_preset(adapter, aspect, target_size);
            let id_a = id_for_cb.clone();
            let ic = match aspect {
                AspectPreset::Landscape16x9 => &ICON_LANDSCAPE,
                AspectPreset::Portrait9x16 => &ICON_PORTRAIT,
                AspectPreset::Square1x1 => &ICON_SQUARE,
            };
            let key_name = match aspect {
                AspectPreset::Landscape16x9 => "wi-aspect-16x9",
                AspectPreset::Portrait9x16 => "wi-aspect-9x16",
                AspectPreset::Square1x1 => "wi-aspect-1x1",
            };
            aspect_row = aspect_row.child(tip(
                el().key(key_name)
                    .role("radio")
                    .checked(selected)
                    .label(aspect.label())
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .px(8.0)
                    .py(4.0)
                    .radius(radius::SM)
                    .fill(if selected { accent } else { t.control_track })
                    .hover_fill(if selected { accent } else { t.hover })
                    .on_press(move |s: &mut State| {
                        s.mutate_work_item_autosave(&id_a, |wi| {
                            wi.tuning.width = pw;
                            wi.tuning.height = ph;
                        });
                    })
                    .child(
                        row()
                            .items_center()
                            .gap(5.0)
                            .child(icon(ic, 13.0).color(if selected {
                                Color::WHITE
                            } else {
                                t.text_secondary
                            }))
                            .child(
                                text(aspect.label())
                                    .font(type_::MONO_CAPTION)
                                    .color(if selected { Color::WHITE } else { t.text }),
                            ),
                    ),
                tips,
                format!(
                    "Set {} aspect ratio ({pw}×{ph} for {} {})",
                    aspect.label(),
                    adapter.label(),
                    target_size.label()
                ),
            ));
        }

        // Size radio buttons (Small / Medium / Large) (#14, #17)
        let mut size_row = row().items_center().flex_wrap().gap(5.0);
        for sz in SizePreset::ALL {
            let selected = active_size == Some(sz);
            let target_aspect =
                active_aspect.unwrap_or(if item.kind == WorkItemKind::VideoGenerate {
                    AspectPreset::Portrait9x16
                } else {
                    AspectPreset::Square1x1
                });
            let (pw, ph) = workspace::dimensions_for_preset(adapter, target_aspect, sz);
            let id_sz = id_for_cb.clone();
            let key_name = match sz {
                SizePreset::Small => "wi-size-small",
                SizePreset::Medium => "wi-size-medium",
                SizePreset::Large => "wi-size-large",
            };
            size_row = size_row.child(tip(
                el().key(key_name)
                    .role("radio")
                    .checked(selected)
                    .label(sz.label())
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .px(9.0)
                    .py(4.0)
                    .radius(radius::SM)
                    .fill(if selected { accent } else { t.control_track })
                    .hover_fill(if selected { accent } else { t.hover })
                    .on_press(move |s: &mut State| {
                        s.mutate_work_item_autosave(&id_sz, |wi| {
                            wi.tuning.width = pw;
                            wi.tuning.height = ph;
                        });
                    })
                    .child(
                        text(format!("{} ({pw}×{ph})", sz.label()))
                            .font(type_::MONO_CAPTION)
                            .color(if selected { Color::WHITE } else { t.text }),
                    ),
                tips,
                format!(
                    "Set {} resolution ({pw}×{ph}) tuned for {} on mid-range GPUs",
                    sz.label(),
                    adapter.label()
                ),
            ));
        }

        // Exact Width / Height row (right-aligned to match all other controls; manual edits deselect preset radios & autosave)
        let wh_row = row()
            .w_full()
            .justify_between()
            .items_center()
            .gap(8.0)
            .child(text("Width × Height").font(type_::LABEL).color(t.text))
            .child(
                row()
                    .items_center()
                    .gap(6.0)
                    .child(
                        text_input(&s.simple_tuning.width, type_::MONO_CAPTION)
                            .key("wi-width")
                            .label("Output width in pixels")
                            .w(78.0)
                            .px(8.0)
                            .py(4.0)
                            .radius(radius::SM)
                            .fill(t.card)
                            .border(1.0, t.card_border)
                            .color(t.text)
                            .on_edit(|s: &mut State| &mut s.simple_tuning.width)
                            .on_submit(|s: &mut State, _tx: &mut Tx| {
                                s.autosave_simple_tuning_from_edits()
                            }),
                    )
                    .child(text("×").font(type_::LABEL).color(t.text_secondary))
                    .child(
                        text_input(&s.simple_tuning.height, type_::MONO_CAPTION)
                            .key("wi-height")
                            .label("Output height in pixels")
                            .w(78.0)
                            .px(8.0)
                            .py(4.0)
                            .radius(radius::SM)
                            .fill(t.card)
                            .border(1.0, t.card_border)
                            .color(t.text)
                            .on_edit(|s: &mut State| &mut s.simple_tuning.height)
                            .on_submit(|s: &mut State, _tx: &mut Tx| {
                                s.autosave_simple_tuning_from_edits()
                            }),
                    )
                    .child(tip(
                        el().key("wi-wh-apply")
                            .role("button")
                            .label("Apply custom dimensions")
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .px(7.0)
                            .py(4.0)
                            .radius(4.0)
                            .fill(t.control_track)
                            .hover_fill(t.hover)
                            .on_press(|s: &mut State| s.autosave_simple_tuning_from_edits())
                            .child(text("Set").font(type_::MONO_CAPTION).color(t.text)),
                        tips,
                        "Apply custom width/height (press Enter in either field or click Set)",
                    )),
            );

        // Seed row with Refresh randomizer button (#14)
        let id_seed = id_for_cb.clone();
        let seed_row = tip(
            row()
                .w_full()
                .items_center()
                .gap(8.0)
                .child(text("Seed").w(120.0).font(type_::LABEL).color(t.text))
                .child(
                    text_input(&s.simple_tuning.seed, type_::MONO_CAPTION)
                        .key("wi-seed")
                        .label("RNG seed")
                        .grow(1.0)
                        .min_w(90.0)
                        .px(8.0)
                        .py(4.0)
                        .radius(radius::SM)
                        .fill(t.card)
                        .border(1.0, t.card_border)
                        .color(t.text)
                        .on_edit(|s: &mut State| &mut s.simple_tuning.seed)
                        .on_submit(|s: &mut State, _tx: &mut Tx| {
                            s.autosave_simple_tuning_from_edits()
                        }),
                )
                .child(tip(
                    el().key("wi-seed-refresh")
                        .role("button")
                        .label("Randomize seed")
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(8.0)
                        .py(4.0)
                        .radius(radius::SM)
                        .fill(t.control_track)
                        .hover_fill(t.hover)
                        .on_press(move |s: &mut State| {
                            let next_seed = workspace::random_valid_seed();
                            s.mutate_work_item_autosave(&id_seed, |wi| {
                                wi.tuning.seed = next_seed;
                            });
                        })
                        .child(
                            row()
                                .items_center()
                                .gap(4.0)
                                .child(icon(&ICON_REFRESH, 13.0).color(accent))
                                .child(text("Random").font(type_::MONO_CAPTION).color(t.text)),
                        ),
                    tips,
                    "Pick a random valid seed (1 to 2,147,483,647) and save immediately",
                )),
            tips,
            "Deterministic RNG seed for reproducible outputs. Press Enter to apply a custom seed or click Random.",
        );

        // Steps slider (#16)
        let (st_min, st_max, st_def) = workspace::steps_range(adapter);
        let cur_steps = item.tuning.steps;
        let steps_out_of_range = cur_steps < st_min || cur_steps > st_max;
        let id_steps_set = id_for_cb.clone();
        let id_steps_def = id_for_cb.clone();
        let steps_slider = simple_slider_row(
            "wi-steps",
            "Steps",
            "Number of denoising inference steps (snaps to integers for this model's recommended range)",
            cur_steps as f32,
            st_min as f32,
            st_max as f32,
            1.0,
            true,
            cur_steps == st_def && !steps_out_of_range,
            steps_out_of_range,
            st_def.to_string(),
            tips,
            t,
            accent,
            move |s: &mut State, v: f32| {
                let stepped = v.round().clamp(st_min as f32, st_max as f32) as u32;
                s.mutate_work_item_autosave(&id_steps_set, |wi| {
                    wi.tuning.steps = stepped;
                });
            },
            Some(move |s: &mut State| {
                s.mutate_work_item_autosave(&id_steps_def, |wi| {
                    if wi.tuning.steps == st_def {
                        // Stepping off default by +1 (or -1 if at max) enables manual slider immediately.
                        wi.tuning.steps = if st_def < st_max {
                            st_def + 1
                        } else {
                            st_def.saturating_sub(1).max(st_min)
                        };
                    } else {
                        wi.tuning.steps = st_def;
                    }
                });
            }),
        );

        form = form
            .child(hairline(t.separator))
            .child(section_header_with_help(
                "GENERATION PARAMETERS",
                "diffusion",
                "Open Knowledge Base: How Diffusion & Generation Work (steps, CFG, flow shift, schedulers, seeds)",
                tips,
                t,
                accent,
            ))
            .child(
                row()
                    .w_full()
                    .flex_wrap()
                    .justify_between()
                    .items_center()
                    .gap(8.0)
                    .child(text("Aspect Ratio").w(120.0).font(type_::LABEL).color(t.text))
                    .child(aspect_row),
            )
            .child(
                row()
                    .w_full()
                    .flex_wrap()
                    .justify_between()
                    .items_center()
                    .gap(8.0)
                    .child(text("Output Size").w(120.0).font(type_::LABEL).color(t.text))
                    .child(size_row),
            )
            .child(wh_row)
            .child(seed_row)
            .child(steps_slider);
    }

    if caps.uses_guidance_scale {
        let (g_min, g_max, g_def) = if item.kind == WorkItemKind::AudioGenerate {
            workspace::audio_guidance_range(item.adapter, &item.model_id)
        } else {
            workspace::guidance_range(item.adapter)
        };
        let use_def = item.tuning.guidance_scale.is_none();
        let cur_g = item.tuning.guidance_scale.unwrap_or(g_def);
        let out_of_range = !use_def && (cur_g < g_min || cur_g > g_max);
        let id_g_set = id_for_cb.clone();
        let id_g_def = id_for_cb.clone();
        form = form.child(simple_slider_row(
            "wi-guidance",
            "Guidance Scale",
            "Classifier-free guidance strength (snaps to 0.1; higher follows prompt more strictly)",
            cur_g,
            g_min,
            g_max,
            0.1,
            false,
            use_def,
            out_of_range,
            format!("{g_def:.1}"),
            tips,
            t,
            accent,
            move |s: &mut State, v: f32| {
                let snapped = workspace::round_tenth(v);
                s.mutate_work_item_autosave(&id_g_set, |wi| {
                    wi.tuning.guidance_scale = Some(snapped);
                });
            },
            Some(move |s: &mut State| {
                s.mutate_work_item_autosave(&id_g_def, |wi| {
                    wi.tuning.guidance_scale = if wi.tuning.guidance_scale.is_some() {
                        None
                    } else {
                        Some(g_def)
                    };
                });
            }),
        ));
    }
    if item.kind == WorkItemKind::AudioGenerate {
        if caps.uses_audio_temperature {
            let (t_min, t_max, t_def) = workspace::audio_temperature_range(item.adapter);
            let use_def = item.tuning.temperature.is_none();
            let cur_t = item.tuning.temperature.unwrap_or(t_def);
            let out_of_range = !use_def && (cur_t < t_min || cur_t > t_max);
            let id_t_set = id_for_cb.clone();
            let id_t_def = id_for_cb.clone();
            form = form.child(simple_slider_row(
                "wi-audio-temp",
                "Temperature",
                "Autoregressive token sampling temperature (higher = more musical/vocal variation, lower = steadier)",
                cur_t,
                t_min,
                t_max,
                0.05,
                false,
                use_def,
                out_of_range,
                format!("{t_def:.2}"),
                tips,
                t,
                accent,
                move |s: &mut State, v: f32| {
                    let snapped = (v * 20.0).round() / 20.0;
                    s.mutate_work_item_autosave(&id_t_set, |wi| {
                        wi.tuning.temperature = Some(snapped);
                    });
                },
                Some(move |s: &mut State| {
                    s.mutate_work_item_autosave(&id_t_def, |wi| {
                        wi.tuning.temperature = if wi.tuning.temperature.is_some() {
                            None
                        } else {
                            Some(t_def)
                        };
                    });
                }),
            ));
        }
        if caps.uses_audio_top_k {
            let (k_min, k_max, k_def) = workspace::audio_top_k_range();
            let use_def = item.tuning.top_k.is_none();
            let cur_k = item.tuning.top_k.unwrap_or(k_def);
            let out_of_range = !use_def && (cur_k < k_min || cur_k > k_max);
            let id_k_set = id_for_cb.clone();
            let id_k_def = id_for_cb.clone();
            form = form.child(simple_slider_row(
                "wi-audio-topk",
                "Top-K",
                "Limits MusicGen token sampling to the top-K most probable audio codebook tokens",
                cur_k as f32,
                k_min as f32,
                k_max as f32,
                10.0,
                true,
                use_def,
                out_of_range,
                k_def.to_string(),
                tips,
                t,
                accent,
                move |s: &mut State, v: f32| {
                    let snapped = ((v / 10.0).round() as u32 * 10).clamp(k_min, k_max);
                    s.mutate_work_item_autosave(&id_k_set, |wi| {
                        wi.tuning.top_k = Some(snapped);
                    });
                },
                Some(move |s: &mut State| {
                    s.mutate_work_item_autosave(&id_k_def, |wi| {
                        wi.tuning.top_k = if wi.tuning.top_k.is_some() {
                            None
                        } else {
                            Some(k_def)
                        };
                    });
                }),
            ));
        }
        if caps.uses_audio_strength {
            let use_def = item.tuning.audio_strength.is_none();
            let cur_as = item.tuning.audio_strength.unwrap_or(0.75);
            let out_of_range = !use_def && !(0.05..=1.0).contains(&cur_as);
            let id_as_set = id_for_cb.clone();
            let id_as_def = id_for_cb.clone();
            form = form.child(simple_slider_row(
                "wi-audio-strength",
                "Ref Strength",
                "Conditioning influence when an Audio Reference is attached (Stable Audio Open / MusicGen-Melody)",
                cur_as,
                0.05,
                1.0,
                0.05,
                false,
                use_def,
                out_of_range,
                "0.75".to_owned(),
                tips,
                t,
                accent,
                move |s: &mut State, v: f32| {
                    let snapped = (v * 20.0).round() / 20.0;
                    s.mutate_work_item_autosave(&id_as_set, |wi| {
                        wi.tuning.audio_strength = Some(snapped);
                    });
                },
                Some(move |s: &mut State| {
                    s.mutate_work_item_autosave(&id_as_def, |wi| {
                        wi.tuning.audio_strength = if wi.tuning.audio_strength.is_some() {
                            None
                        } else {
                            Some(0.75)
                        };
                    });
                }),
            ));
        }
        if caps.uses_voice_preset {
            let id_vp = id_for_cb.clone();
            let cur_vp = item
                .tuning
                .voice_preset
                .clone()
                .unwrap_or_else(|| "Auto (Model Default)".to_owned());
            let vp_opts: Vec<(String, String, String)> = workspace::bark_voice_presets()
                .iter()
                .map(|(v, lbl, tip_s)| ((*v).to_owned(), (*lbl).to_owned(), (*tip_s).to_owned()))
                .collect();
            form = form.child(simple_dropdown(
                "wi-audio-voice",
                "Voice Preset",
                "Speaker timbre preset for Suno Bark narration/speech synthesis",
                cur_vp,
                vp_opts,
                s.open_dropdown.as_deref() == Some("wi-audio-voice"),
                tips,
                t,
                accent,
                move |s, val| {
                    s.mutate_work_item_autosave(&id_vp, |wi| {
                        wi.tuning.voice_preset = (!val.is_empty()).then_some(val);
                    });
                },
            ));
        }
    }

    if caps.uses_guidance_scale_2 {
        let use_def = item.tuning.guidance_scale_2.is_none();
        let cur_g2 = item.tuning.guidance_scale_2.unwrap_or(3.5);
        let out_of_range = !use_def && !(1.0..=10.0).contains(&cur_g2);
        let id_g2_set = id_for_cb.clone();
        let id_g2_def = id_for_cb.clone();
        form = form.child(simple_slider_row(
            "wi-guidance-2",
            "Guidance Scale 2",
            "Low-noise transformer guidance scale used by dual-stage Wan 2.2 14B models",
            cur_g2,
            1.0,
            10.0,
            0.1,
            false,
            use_def,
            out_of_range,
            "3.5".to_owned(),
            tips,
            t,
            accent,
            move |s: &mut State, v: f32| {
                let snapped = workspace::round_tenth(v);
                s.mutate_work_item_autosave(&id_g2_set, |wi| {
                    wi.tuning.guidance_scale_2 = Some(snapped);
                });
            },
            Some(move |s: &mut State| {
                s.mutate_work_item_autosave(&id_g2_def, |wi| {
                    wi.tuning.guidance_scale_2 = if wi.tuning.guidance_scale_2.is_some() {
                        None
                    } else {
                        Some(3.5)
                    };
                });
            }),
        ));
    }
    if caps.uses_true_cfg_scale {
        let (tc_min, tc_max, tc_def) = workspace::true_cfg_range();
        let use_def = item.tuning.true_cfg_scale.is_none();
        let cur_tc = item.tuning.true_cfg_scale.unwrap_or(tc_def);
        let out_of_range = !use_def && (cur_tc < tc_min || cur_tc > tc_max);
        let id_tc_set = id_for_cb.clone();
        let id_tc_def = id_for_cb.clone();
        form = form.child(simple_slider_row(
            "wi-true-cfg",
            "True CFG Scale",
            "Qwen-Image-Edit true classifier-free guidance scale (recommended ~4.0 alongside negative prompt)",
            cur_tc,
            tc_min,
            tc_max,
            0.1,
            false,
            use_def,
            out_of_range,
            format!("{tc_def:.1}"),
            tips,
            t,
            accent,
            move |s: &mut State, v: f32| {
                let snapped = workspace::round_tenth(v);
                s.mutate_work_item_autosave(&id_tc_set, |wi| {
                    wi.tuning.true_cfg_scale = Some(snapped);
                });
            },
            Some(move |s: &mut State| {
                s.mutate_work_item_autosave(&id_tc_def, |wi| {
                    wi.tuning.true_cfg_scale = if wi.tuning.true_cfg_scale.is_some() {
                        None
                    } else {
                        Some(tc_def)
                    };
                });
            }),
        ));
    }
    if caps.uses_flow_shift {
        let (fs_min, fs_max, fs_def) = workspace::flow_shift_range(item.adapter);
        let use_def = item.tuning.flow_shift.is_none();
        let cur_fs = item.tuning.flow_shift.unwrap_or(fs_def);
        let out_of_range = !use_def && (cur_fs < fs_min || cur_fs > fs_max);
        let id_fs_set = id_for_cb.clone();
        let id_fs_def = id_for_cb.clone();
        form = form.child(simple_slider_row(
            "wi-flow-shift",
            "Flow Shift",
            "Wan 2.2 UniPC/FlowMatch timestep shift (3.0–3.5 for 480p/5B, 5.0 for 720p/14B)",
            cur_fs,
            fs_min,
            fs_max,
            0.1,
            false,
            use_def,
            out_of_range,
            format!("{fs_def:.1}"),
            tips,
            t,
            accent,
            move |s: &mut State, v: f32| {
                let snapped = workspace::round_tenth(v);
                s.mutate_work_item_autosave(&id_fs_set, |wi| {
                    wi.tuning.flow_shift = Some(snapped);
                });
            },
            Some(move |s: &mut State| {
                s.mutate_work_item_autosave(&id_fs_def, |wi| {
                    wi.tuning.flow_shift = if wi.tuning.flow_shift.is_some() {
                        None
                    } else {
                        Some(fs_def)
                    };
                });
            }),
        ));
    }
    if caps.uses_strength {
        let (st_min, st_max, st_def) = workspace::strength_range();
        let use_def = item.tuning.strength.is_none();
        let cur_st = item.tuning.strength.unwrap_or(st_def);
        let out_of_range = !use_def && (cur_st < st_min || cur_st > st_max);
        let id_st_set = id_for_cb.clone();
        let id_st_def = id_for_cb.clone();
        form = form.child(simple_slider_row(
            "wi-strength",
            "Img2Img Strength",
            "Denoising strength when a Reference image is attached (0.1 = preserve reference closely, 0.75 = balanced restyle, 1.0 = full re-imagination). Ignored for text-only T2I.",
            cur_st,
            st_min,
            st_max,
            0.05,
            false,
            use_def,
            out_of_range,
            format!("{st_def:.2}"),
            tips,
            t,
            accent,
            move |s: &mut State, v: f32| {
                let snapped = (v * 20.0).round() / 20.0;
                s.mutate_work_item_autosave(&id_st_set, |wi| {
                    wi.tuning.strength = Some(snapped);
                });
            },
            Some(move |s: &mut State| {
                s.mutate_work_item_autosave(&id_st_def, |wi| {
                    wi.tuning.strength = if wi.tuning.strength.is_some() {
                        None
                    } else {
                        Some(st_def)
                    };
                });
            }),
        ));
    }
    if caps.uses_scheduler {
        let id_sched = id_for_cb.clone();
        let is_classic_sd = matches!(item.adapter, ModelAdapter::Sdxl | ModelAdapter::Sd15);
        let default_sched = if is_classic_sd { "dpmpp_2m" } else { "unipc" };
        let cur_sched = item
            .tuning
            .scheduler
            .clone()
            .unwrap_or_else(|| default_sched.to_owned());
        let sched_opts = if is_classic_sd {
            vec![
                (
                    "dpmpp_2m".to_owned(),
                    "DPM++ 2M Karras".to_owned(),
                    "Crisp, fast-converging multistep solver widely favored for SDXL and SD 1.5 (20–35 steps).".to_owned(),
                ),
                (
                    "euler_a".to_owned(),
                    "Euler Ancestral".to_owned(),
                    "Stochastic ancestral sampler producing softer, creative variations across steps.".to_owned(),
                ),
                (
                    "unipc".to_owned(),
                    "UniPC Multistep".to_owned(),
                    "Fast predictor-corrector solver that converges cleanly in 15–25 steps.".to_owned(),
                ),
                (
                    "euler".to_owned(),
                    "Euler Discrete".to_owned(),
                    "Deterministic first-order ODE sampler.".to_owned(),
                ),
                (
                    String::new(),
                    "Pipeline Default".to_owned(),
                    "Leaves whatever scheduler is configured in the checkpoint's model_index.json untouched.".to_owned(),
                ),
            ]
        } else {
            vec![
                (
                    "unipc".to_owned(),
                    "UniPC Multistep".to_owned(),
                    "Recommended default for Wan 2.2: predictor-corrector multistep solver that converges smoothly in 25–40 steps.".to_owned(),
                ),
                (
                    "flow_match_euler".to_owned(),
                    "FlowMatch Euler".to_owned(),
                    "First-order Euler ODE solver: simple and deterministic; pairs well with higher step counts or distilled LoRAs.".to_owned(),
                ),
                (
                    String::new(),
                    "Pipeline Default".to_owned(),
                    "Leaves whatever scheduler is configured in the checkpoint's model_index.json untouched.".to_owned(),
                ),
            ]
        };
        form = form.child(simple_dropdown(
            "wi-scheduler",
            "Scheduler",
            "Denoising sampler algorithm for this model (hover options to compare)",
            cur_sched,
            sched_opts,
            s.open_dropdown.as_deref() == Some("wi-scheduler"),
            tips,
            t,
            accent,
            move |s, val| {
                s.mutate_work_item_autosave(&id_sched, |wi| {
                    wi.tuning.scheduler = (!val.is_empty()).then_some(val);
                });
            },
        ));
    }
    if caps.uses_video_timing {
        let id_drop = id_for_cb.clone();
        let timing_spec = workspace::video_timing_spec(item.adapter);
        let cur_frames = item.tuning.num_frames.unwrap_or(timing_spec.default_frames);
        let cur_fps = item.tuning.fps.unwrap_or(timing_spec.default_fps);

        let mut frame_pills = row().items_center().flex_wrap().gap(5.0);
        for &(f, dur) in timing_spec.frame_presets {
            let active = cur_frames == f;
            let id_f = id_for_cb.clone();
            frame_pills = frame_pills.child(
                el().key(format!("wi-frames-{f}"))
                    .role("radio")
                    .checked(active)
                    .label(format!("{f} frames"))
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .px(8.0)
                    .py(3.0)
                    .radius(4.0)
                    .fill(if active { accent } else { t.control_track })
                    .hover_fill(if active { accent } else { t.hover })
                    .on_press(move |s: &mut State| {
                        s.mutate_work_item_autosave(&id_f, |wi| {
                            wi.tuning.num_frames = Some(f);
                        });
                    })
                    .child(
                        text(format!("{f} ({dur})"))
                            .font(type_::MONO_CAPTION)
                            .color(if active { Color::WHITE } else { t.text }),
                    ),
            );
        }

        let mut fps_pills = row().items_center().gap(5.0);
        for &fps_v in timing_spec.fps_presets {
            let active = cur_fps == fps_v;
            let id_fps = id_for_cb.clone();
            fps_pills = fps_pills.child(
                el().key(format!("wi-fps-{fps_v}"))
                    .role("radio")
                    .checked(active)
                    .label(format!("{fps_v} fps"))
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .px(9.0)
                    .py(3.0)
                    .radius(4.0)
                    .fill(if active { accent } else { t.control_track })
                    .hover_fill(if active { accent } else { t.hover })
                    .on_press(move |s: &mut State| {
                        s.mutate_work_item_autosave(&id_fps, |wi| {
                            wi.tuning.fps = Some(fps_v);
                        });
                    })
                    .child(
                        text(format!("{fps_v} fps"))
                            .font(type_::MONO_CAPTION)
                            .color(if active { Color::WHITE } else { t.text }),
                    ),
            );
        }

        let frame_tip = if item.adapter == ModelAdapter::LtxVideo {
            "Video frame count — LTX requires 8n+1 frames (49, 81, 97, 121, 161). For custom frame counts, use Advanced JSON."
        } else {
            "Video frame count — requires 4n+1 frames (e.g. 49, 61, 81, 121). For custom frame counts, use Advanced JSON."
        };
        form = form
            .child(tip(
                row()
                    .key("wi-frames")
                    .w_full()
                    .flex_wrap()
                    .justify_between()
                    .items_center()
                    .gap(8.0)
                    .child(text(timing_spec.frame_label).w(120.0).font(type_::LABEL).color(t.text))
                    .child(frame_pills),
                tips,
                frame_tip,
            ))
            .child(tip(
                row()
                    .key("wi-fps")
                    .w_full()
                    .flex_wrap()
                    .justify_between()
                    .items_center()
                    .gap(8.0)
                    .child(text("FPS").w(120.0).font(type_::LABEL).color(t.text))
                    .child(fps_pills),
                tips,
                "Output video frames per second (recommended default matches the selected video model)",
            ))
            .child(simple_toggle_row(
                "wi-drop-first",
                "wi-drop-first-knob",
                "Drop First Frame",
                "Drops frame 0 when exporting chained continuation clips to avoid a duplicate frame at splice points",
                item.tuning.drop_first_frame,
                tips,
                t,
                accent,
                move |s| {
                    s.mutate_work_item_autosave(&id_drop, |wi| {
                        wi.tuning.drop_first_frame = !wi.tuning.drop_first_frame;
                    });
                },
            ));
    } else if item.adapter == ModelAdapter::VideoConcat {
        let cur_fps = item.tuning.fps.unwrap_or(24);
        let mut fps_pills = row().items_center().gap(5.0);
        for &fps_v in &[16u32, 24, 30] {
            let active = cur_fps == fps_v;
            let id_fps = id_for_cb.clone();
            fps_pills = fps_pills.child(
                el().key(format!("wi-fps-{fps_v}"))
                    .role("radio")
                    .checked(active)
                    .label(format!("{fps_v} fps"))
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .px(9.0)
                    .py(3.0)
                    .radius(4.0)
                    .fill(if active { accent } else { t.control_track })
                    .hover_fill(if active { accent } else { t.hover })
                    .on_press(move |s: &mut State| {
                        s.mutate_work_item_autosave(&id_fps, |wi| {
                            wi.tuning.fps = Some(fps_v);
                        });
                    })
                    .child(
                        text(format!("{fps_v} fps"))
                            .font(type_::MONO_CAPTION)
                            .color(if active { Color::WHITE } else { t.text }),
                    ),
            );
        }
        form = form.child(tip(
            row()
                .key("wi-fps")
                .w_full()
                .justify_between()
                .items_center()
                .gap(8.0)
                .child(text("FPS").w(120.0).font(type_::LABEL).color(t.text))
                .child(fps_pills),
            tips,
            "Target frame rate metadata for concatenated video output",
        ));
    }

    if caps.uses_max_reference_dim {
        let (presets, def_dim) = workspace::max_ref_dim_spec(item.adapter);
        let cur_dim = item.tuning.max_reference_dim;
        let labels = ["Small", "Medium", "Large"];
        let mut ref_dim_pills = row().items_center().flex_wrap().gap(5.0);
        for (i, &dim) in presets.iter().enumerate() {
            let active = cur_dim == Some(dim);
            let id_rd = id_for_cb.clone();
            ref_dim_pills = ref_dim_pills.child(
                el().key(format!("wi-max-ref-{dim}"))
                    .role("radio")
                    .checked(active)
                    .label(format!("{} ({dim}px)", labels[i]))
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .px(8.0)
                    .py(3.0)
                    .radius(4.0)
                    .fill(if active { accent } else { t.control_track })
                    .hover_fill(if active { accent } else { t.hover })
                    .on_press(move |s: &mut State| {
                        s.mutate_work_item_autosave(&id_rd, |wi| {
                            wi.tuning.max_reference_dim = Some(dim);
                        });
                    })
                    .child(
                        text(format!("{} ({dim}px)", labels[i]))
                            .font(type_::MONO_CAPTION)
                            .color(if active { Color::WHITE } else { t.text }),
                    ),
            );
        }
        let id_rd_def = id_for_cb.clone();
        let def_active = cur_dim.is_none();
        ref_dim_pills = ref_dim_pills.child(
            el().key("wi-max-ref-default")
                .role("radio")
                .checked(def_active)
                .label("Default max ref dim")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(8.0)
                .py(3.0)
                .radius(4.0)
                .fill(if def_active { accent } else { t.control_track })
                .hover_fill(if def_active { accent } else { t.hover })
                .on_press(move |s: &mut State| {
                    s.mutate_work_item_autosave(&id_rd_def, |wi| {
                        wi.tuning.max_reference_dim = None;
                    });
                })
                .child(
                    text(format!("Default ({def_dim}px)"))
                        .font(type_::MONO_CAPTION)
                        .color(if def_active { Color::WHITE } else { t.text }),
                ),
        );
        form = form.child(tip(
            row()
                .key("wi-max-ref-dim")
                .w_full()
                .flex_wrap()
                .justify_between()
                .items_center()
                .gap(8.0)
                .child(text("Max Ref Dim").w(120.0).font(type_::LABEL).color(t.text))
                .child(ref_dim_pills),
            tips,
            "Maximum pixel edge length when downscaling reference images for this work item (higher preserves fine detail; lower saves VRAM)",
        ));
    }
    if caps.uses_num_images {
        form = form.child(simple_field_row(
            "wi-num-images",
            "Num Images",
            "Number of image variations generated per prompt",
            &s.simple_tuning.num_images,
            "1",
            tips,
            t,
            |s| &mut s.simple_tuning.num_images,
        ));
    }
    if caps.uses_lora_weights {
        form = form.child(simple_field_row(
            "wi-lora",
            "LoRA Weights",
            "Optional LoRA repo ID or path (e.g. TurboTime 8-step LoRA for Ideogram 4.6)",
            &s.simple_tuning.lora_weights,
            "optional LoRA repo/path",
            tips,
            t,
            |s| &mut s.simple_tuning.lora_weights,
        ));
    }

    // Inputs management card (supports drag-and-drop from Preview, Outputs, Assets, or OS files!).
    let inputs_drop_key = format!("tuning-inputs-{}", item.id);
    let inputs_drop_key_p = inputs_drop_key.clone();
    let inputs_drop_key_f = inputs_drop_key.clone();
    let inputs_hovered = s.drag_hover_target.as_deref() == Some(inputs_drop_key.as_str());
    let id_drop_tuning_in = id_for_cb.clone();
    let id_drop_tuning_os = id_for_cb.clone();
    let mut inputs_card = col()
        .key("tuning-inputs-dropzone")
        .w_full()
        .gap(6.0)
        .padding(if inputs_hovered { 6.0 } else { 0.0 })
        .radius(radius::SM)
        .fill(if inputs_hovered {
            accent.alpha(0.14)
        } else {
            t.bg.alpha(0.0)
        })
        .border(
            1.0,
            if inputs_hovered {
                accent
            } else {
                t.bg.alpha(0.0)
            },
        )
        .on_payload_hover(move |s: &mut State, hover, _tx: &mut Tx| {
            if hover.phase() == PayloadHoverPhase::Leave {
                if s.drag_hover_target.as_deref() == Some(inputs_drop_key_p.as_str()) {
                    s.drag_hover_target = None;
                }
            } else {
                s.drag_hover_target = Some(inputs_drop_key_p.clone());
            }
        })
        .on_payload_drop_as(
            move |s: &mut State, dragged: &LigmaDragItem, _pt, _tx: &mut Tx| {
                s.attach_dropped_item_to_work_item(&id_drop_tuning_in, dragged);
            },
        )
        .on_drop_hover(move |s: &mut State, hovered: bool, _tx: &mut Tx| {
            if hovered {
                s.drag_hover_target = Some(inputs_drop_key_f.clone());
            } else if s.drag_hover_target.as_deref() == Some(inputs_drop_key_f.as_str()) {
                s.drag_hover_target = None;
            }
        })
        .on_drop_files(move |s: &mut State, files: &[PathBuf], _tx: &mut Tx| {
            s.drag_hover_target = None;
            if !files.is_empty() {
                s.spawn_import_reference_files(id_drop_tuning_os.clone(), files.to_vec());
            }
        })
        .child(hairline(t.separator))
        .child(section_header_with_help(
            format!("INPUTS ({})", item.inputs.len()),
            "work-items",
            "Open Knowledge Base: Work Items & Output-to-Input Chaining guide",
            tips,
            t,
            accent,
        ));

    if item.inputs.is_empty() {
        let empty_inputs_hint = match item.kind {
            WorkItemKind::AudioGenerate => {
                "Optional: drop audio references (.wav, .mp3, .flac, .ogg, .m4a) for melody/style conditioning, or a video clip for V2A Foley models."
            }
            WorkItemKind::VideoConcat => {
                "Drop video clips here from Outputs, Assets, or your file manager — or chain upstream videos below."
            }
            _ => {
                "Drop images here from Preview, Outputs, Assets, or your file manager — or browse below."
            }
        };
        inputs_card = inputs_card.child(
            text(empty_inputs_hint)
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        );
    } else {
        let danger = tok::accent(2, s.config.dark_mode);
        let input_count = item.inputs.len();
        let is_video_gen = item.kind == WorkItemKind::VideoGenerate;
        for (inp_idx, inp) in item.inputs.iter().enumerate() {
            let cur_role = inp.role();
            let target_desc = match inp {
                WorkInput::AssetFile { path, .. } => path.clone(),
                WorkInput::OutputRef { output_id, .. } => handle
                    .project
                    .output_record_by_id(output_id)
                    .map(|r| r.path.clone())
                    .unwrap_or_else(|| "missing output".to_owned()),
                WorkInput::WorkItemOutput { work_item_id, .. } => {
                    let up_name = handle
                        .project
                        .work_items
                        .iter()
                        .find(|w| w.id == *work_item_id)
                        .map(|w| w.name.as_str())
                        .unwrap_or(work_item_id.as_str());
                    format!("output of {up_name}")
                }
            };
            let mut controls = row().items_center().gap(3.0);
            if is_video_gen {
                let next_role = match cur_role {
                    InputRole::FirstFrame => InputRole::LastFrame,
                    InputRole::LastFrame => InputRole::Reference,
                    _ => InputRole::FirstFrame,
                };
                let id_role = id_for_cb.clone();
                controls = controls.child(tip(
                    el().key(format!("wi-input-role-{inp_idx}"))
                        .role("button")
                        .label(format!(
                            "Change input {} role (currently {})",
                            inp_idx + 1,
                            cur_role.label()
                        ))
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(6.0)
                        .py(2.0)
                        .radius(4.0)
                        .fill(accent.alpha(0.16))
                        .hover_fill(accent.alpha(0.28))
                        .on_press(move |s: &mut State| {
                            s.mutate_work_item_autosave(&id_role, |wi| {
                                wi.set_input_role(inp_idx, next_role);
                            });
                        })
                        .child(
                            text(cur_role.label())
                                .font(type_::MONO_CAPTION)
                                .color(accent),
                        ),
                    tips,
                    format!(
                        "Click to switch role ({} -> {}). Use First/Last Frame for I2V/FLF2V or Reference for ref2va / style conditioning.",
                        cur_role.label(),
                        next_role.label()
                    ),
                ));
            }
            if input_count > 1 {
                if inp_idx > 0 {
                    let id_up = id_for_cb.clone();
                    controls = controls.child(tip(
                        el().key(format!("wi-input-up-{inp_idx}"))
                            .role("button")
                            .label(format!("Move input {} up", inp_idx + 1))
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .size(18.0, 18.0)
                            .radius(4.0)
                            .center()
                            .hover_fill(t.hover)
                            .on_press(move |s: &mut State| {
                                s.mutate_work_item_autosave(&id_up, |wi| {
                                    wi.swap_inputs(inp_idx, inp_idx - 1);
                                });
                            })
                            .child(text("^").font(type_::MONO_CAPTION).color(t.text_secondary)),
                        tips,
                        "Move input earlier in order",
                    ));
                }
                if inp_idx + 1 < input_count {
                    let id_dn = id_for_cb.clone();
                    controls = controls.child(tip(
                        el().key(format!("wi-input-down-{inp_idx}"))
                            .role("button")
                            .label(format!("Move input {} down", inp_idx + 1))
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .size(18.0, 18.0)
                            .radius(4.0)
                            .center()
                            .hover_fill(t.hover)
                            .on_press(move |s: &mut State| {
                                s.mutate_work_item_autosave(&id_dn, |wi| {
                                    wi.swap_inputs(inp_idx, inp_idx + 1);
                                });
                            })
                            .child(text("v").font(type_::MONO_CAPTION).color(t.text_secondary)),
                        tips,
                        "Move input later in order",
                    ));
                }
            }
            let id_rm = id_for_cb.clone();
            controls = controls.child(tip(
                el().key(format!("wi-rm-input-{inp_idx}"))
                    .role("button")
                    .label("Remove input")
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .size(18.0, 18.0)
                    .radius(4.0)
                    .center()
                    .hover_fill(danger.alpha(0.25))
                    .on_press(move |s: &mut State| {
                        s.mutate_work_item_autosave(&id_rm, |wi| {
                            if inp_idx < wi.inputs.len() {
                                wi.remove_input(inp_idx);
                            }
                        });
                    })
                    .child(text("x").font(type_::MONO_CAPTION).color(t.text_secondary)),
                tips,
                "Detach this input from the work item",
            ));

            let desc = if is_video_gen {
                target_desc
            } else {
                format!("[{}] {}", cur_role.label(), target_desc)
            };
            inputs_card = inputs_card.child(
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
                        text(desc)
                            .shrink()
                            .min_w(0.0)
                            .font(type_::MONO_CAPTION)
                            .color(t.text)
                            .truncate(),
                    )
                    .child(controls),
            );
        }
    }

    // Add upstream work item dropdown if other work items exist in the project.
    let upstream_opts: Vec<(String, String, String)> = handle
        .project
        .work_items
        .iter()
        .filter(|w| w.id != item.id)
        .map(|w| {
            (
                w.id.clone(),
                format!("{} ({})", w.name, w.id),
                format!("Feed `{}` (`{}`) into this work item; ligma automatically runs upstream items first.", w.name, w.output_path),
            )
        })
        .collect();
    if !upstream_opts.is_empty() {
        let id_add_up = id_for_cb.clone();
        inputs_card = inputs_card.child(simple_dropdown(
            "wi-add-upstream",
            "Chain Upstream",
            "Add another work item's generated output as an input to this work item",
            "Add upstream output...".to_owned(),
            upstream_opts,
            s.open_dropdown.as_deref() == Some("wi-add-upstream"),
            tips,
            t,
            accent,
            move |s, up_id| {
                if let Some(h) = s.active_project.as_mut()
                    && let Some(wi) = h.project.work_items.iter_mut().find(|w| w.id == id_add_up)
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
                    }
                }
            },
        ));
    }

    let id_browse_tuning = id_for_cb.clone();
    inputs_card = inputs_card.child(tip(
        secondary_button_tx(
            "wi-browse-ref-btn",
            "+ Browse Reference File...",
            t,
            accent,
            move |s: &mut State, tx: &mut Tx| {
                s.open_reference_file_picker(id_browse_tuning.clone(), tx);
            },
        )
        .w_full(),
        tips,
        "Select reference image(s) or video clip(s) from your computer and copy them into the project's assets/ folder",
    ));

    form.child(inputs_card)
}
