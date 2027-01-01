//! Simple Model Tuning form for Image, Video, and Video Concat work items.

use std::path::PathBuf;

use rune::tok::{self, Theme, radius, type_};
use rune::{
    Color, Cursor, El, PayloadHoverPhase, ScrollSpec, Tx, col, el, hairline, icon, row, text,
    text_input,
};

use crate::hf::cache::{self, CachedModel, ModelCategory};
use crate::icons::{ICON_LANDSCAPE, ICON_PORTRAIT, ICON_REFRESH, ICON_SQUARE};
use crate::project::{InputRole, LoraConfig, ModelAdapter, PromptFormat, WorkInput, WorkItemKind};
use crate::ui::widgets::{
    secondary_button_tx, section_header_with_help, simple_dropdown, simple_field_row,
    simple_slider_row, simple_toggle_row, simple_toggle_row_enabled, tip,
};
use crate::workspace::{self, AspectPreset, SizePreset};
use crate::{DragHoverTarget, LigmaDragItem, State};

pub(super) fn simple_tuning_view(s: &State, item_id: &str, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let Some(handle) = &s.active_project else {
        return col();
    };
    let Some(item) = handle.project.work_items.iter().find(|w| w.id == item_id) else {
        return col();
    };
    if item.kind == WorkItemKind::CharacterDataset {
        return super::character::simple_character_dataset_view(s, item_id, t, accent);
    }
    if item.kind == WorkItemKind::Story {
        return super::story_form::simple_story_view(s, item_id, t, accent);
    }
    if !item.has_model_selected() {
        return col()
            .key("simple-tuning-disabled")
            .grow(1.0)
            .w_full()
            .min_h(0.0)
            .padding(16.0)
            .center()
            .child(
                text("Select a cached model in the work item tree above to configure tuning parameters.")
                    .max_w_full()
                    .font(type_::BODY)
                    .color(t.text_secondary)
                    .wrap(),
            );
    }
    let caps = item.adapter.capabilities(&item.model_id);
    if caps.uses_post_process {
        return super::post_process_form::simple_post_process_view(s, item_id, t, accent);
    }
    if caps.uses_lora_train {
        return super::lora_train_form::simple_lora_train_view(s, item_id, t, accent);
    }
    if item.kind == WorkItemKind::VideoConcat {
        return super::concat_form::simple_concat_view(s, item_id, t, accent);
    }
    let llm_enabled = handle.project.system.local_llm.enabled
        && !handle.project.system.local_llm.model_id.trim().is_empty();
    let id_for_cb = item.id.clone();

    let eff_models = s.effective_cached_models();

    let mut form = col()
        .key(format!("simple-tuning-config-{}", item.id))
        .grow(1.0)
        .w_full()
        .min_h(0.0)
        .scroll(ScrollSpec::default())
        .padding(12.0)
        .gap(10.0)
        .child(section_header_with_help(
            format!("MODEL & OUTPUT ({})", item.kind.badge()),
            "models",
            "Open Knowledge Base: Supported Models Deep Dive (FLUX.3/2/1, Ideogram 4.6, Qwen-Image, Z-Image, SDXL/3.5/1.5, HiDream-I1, Wan 2.2, MiniMax-H3, LTX, HunyuanVideo, CogVideoX, MLX Audio)",
            tips,
            t,
            accent,
        ));

    if item.kind != WorkItemKind::VideoConcat {
        form = form.child(tip(
            row()
                .key("wi-model-locked")
                .w_full()
                .items_center()
                .justify_between()
                .gap(8.0)
                .child(
                    text("Model")
                        .w(108.0)
                        .font(type_::LABEL)
                        .color(t.text_secondary),
                )
                .child(
                    row()
                        .grow(1.0)
                        .min_w(0.0)
                        .px(8.0)
                        .py(5.0)
                        .radius(radius::SM)
                        .fill(t.card.alpha(0.65))
                        .border(1.0, t.card_border)
                        .justify_between()
                        .items_center()
                        .gap(6.0)
                        .child(
                            text(item.model_id.clone())
                                .shrink()
                                .min_w(0.0)
                                .font(type_::MONO_CAPTION)
                                .color(t.text)
                                .truncate(),
                        )
                        .child(
                            text(item.adapter.label())
                                .shrink()
                                .min_w(0.0)
                                .font(type_::MONO_CAPTION)
                                .color(accent)
                                .truncate(),
                        ),
                ),
            tips,
            "Locked to the model selected in the work item tree. Switch models from the work item's Model dropdown above.",
        ));

        if caps.uses_gguf_file {
            let cached_item_model = eff_models.iter().find(|m| m.repo_id == item.model_id);
            let gguf_opts: Vec<(String, String, String)> = cached_item_model
                .map(|m| {
                    let mut v = vec![(
                        String::new(),
                        "Auto-select GGUF".to_owned(),
                        "Automatically chooses the first compatible .gguf transformer file in the cached model.".to_owned(),
                    )];
                    v.extend(m.gguf_files.iter().map(|f| {
                        let label = m.format_gguf_option_label(f);
                        (
                            f.clone(),
                            label,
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
                    .as_deref()
                    .map(|f| {
                        cached_item_model
                            .map(|m| m.format_gguf_option_label(f))
                            .unwrap_or_else(|| crate::hf::variants::friendly_gguf_label(f))
                    })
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
                            s.schedule_autosave();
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
            "Prompt Expansion unavailable: Enable Local LLM and select a GGUF model in System Config first.".to_owned()
        };
        form = form.child(simple_toggle_row_enabled(
            "wi-expand-prompt",
            "wi-expand-prompt-knob",
            "Prompt Expansion",
            exp_tip,
            item.expand_prompt,
            llm_enabled,
            tips,
            t,
            accent,
            move |s| {
                let mut now_on = false;
                s.mutate_work_item_autosave(&id_exp, |wi| {
                    wi.expand_prompt = !wi.expand_prompt;
                    now_on = wi.expand_prompt;
                });
                if now_on {
                    s.expanded_prompt_sections.insert(id_exp.clone());
                } else {
                    s.expanded_prompt_sections.remove(&id_exp);
                }
            },
        ));

        if caps.uses_negative_prompt && llm_enabled && item.expand_prompt {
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
        let use_def_dur = workspace::is_default_opt_f32(item.tuning.duration_s, d_def);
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
                    wi.tuning.duration_s = None;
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
                        wi.tuning.steps = st_def;
                    });
                }),
            ));
        }
    }

    if caps.uses_seed_steps_size && item.kind != WorkItemKind::AudioGenerate {
        let adapter = item.adapter;
        let cur_w = item.tuning.width;
        let cur_h = item.tuning.height;
        let matched_preset =
            workspace::detect_dimension_preset_for_model(adapter, &item.model_id, cur_w, cur_h);
        let active_aspect = matched_preset.map(|(a, _)| a);
        let active_size = matched_preset.map(|(_, sz)| sz);

        // Aspect Ratio radio buttons with icons (#14, #17)
        let mut aspect_row = row()
            .shrink()
            .min_w(0.0)
            .max_w_full()
            .items_center()
            .flex_wrap()
            .gap(5.0);
        for aspect in AspectPreset::ALL {
            let selected = active_aspect == Some(aspect);
            let target_size = active_size.unwrap_or(SizePreset::Medium);
            let (pw, ph) = workspace::dimensions_for_preset(adapter, aspect, target_size);
            let id_a = id_for_cb.clone();
            let ic = match aspect {
                AspectPreset::Landscape16x9 | AspectPreset::Landscape4x3 => &ICON_LANDSCAPE,
                AspectPreset::Portrait9x16 | AspectPreset::Portrait3x4 => &ICON_PORTRAIT,
                AspectPreset::Square1x1 => &ICON_SQUARE,
            };
            let key_name = match aspect {
                AspectPreset::Landscape16x9 => "wi-aspect-16x9",
                AspectPreset::Landscape4x3 => "wi-aspect-4x3",
                AspectPreset::Square1x1 => "wi-aspect-1x1",
                AspectPreset::Portrait3x4 => "wi-aspect-3x4",
                AspectPreset::Portrait9x16 => "wi-aspect-9x16",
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

        // Size radio buttons (Small / Medium / Large / XL for all models, plus Max where native ceiling > XL)
        let mut size_row = row()
            .shrink()
            .min_w(0.0)
            .max_w_full()
            .items_center()
            .flex_wrap()
            .gap(5.0);
        for &sz in workspace::size_presets_for_model(adapter, &item.model_id) {
            let selected = active_size == Some(sz);
            let target_aspect = active_aspect.unwrap_or(
                if item.kind == WorkItemKind::VideoGenerate && adapter != ModelAdapter::Wan22 {
                    AspectPreset::Landscape16x9
                } else {
                    AspectPreset::Square1x1
                },
            );
            let (pw, ph) = workspace::dimensions_for_preset(adapter, target_aspect, sz);
            let id_sz = id_for_cb.clone();
            let key_name = match sz {
                SizePreset::Small => "wi-size-small",
                SizePreset::Medium => "wi-size-medium",
                SizePreset::Large => "wi-size-large",
                SizePreset::XLarge => "wi-size-xlarge",
                SizePreset::Max => "wi-size-max",
            };
            let tip_text = match sz {
                SizePreset::Small | SizePreset::Medium | SizePreset::Large => format!(
                    "Set {} resolution ({pw}×{ph}) tuned for {}",
                    sz.label(),
                    adapter.label()
                ),
                SizePreset::XLarge => format!(
                    "Set XL high-resolution output ({pw}×{ph}) for {} (uses more VRAM/RAM; enable VAE Tiling & Slicing)",
                    adapter.label()
                ),
                SizePreset::Max => format!(
                    "Set Max native upper-limit resolution ({pw}×{ph}) for {} (high VRAM/RAM and longer runtime required)",
                    adapter.label()
                ),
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
                tip_text,
            ));
        }

        // Exact Width / Height row (right-aligned to match all other controls; manual edits deselect preset radios & autosave)
        let wh_row = row()
            .w_full()
            .flex_wrap()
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
                .flex_wrap()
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
        let (st_min, st_max, st_def) = workspace::steps_range_for_model(adapter, &item.model_id);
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
                    wi.tuning.steps = st_def;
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
        let (g_min, g_max, g_def) =
            workspace::guidance_range_for_model(item.adapter, &item.model_id);
        let use_def = workspace::is_default_opt_f32(item.tuning.guidance_scale, g_def);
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
                    wi.tuning.guidance_scale = None;
                });
            }),
        ));
    }
    if item.kind == WorkItemKind::AudioGenerate {
        if caps.uses_audio_temperature {
            let (t_min, t_max, t_def) = workspace::audio_temperature_range(item.adapter);
            let use_def = workspace::is_default_opt_f32(item.tuning.temperature, t_def);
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
                        wi.tuning.temperature = None;
                    });
                }),
            ));
        }
        if caps.uses_audio_top_k {
            let (k_min, k_max, k_def) = workspace::audio_top_k_range();
            let use_def = workspace::is_default_opt_u32(item.tuning.top_k, k_def);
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
                        wi.tuning.top_k = None;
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
            let presets = if item.adapter == crate::project::ModelAdapter::MlxAudio {
                workspace::mlx_audio_voice_presets(&item.model_id)
            } else {
                workspace::bark_voice_presets()
            };
            let vp_opts: Vec<(String, String, String)> = presets
                .iter()
                .map(|(v, lbl, tip_s)| ((*v).to_owned(), (*lbl).to_owned(), (*tip_s).to_owned()))
                .collect();
            form = form.child(simple_dropdown(
                "wi-audio-voice",
                "Voice Preset",
                "Speaker timbre preset for speech synthesis (Bark or MLX Audio Kokoro / Qwen3-TTS)",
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
        let use_def = workspace::is_default_opt_f32(item.tuning.guidance_scale_2, 3.5);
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
                    wi.tuning.guidance_scale_2 = None;
                });
            }),
        ));
    }
    if caps.uses_true_cfg_scale {
        let (tc_min, tc_max, tc_def) = workspace::true_cfg_range();
        let use_def = workspace::is_default_opt_f32(item.tuning.true_cfg_scale, tc_def);
        let cur_tc = item.tuning.true_cfg_scale.unwrap_or(tc_def);
        let out_of_range = !use_def && (cur_tc < tc_min || cur_tc > tc_max);
        let id_tc_set = id_for_cb.clone();
        let id_tc_def = id_for_cb.clone();
        let tc_tip = if item.adapter == ModelAdapter::QwenImageEdit {
            "Qwen-Image-Edit true classifier-free guidance scale (recommended ~4.0 alongside negative prompt; set 1.0 for Lightning LoRAs)"
        } else {
            "Qwen-Image true classifier-free guidance scale (recommended ~4.0 alongside negative prompt; set 1.0 to disable CFG)"
        };
        form = form.child(simple_slider_row(
            "wi-true-cfg",
            "True CFG Scale",
            tc_tip,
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
                    wi.tuning.true_cfg_scale = None;
                });
            }),
        ));
    }
    if caps.uses_flow_shift {
        let (fs_min, fs_max, fs_def) = workspace::flow_shift_range_for_model(
            item.adapter,
            &item.model_id,
            item.tuning.width,
            item.tuning.height,
        );
        let use_def = workspace::is_default_opt_f32(item.tuning.flow_shift, fs_def);
        let cur_fs = item.tuning.flow_shift.unwrap_or(fs_def);
        let out_of_range = !use_def && (cur_fs < fs_min || cur_fs > fs_max);
        let id_fs_set = id_for_cb.clone();
        let id_fs_def = id_for_cb.clone();
        let fs_tip = if item.adapter == ModelAdapter::Sd35 {
            "Stable Diffusion 3.5 FlowMatch timestep shift (default 3.0; higher values spend more steps on global structure)"
        } else {
            "Wan 2.2 UniPC/FlowMatch timestep shift (3.0–3.5 for 480p/square/5B, 5.0 recommended for 720p on A14B)"
        };
        form = form.child(simple_slider_row(
            "wi-flow-shift",
            "Flow Shift",
            fs_tip,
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
                    wi.tuning.flow_shift = None;
                });
            }),
        ));
    }
    if caps.uses_strength {
        let (st_min, st_max, st_def) = workspace::strength_range_for_model(item.adapter);
        let use_def = workspace::is_default_opt_f32(item.tuning.strength, st_def);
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
                    wi.tuning.strength = None;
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
        let timing_spec = workspace::video_timing_spec_for_model(item.adapter, &item.model_id);
        let cur_frames = item.tuning.num_frames.unwrap_or(timing_spec.default_frames);
        let cur_fps = item.tuning.fps.unwrap_or(timing_spec.default_fps);

        let mut frame_pills = row().items_center().flex_wrap().gap(5.0);
        for &(f, _) in timing_spec.frame_presets {
            let active = cur_frames == f;
            let id_f = id_for_cb.clone();
            let dyn_dur = format!("~{:.1}s", f as f32 / cur_fps.max(1) as f32);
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
                        text(format!("{f} ({dyn_dur})"))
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

        let frame_tip = match item.adapter {
            ModelAdapter::LtxVideo => {
                "Video frame count — LTX requires 8n+1 frames (49, 81, 97, 121, 161). For custom frame counts, use Advanced JSON."
            }
            ModelAdapter::MiniMaxH3 => {
                "Video frame count — MiniMax-H3 requires 17n+5 frames (124–362 @ 24 fps, 5–15 s). For custom frame counts, use Advanced JSON."
            }
            _ => {
                "Video frame count — requires 4n+1 frames (e.g. 49, 61, 81, 121). For custom frame counts, use Advanced JSON."
            }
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
        let mut ref_dim_pills = row()
            .shrink()
            .min_w(0.0)
            .max_w_full()
            .items_center()
            .flex_wrap()
            .gap(5.0);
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
        form = form.child(lora_stack_section(s, item, eff_models, tips, t, accent));
    }

    // Inputs management card (supports drag-and-drop from Preview, Outputs, Assets, or OS files!).
    let inputs_drop_target = DragHoverTarget::WorkItemRefs(item.id.clone());
    let inputs_drop_p = inputs_drop_target.clone();
    let inputs_drop_f = inputs_drop_target.clone();
    let inputs_hovered = s.drag_hover_target.as_ref() == Some(&inputs_drop_target);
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
        .accepts_payload(|_: &State, payload| {
            payload
                .downcast_ref::<LigmaDragItem>()
                .is_some_and(|d| !matches!(d, LigmaDragItem::Folder { .. }))
        })
        .on_payload_hover(move |s: &mut State, hover, _tx: &mut Tx| {
            if hover.phase() == PayloadHoverPhase::Leave {
                if s.drag_hover_target.as_ref() == Some(&inputs_drop_p) {
                    s.drag_hover_target = None;
                }
            } else {
                s.drag_hover_target = Some(inputs_drop_p.clone());
            }
        })
        .on_payload_drop_as(
            move |s: &mut State, dragged: &LigmaDragItem, _pt, _tx: &mut Tx| {
                s.attach_dropped_item_to_work_item(&id_drop_tuning_in, dragged);
            },
        )
        .on_drop_hover(move |s: &mut State, hovered: bool, _tx: &mut Tx| {
            if hovered {
                s.drag_hover_target = Some(inputs_drop_f.clone());
            } else if s.drag_hover_target.as_ref() == Some(&inputs_drop_f) {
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
                WorkInput::AssetFile { path, .. } => {
                    if crate::project::is_preserved_input_path(path) {
                        format!(
                            "{} (preserved)",
                            crate::project::display_name_for_input_path(path)
                        )
                    } else {
                        path.clone()
                    }
                }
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
                        s.spawn_prune_provenance_and_rescan();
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

fn build_default_lora_config(
    model: &CachedModel,
    adapter: ModelAdapter,
    base_model_id: &str,
) -> LoraConfig {
    let mut cfg = LoraConfig::new(model.repo_id.clone());
    if let Some(lm) = model.lora.as_ref() {
        cfg.trigger_word = lm.trigger_words.first().cloned();
        cfg.auto_apply_trigger = true;
        if lm.trigger_words.len() > 1 {
            cfg.secondary_triggers = lm.trigger_words[1..].to_vec();
        }
        if let Some(first_file) = lm.weight_files.first() {
            // Only pin weight_name explicitly when multiple files exist or filename is non-default.
            if lm.weight_files.len() > 1
                || !first_file
                    .path
                    .eq_ignore_ascii_case("pytorch_lora_weights.safetensors")
            {
                cfg.weight_name = Some(first_file.path.clone());
            }
            let lower_base = base_model_id.to_ascii_lowercase();
            if adapter == ModelAdapter::Wan22
                && (lower_base.contains("a14b") || lower_base.contains("14b"))
            {
                let lower_f = first_file.path.to_ascii_lowercase();
                if lower_f.contains("low_noise") || lower_f.contains("low-noise") {
                    cfg.target = Some("transformer_2".to_owned());
                } else if lower_f.contains("high_noise") || lower_f.contains("high-noise") {
                    cfg.target = Some("transformer".to_owned());
                }
            }
        }
    }
    cfg
}

fn lora_option_tooltip(m: &CachedModel) -> String {
    let sz = cache::format_bytes(m.size_bytes);
    let mut tip_text = match m.lora.as_ref() {
        Some(lm) => {
            let files_part = if lm.weight_files.len() > 1 {
                format!(" · {} files", lm.weight_files.len())
            } else {
                String::new()
            };
            format!("{} ({sz}{files_part}) · {}", m.repo_id, lm.target_label)
        }
        None => format!("{} ({sz})", m.repo_id),
    };
    if let Some(trig) = m.lora.as_ref().and_then(|lm| lm.trigger_words.first()) {
        tip_text.push_str(&format!(" · Trigger: \"{trig}\""));
    }
    tip_text
}

fn lora_stack_section(
    s: &State,
    item: &crate::project::WorkItem,
    eff_models: &[CachedModel],
    tips: bool,
    t: Theme,
    accent: Color,
) -> El {
    let dark = s.config.dark_mode;
    let danger = tok::accent(2, dark);
    let mut compatible_loras: Vec<CachedModel> = eff_models
        .iter()
        .filter(|m| {
            m.category == ModelCategory::Lora
                && m.supported
                && !m.incomplete
                && m.lora.as_ref().is_some_and(|lm| {
                    crate::models::is_lora_compatible_with_model(lm, item.adapter, &item.model_id)
                })
        })
        .cloned()
        .collect();

    // Also include compatible project-trained `.safetensors` LoRA outputs (zero disk I/O:
    // derived purely from `output_history` snapshots!).
    if let Some(handle) = &s.active_project {
        let mut seen_paths = std::collections::BTreeSet::new();
        for rec in handle.project.output_history.iter().rev() {
            if rec.work_item_snapshot.kind != WorkItemKind::LoraTrain {
                continue;
            }
            if !seen_paths.insert(rec.path.clone()) {
                continue;
            }
            let bm = &rec.work_item_snapshot.model_id;
            let target_adapter = crate::models::lora_train_target_adapter(bm);
            let target_variant = target_adapter
                .and_then(|a| crate::models::model_architecture_variant(a, bm))
                .map(str::to_owned);
            let trig = rec
                .work_item_snapshot
                .tuning
                .lora_train
                .effective_trigger_phrase();
            let mut all_trigs = Vec::new();
            if !trig.is_empty() {
                all_trigs.push(trig);
            }
            for sec in &rec.work_item_snapshot.tuning.lora_train.secondary_triggers {
                let s = sec.trim();
                if !s.is_empty() && !all_trigs.iter().any(|e| e.eq_ignore_ascii_case(s)) {
                    all_trigs.push(s.to_owned());
                }
            }
            let lm = cache::LoraMetadata {
                base_models: vec![bm.clone()],
                target_adapter,
                target_variant: target_variant.clone(),
                target_label: target_adapter
                    .map(|a| crate::models::format_lora_target_label(a, target_variant.as_deref()))
                    .unwrap_or_else(|| "Project LoRA".to_owned()),
                trigger_words: all_trigs,
                weight_files: Vec::new(),
            };
            if crate::models::is_lora_compatible_with_model(&lm, item.adapter, &item.model_id) {
                compatible_loras.insert(
                    0,
                    CachedModel {
                        repo_id: rec.path.clone(),
                        size_bytes: rec.size_bytes,
                        category: ModelCategory::Lora,
                        snapshot_count: 1,
                        path: handle.root.join(&rec.path),
                        gguf_files: Vec::new(),
                        gguf_variants: Vec::new(),
                        mmproj_files: Vec::new(),
                        cached_weight_files: vec![rec.path.clone()],
                        supported: true,
                        detected_adapter: target_adapter,
                        supported_categories: vec![ModelCategory::Lora],
                        incomplete: false,
                        incomplete_bytes: 0,
                        incomplete_blob_count: 0,
                        pending_download_selection: None,
                        lora: Some(lm),
                    },
                );
            }
        }
    }

    let active_loras = item.tuning.effective_loras();
    let id_base = item.id.clone();
    let adapter = item.adapter;
    let base_model_id = item.model_id.clone();
    let is_dual_wan = adapter == ModelAdapter::Wan22
        && (base_model_id.to_ascii_lowercase().contains("a14b")
            || base_model_id.to_ascii_lowercase().contains("14b"));

    let header_title = if active_loras.is_empty() {
        "LORAS".to_owned()
    } else {
        format!("LORAS ({})", active_loras.len())
    };

    let mut header_right = row().items_center().gap(6.0);
    if !compatible_loras.is_empty() && !active_loras.is_empty() {
        // Pick first compatible LoRA not yet stacked (or first overall if all are already stacked).
        let next_pick = compatible_loras
            .iter()
            .find(|m| !active_loras.iter().any(|l| l.repo_id == m.repo_id))
            .unwrap_or(&compatible_loras[0]);
        let next_cfg = build_default_lora_config(next_pick, adapter, &base_model_id);
        let id_add = id_base.clone();
        header_right = header_right.child(tip(
            el().key("wi-lora-add")
                .role("button")
                .label("Add another LoRA to stack")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(8.0)
                .py(2.0)
                .radius(radius::SM)
                .fill(accent.alpha(0.18))
                .hover_fill(accent.alpha(0.30))
                .on_press(move |s: &mut State| {
                    let cfg_to_add = next_cfg.clone();
                    s.mutate_work_item_autosave(&id_add, |wi| {
                        let mut list = wi.tuning.effective_loras();
                        list.push(cfg_to_add);
                        wi.tuning.loras = list;
                        wi.tuning.lora_weights = None;
                    });
                })
                .child(text("+ Add LoRA").font(type_::MONO_CAPTION).color(accent)),
            tips,
            "Stack another compatible LoRA adapter on top of this base model (e.g. Lightning + Style LoRA)",
        ));
    }

    let browse_model_id = base_model_id.clone();
    header_right = header_right.child(tip(
        el().key("wi-lora-browse")
            .role("button")
            .label("Browse Hugging Face LoRAs for this model")
            .focusable(true)
            .cursor(Cursor::Pointer)
            .px(7.0)
            .py(2.0)
            .radius(radius::SM)
            .fill(t.control_track)
            .hover_fill(t.hover)
            .on_press(move |s: &mut State| {
                s.open_hf_lora_browser_for_model(adapter, &browse_model_id);
            })
            .child(
                text("Browse")
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary),
            ),
        tips,
        format!(
            "Open the Hugging Face LoRAs section to search and download LoRAs for {}",
            adapter.label()
        ),
    ));

    let mut section = col()
        .key("wi-lora-section")
        .w_full()
        .gap(8.0)
        .child(hairline(t.separator))
        .child(
            row()
                .w_full()
                .justify_between()
                .items_center()
                .gap(8.0)
                .child(
                    text(header_title)
                        .shrink()
                        .font(type_::SECTION)
                        .color(t.text_secondary)
                        .truncate(),
                )
                .child(header_right),
        );

    if active_loras.is_empty() {
        if compatible_loras.is_empty() {
            section = section.child(
                text(format!(
                    "No compatible LoRAs installed for {} — click Browse to download one from Hugging Face.",
                    adapter.label()
                ))
                .key("wi-lora-empty-note")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
            );
        } else {
            let mut opts: Vec<(String, String, String)> = vec![(
                String::new(),
                "None".to_owned(),
                "Generate using the base model without any LoRA adapter".to_owned(),
            )];
            let lora_defaults: Vec<(String, LoraConfig)> = compatible_loras
                .iter()
                .map(|m| {
                    (
                        m.repo_id.clone(),
                        build_default_lora_config(m, adapter, &base_model_id),
                    )
                })
                .collect();
            opts.extend(compatible_loras.iter().map(|m| {
                (
                    m.repo_id.clone(),
                    format!("{} ({})", m.repo_id, cache::format_bytes(m.size_bytes)),
                    lora_option_tooltip(m),
                )
            }));
            let id_pick = id_base.clone();
            section = section.child(simple_dropdown(
                "wi-lora-pick-new",
                "LoRA",
                "Select an installed compatible LoRA adapter for this model (you can stack multiple LoRAs once added)",
                "None".to_owned(),
                opts,
                s.open_dropdown.as_deref() == Some("wi-lora-pick-new"),
                tips,
                t,
                accent,
                move |s, val| {
                    if val.is_empty() {
                        return;
                    }
                    let cfg = lora_defaults
                        .iter()
                        .find(|(r, _)| r == &val)
                        .map(|(_, c)| c.clone())
                        .unwrap_or_else(|| LoraConfig::new(val));
                    s.mutate_work_item_autosave(&id_pick, |wi| {
                        wi.tuning.loras = vec![cfg];
                        wi.tuning.lora_weights = None;
                    });
                },
            ));
        }
        return section;
    }

    // Active stacked LoRA cards.
    for (idx, cfg) in active_loras.iter().enumerate() {
        let matched_model = eff_models
            .iter()
            .find(|m| m.repo_id.eq_ignore_ascii_case(&cfg.repo_id));
        let repo_dd_id = format!("wi-lora-repo-{idx}");

        let mut repo_opts: Vec<(String, String, String)> = compatible_loras
            .iter()
            .map(|m| {
                (
                    m.repo_id.clone(),
                    format!("{} ({})", m.repo_id, cache::format_bytes(m.size_bytes)),
                    lora_option_tooltip(m),
                )
            })
            .collect();
        if !repo_opts
            .iter()
            .any(|(r, _, _)| r.eq_ignore_ascii_case(&cfg.repo_id))
        {
            repo_opts.insert(
                0,
                (
                    cfg.repo_id.clone(),
                    cfg.repo_id.clone(),
                    "Custom or uncached LoRA repo/path".to_owned(),
                ),
            );
        }

        let lora_defaults: Vec<(String, LoraConfig)> = compatible_loras
            .iter()
            .map(|m| {
                (
                    m.repo_id.clone(),
                    build_default_lora_config(m, adapter, &base_model_id),
                )
            })
            .collect();
        let id_swap = id_base.clone();
        let id_rem = id_base.clone();

        let repo_dropdown = simple_dropdown(
            &repo_dd_id,
            &format!("LoRA {}", idx + 1),
            "Choose which cached LoRA adapter to apply in this slot",
            cfg.repo_id.clone(),
            repo_opts,
            s.open_dropdown.as_deref() == Some(repo_dd_id.as_str()),
            tips,
            t,
            accent,
            move |s, val| {
                if val.is_empty() {
                    return;
                }
                let next_cfg = lora_defaults
                    .iter()
                    .find(|(r, _)| r == &val)
                    .map(|(_, c)| c.clone())
                    .unwrap_or_else(|| LoraConfig::new(val));
                s.mutate_work_item_autosave(&id_swap, |wi| {
                    let mut list = wi.tuning.effective_loras();
                    if let Some(slot) = list.get_mut(idx) {
                        let prev_scale = slot.scale;
                        *slot = next_cfg;
                        slot.scale = prev_scale;
                    }
                    wi.tuning.loras = list;
                    wi.tuning.lora_weights = None;
                });
            },
        );

        let remove_btn = tip(
            el().key(format!("wi-lora-remove-{idx}"))
                .role("button")
                .label(format!("Remove LoRA {}", idx + 1))
                .focusable(true)
                .cursor(Cursor::Pointer)
                .size(22.0, 22.0)
                .radius(radius::SM)
                .center()
                .fill(t.control_track)
                .hover_fill(danger.alpha(0.25))
                .on_press(move |s: &mut State| {
                    s.mutate_work_item_autosave(&id_rem, |wi| {
                        let mut list = wi.tuning.effective_loras();
                        if idx < list.len() {
                            list.remove(idx);
                        }
                        wi.tuning.loras = list;
                        wi.tuning.lora_weights = None;
                    });
                })
                .child(text("x").font(type_::MONO_CAPTION).color(t.text_secondary)),
            tips,
            "Remove this LoRA adapter from the work item",
        );

        let mut card = col()
            .key(format!("wi-lora-card-{idx}"))
            .w_full()
            .padding(8.0)
            .gap(6.0)
            .radius(radius::SM)
            .fill(t.bg)
            .border(1.0, t.card_border)
            .child(
                row()
                    .w_full()
                    .items_center()
                    .gap(6.0)
                    .child(repo_dropdown.grow(1.0).min_w(0.0))
                    .child(remove_btn),
            );

        // Weight file selector (shown when repo has multiple cached .safetensors files or a custom file is pinned).
        let weight_files = matched_model
            .and_then(|m| m.lora.as_ref())
            .map(|lm| lm.weight_files.as_slice())
            .unwrap_or(&[]);
        if weight_files.len() > 1 || cfg.weight_name.is_some() && !weight_files.is_empty() {
            let file_dd_id = format!("wi-lora-file-{idx}");
            let mut file_opts: Vec<(String, String, String)> = vec![(
                String::new(),
                "Auto-select file".to_owned(),
                "Automatically selects the repository's primary LoRA .safetensors file".to_owned(),
            )];
            file_opts.extend(weight_files.iter().map(|wf| {
                let short = wf.path.rsplit('/').next().unwrap_or(&wf.path);
                (
                    wf.path.clone(),
                    format!("{short} ({})", cache::format_bytes(wf.size_bytes)),
                    format!("Load LoRA weight file `{}`", wf.path),
                )
            }));
            let cur_file_lbl = cfg
                .weight_name
                .as_deref()
                .map(|p| p.rsplit('/').next().unwrap_or(p).to_owned())
                .unwrap_or_else(|| "Auto-select file".to_owned());
            let id_file = id_base.clone();
            card = card.child(simple_dropdown(
                &file_dd_id,
                "Weight File",
                "Select which .safetensors file to load from this LoRA repository",
                cur_file_lbl,
                file_opts,
                s.open_dropdown.as_deref() == Some(file_dd_id.as_str()),
                tips,
                t,
                accent,
                move |s, val| {
                    s.mutate_work_item_autosave(&id_file, |wi| {
                        let mut list = wi.tuning.effective_loras();
                        if let Some(slot) = list.get_mut(idx) {
                            slot.weight_name = (!val.is_empty()).then_some(val);
                        }
                        wi.tuning.loras = list;
                        wi.tuning.lora_weights = None;
                    });
                },
            ));
        }

        // Strength / Scale slider (0.00 - 2.00, step 0.05, default 1.00).
        let cur_scale = cfg.scale;
        let is_def_scale = (cur_scale - 1.0).abs() < 0.005;
        let out_of_range = !(0.0..=2.0).contains(&cur_scale);
        let id_sc_set = id_base.clone();
        let id_sc_def = id_base.clone();
        let scale_key = format!("wi-lora-scale-{idx}");
        card = card.child(simple_slider_row(
            &scale_key,
            "Strength",
            "LoRA adapter weight multiplier (0.6–0.9 for subtle styles, 1.0 default, >1.0 stronger effect)",
            cur_scale,
            0.0,
            2.0,
            0.05,
            false,
            is_def_scale,
            out_of_range,
            "1.00".to_owned(),
            tips,
            t,
            accent,
            move |s, v| {
                let snapped = ((v * 20.0).round() / 20.0).clamp(0.0, 2.0);
                s.mutate_work_item_autosave(&id_sc_set, |wi| {
                    let mut list = wi.tuning.effective_loras();
                    if let Some(slot) = list.get_mut(idx) {
                        slot.scale = snapped;
                    }
                    wi.tuning.loras = list;
                    wi.tuning.lora_weights = None;
                });
            },
            Some(move |s: &mut State| {
                s.mutate_work_item_autosave(&id_sc_def, |wi| {
                    let mut list = wi.tuning.effective_loras();
                    if let Some(slot) = list.get_mut(idx) {
                        slot.scale = 1.0;
                    }
                    wi.tuning.loras = list;
                    wi.tuning.lora_weights = None;
                });
            }),
        ));

        // Dual-transformer target selector for Wan 2.2 A14B (High-Noise transformer vs Low-Noise transformer_2).
        if is_dual_wan {
            let cur_target = cfg.target.as_deref();
            let mut pills = row().items_center().flex_wrap().gap(4.0);
            for (opt_val, opt_lbl, opt_tip) in [
                (
                    None,
                    "Auto",
                    "Auto-routes `low_noise` filenames to transformer_2 and others to high-noise transformer",
                ),
                (
                    Some("transformer"),
                    "High Noise",
                    "Load into primary high-noise transformer (`transformer`)",
                ),
                (
                    Some("transformer_2"),
                    "Low Noise",
                    "Load into low-noise expert transformer (`load_into_transformer_2=True`)",
                ),
            ] {
                let selected = cur_target == opt_val;
                let id_tgt = id_base.clone();
                let owned_val = opt_val.map(str::to_owned);
                let pill_key = format!("wi-lora-target-{idx}-{}", opt_val.unwrap_or("auto"));
                pills = pills.child(tip(
                    el().key(pill_key)
                        .role("radio")
                        .checked(selected)
                        .label(format!("Wan target {opt_lbl}"))
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(7.0)
                        .py(2.0)
                        .radius(4.0)
                        .fill(if selected { accent } else { t.control_track })
                        .hover_fill(if selected { accent } else { t.hover })
                        .on_press(move |s: &mut State| {
                            let target_val = owned_val.clone();
                            s.mutate_work_item_autosave(&id_tgt, |wi| {
                                let mut list = wi.tuning.effective_loras();
                                if let Some(slot) = list.get_mut(idx) {
                                    slot.target = target_val;
                                }
                                wi.tuning.loras = list;
                                wi.tuning.lora_weights = None;
                            });
                        })
                        .child(text(opt_lbl).font(type_::MONO_CAPTION).color(if selected {
                            t.knob
                        } else {
                            t.text
                        })),
                    tips,
                    opt_tip,
                ));
            }
            card = card.child(
                row()
                    .w_full()
                    .justify_between()
                    .items_center()
                    .gap(8.0)
                    .child(
                        text("Noise Expert")
                            .w(108.0)
                            .font(type_::LABEL)
                            .color(t.text_secondary),
                    )
                    .child(pills),
            );
        }

        // Editable Trigger Word + Auto-Include toggle (preserved unquoted during Prompt Expansion
        // and automatically prepended at generation time unless already present in the prompt).
        let fallback_edit = rune::TextEdit::new(cfg.trigger_word.as_deref().unwrap_or(""));
        let trig_edit = s
            .simple_tuning
            .lora_triggers
            .get(idx)
            .unwrap_or(&fallback_edit);
        let auto_on = cfg.auto_apply_trigger;
        let id_trig_toggle = id_base.clone();
        let auto_toggle = tip(
            el().key(format!("wi-lora-trigger-auto-{idx}"))
                .role("switch")
                .label(format!("Auto-add trigger for LoRA {}", idx + 1))
                .checked(auto_on)
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(7.0)
                .py(3.0)
                .radius(4.0)
                .fill(if auto_on {
                    accent.alpha(0.22)
                } else {
                    t.control_track
                })
                .hover_fill(if auto_on { accent.alpha(0.34) } else { t.hover })
                .border(
                    1.0,
                    if auto_on {
                        accent.alpha(0.6)
                    } else {
                        t.card_border
                    },
                )
                .on_press(move |s: &mut State| {
                    let _ = s.flush_simple_edits_into_project(false);
                    s.mutate_work_item_autosave(&id_trig_toggle, |wi| {
                        let mut list = wi.tuning.effective_loras();
                        if let Some(slot) = list.get_mut(idx) {
                            slot.auto_apply_trigger = !slot.auto_apply_trigger;
                        }
                        wi.tuning.loras = list;
                        wi.tuning.lora_weights = None;
                    });
                })
                .child(
                    text(if auto_on { "Add" } else { "Off" })
                        .font(type_::MONO_CAPTION)
                        .color(if auto_on { accent } else { t.text_secondary }),
                ),
            tips,
            "Add (ON): automatically keeps this unquoted trigger phrase during Prompt Expansion and prepends it at generation time unless already present in your prompt (without modifying your saved Prompt). Off: ignores this field so you can type the trigger into your prompt yourself or leave it out.",
        );

        let trigger_row = tip(
            row()
                .key(format!("wi-lora-trigger-{idx}"))
                .w_full()
                .flex_wrap()
                .items_center()
                .justify_between()
                .gap(6.0)
                .child(
                    text("Trigger")
                        .w(108.0)
                        .font(type_::LABEL)
                        .color(t.text_secondary),
                )
                .child(
                    text_input(trig_edit, type_::MONO_CAPTION)
                        .key(format!("wi-lora-trigger-input-{idx}"))
                        .label(format!("LoRA {} trigger phrase", idx + 1))
                        .single_line()
                        .placeholder("optional trigger word", t.text_secondary)
                        .grow(1.0)
                        .min_w(60.0)
                        .px(8.0)
                        .py(4.0)
                        .radius(radius::SM)
                        .fill(t.card)
                        .border(1.0, t.card_border)
                        .color(if auto_on { t.text } else { t.text_secondary })
                        .on_edit(move |s: &mut State| {
                            if s.simple_tuning.lora_triggers.len() <= idx {
                                s.simple_tuning
                                    .lora_triggers
                                    .resize_with(idx + 1, rune::TextEdit::default);
                            }
                            &mut s.simple_tuning.lora_triggers[idx]
                        })
                        .on_submit(|s: &mut State, _tx: &mut Tx| {
                            s.autosave_simple_tuning_from_edits()
                        }),
                )
                .child(auto_toggle),
            tips,
            "Editable LoRA trigger phrase (pre-filled from metadata if available, or type your own). Set the toggle to Add to automatically include it unquoted at generation time, or Off to keep it as a saved note only.",
        );
        card = card.child(trigger_row);

        // Clickable secondary concept trigger pills (OFF by default; click to toggle ON for this
        // image/video work item and protect verbatim during Local LLM Prompt Expansion).
        if !cfg.secondary_triggers.is_empty() {
            let mut sec_pills = row()
                .flex_wrap()
                .grow(1.0)
                .min_w(0.0)
                .items_center()
                .gap(4.0);
            for (s_idx, sec_trig) in cfg.secondary_triggers.iter().enumerate() {
                let is_active = cfg
                    .active_secondary_triggers
                    .iter()
                    .any(|a| a.eq_ignore_ascii_case(sec_trig));
                let id_sec = id_base.clone();
                let sec_val = sec_trig.clone();
                let chip_label = if is_active {
                    format!("✓ {sec_trig}")
                } else {
                    format!("+ {sec_trig}")
                };
                sec_pills = sec_pills.child(tip(
                    el().key(format!("wi-lora-sec-trig-{idx}-{s_idx}"))
                        .role("switch")
                        .checked(is_active)
                        .label(format!("Toggle secondary LoRA trigger {sec_trig}"))
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(7.0)
                        .py(2.0)
                        .radius(4.0)
                        .fill(if is_active {
                            accent.alpha(0.24)
                        } else {
                            t.control_track
                        })
                        .hover_fill(if is_active {
                            accent.alpha(0.36)
                        } else {
                            t.hover
                        })
                        .border(
                            1.0,
                            if is_active {
                                accent.alpha(0.75)
                            } else {
                                t.card_border
                            },
                        )
                        .on_press(move |s: &mut State| {
                            let _ = s.flush_simple_edits_into_project(false);
                            s.mutate_work_item_autosave(&id_sec, |wi| {
                                let mut list = wi.tuning.effective_loras();
                                if let Some(slot) = list.get_mut(idx) {
                                    if let Some(pos) = slot
                                        .active_secondary_triggers
                                        .iter()
                                        .position(|a| a.eq_ignore_ascii_case(&sec_val))
                                    {
                                        slot.active_secondary_triggers.remove(pos);
                                    } else {
                                        slot.active_secondary_triggers.push(sec_val.clone());
                                    }
                                }
                                wi.tuning.loras = list;
                                wi.tuning.lora_weights = None;
                            });
                        })
                        .child(
                            text(chip_label)
                                .font(type_::MONO_CAPTION)
                                .color(if is_active { accent } else { t.text_secondary }),
                        ),
                    tips,
                    "Optional secondary concept trigger from this LoRA's metadata. Click to include it in this prompt (and protect it verbatim during Prompt Expansion); leave off to generate without the accessory.",
                ));
            }
            card = card.child(
                row()
                    .key(format!("wi-lora-sec-row-{idx}"))
                    .w_full()
                    .flex_wrap()
                    .items_center()
                    .gap(6.0)
                    .child(
                        text("Concepts")
                            .w(108.0)
                            .font(type_::LABEL)
                            .color(t.text_secondary),
                    )
                    .child(sec_pills),
            );
        }

        section = section.child(card);
    }

    section
}
