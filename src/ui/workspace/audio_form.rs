//! Simple Audio Tuning form for post-video soundtracks, Foley, music, and speech.

use std::path::PathBuf;

use rune::tok::{self, Theme, radius, type_};
use rune::{
    Color, Cursor, El, PayloadHoverPhase, ScrollSpec, Tx, col, el, hairline, icon, row, text,
    text_input,
};

use crate::icons::ICON_REFRESH;
use crate::project::{AudioMixMode, WorkInput};
use crate::ui::widgets::{
    secondary_button_tx, section_header_with_help, simple_dropdown, simple_slider_row,
    simple_toggle_row, simple_toggle_row_enabled, tip,
};
use crate::workspace;
use crate::{LigmaDragItem, State};

pub(super) fn simple_audio_tuning_view(s: &State, item_id: &str, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let Some(handle) = &s.active_project else {
        return col();
    };
    let Some(item) = handle.project.work_items.iter().find(|w| w.id == item_id) else {
        return col();
    };
    let audio = &item.audio;
    if !audio.has_model_selected() {
        return col()
            .key("simple-audio-tuning-disabled")
            .grow(1.0)
            .w_full()
            .min_h(0.0)
            .padding(16.0)
            .center()
            .child(
                text("Select a cached audio model in the Audio sub-item above to configure audio tuning parameters.")
                    .font(type_::BODY)
                    .color(t.text_secondary)
                    .wrap(),
            );
    }
    let adapter = audio.effective_adapter();
    let caps = audio.capabilities();
    let llm_enabled = handle.project.system.local_llm.enabled
        && !handle.project.system.local_llm.model_id.trim().is_empty();
    let id_for_cb = item.id.clone();

    // Read-only inferred video summary (duration & fps are fed automatically from rendered video).
    let timing_spec = workspace::video_timing_spec(item.adapter);
    let eff_frames = item
        .tuning
        .num_frames
        .unwrap_or(timing_spec.default_frames)
        .saturating_sub(if item.tuning.drop_first_frame { 1 } else { 0 })
        .max(1);
    let eff_fps = item.tuning.fps.unwrap_or(timing_spec.default_fps).max(1);
    let est_dur_s = eff_frames as f32 / eff_fps as f32;
    let inferred_note = if caps.is_video_conditioned_audio {
        format!(
            "Auto-inferred from video: ~{est_dur_s:.1}s ({eff_frames} frames @ {eff_fps} fps) · Video frames are fed directly to {} after video generation and merged into final MP4.",
            adapter.label()
        )
    } else {
        format!(
            "Auto-inferred from video: ~{est_dur_s:.1}s ({eff_frames} frames @ {eff_fps} fps) · Audio runs after video renders and merges into final MP4."
        )
    };

    let id_en = id_for_cb.clone();
    let mut form = col()
        .key("simple-audio-tuning-config")
        .grow(1.0)
        .w_full()
        .min_h(0.0)
        .scroll(ScrollSpec::default())
        .padding(12.0)
        .gap(10.0)
        .child(section_header_with_help(
            "AUDIO MODEL & MERGE",
            "audio",
            "Open Knowledge Base: Audio Generation & Video Soundtracks",
            tips,
            t,
            accent,
        ))
        .child(simple_toggle_row(
            "wi-audio-enabled",
            "wi-audio-enabled-knob",
            "Enable Audio Generation",
            "Generate an audio track after this video renders and merge it into the final MP4",
            audio.enabled,
            tips,
            t,
            accent,
            move |s| {
                s.mutate_work_item_autosave(&id_en, |wi| {
                    wi.audio.enabled = !wi.audio.enabled;
                });
            },
        ))
        .child(tip(
            row()
                .key("wi-audio-model-locked")
                .w_full()
                .items_center()
                .justify_between()
                .gap(8.0)
                .child(
                    text("Audio Model")
                        .w(108.0)
                        .font(type_::LABEL)
                        .color(t.text_secondary),
                )
                .child(
                    row()
                        .grow(1.0)
                        .min_w(60.0)
                        .px(8.0)
                        .py(5.0)
                        .radius(radius::SM)
                        .fill(t.card.alpha(0.65))
                        .border(1.0, t.card_border)
                        .justify_between()
                        .items_center()
                        .gap(6.0)
                        .child(
                            text(audio.model_id.clone())
                                .shrink()
                                .min_w(0.0)
                                .font(type_::MONO_CAPTION)
                                .color(t.text)
                                .truncate(),
                        )
                        .child(
                            text(adapter.label())
                                .font(type_::MONO_CAPTION)
                                .color(accent),
                        ),
                ),
            tips,
            "Locked to the audio model selected in the Audio sub-item tree. Switch models from the Audio Model dropdown above.",
        ))
        .child(
            col()
                .key("wi-audio-inferred-summary")
                .w_full()
                .padding(8.0)
                .radius(radius::SM)
                .fill(t.card.alpha(0.65))
                .border(1.0, t.card_border)
                .child(
                    text(inferred_note)
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary)
                        .wrap(),
                ),
        );

    // Mix mode (Replace vs Mix with built-in video audio like LTX-2) + Gain dB
    let cur_mix = audio.tuning.mix_mode;
    let id_mix_rep = id_for_cb.clone();
    let id_mix_blend = id_for_cb.clone();
    let mix_row = row()
        .w_full()
        .flex_wrap()
        .justify_between()
        .items_center()
        .gap(8.0)
        .child(text("Audio Merge").w(120.0).font(type_::LABEL).color(t.text))
        .child(
            row()
                .items_center()
                .gap(5.0)
                .child(tip(
                    el().key("wi-audio-mix-replace")
                        .role("radio")
                        .checked(cur_mix == AudioMixMode::Replace)
                        .label(AudioMixMode::Replace.label())
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(8.0)
                        .py(3.0)
                        .radius(4.0)
                        .fill(if cur_mix == AudioMixMode::Replace {
                            accent
                        } else {
                            t.control_track
                        })
                        .on_press(move |s: &mut State| {
                            s.mutate_work_item_autosave(&id_mix_rep, |wi| {
                                wi.audio.tuning.mix_mode = AudioMixMode::Replace;
                            });
                        })
                        .child(text("Replace").font(type_::MONO_CAPTION).color(
                            if cur_mix == AudioMixMode::Replace {
                                Color::WHITE
                            } else {
                                t.text
                            },
                        )),
                    tips,
                    "Use generated audio as the video's audio track (replaces any existing audio)",
                ))
                .child(tip(
                    el().key("wi-audio-mix-blend")
                        .role("radio")
                        .checked(cur_mix == AudioMixMode::Mix)
                        .label(AudioMixMode::Mix.label())
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(8.0)
                        .py(3.0)
                        .radius(4.0)
                        .fill(if cur_mix == AudioMixMode::Mix {
                            accent
                        } else {
                            t.control_track
                        })
                        .on_press(move |s: &mut State| {
                            s.mutate_work_item_autosave(&id_mix_blend, |wi| {
                                wi.audio.tuning.mix_mode = AudioMixMode::Mix;
                            });
                        })
                        .child(text("Mix").font(type_::MONO_CAPTION).color(
                            if cur_mix == AudioMixMode::Mix {
                                Color::WHITE
                            } else {
                                t.text
                            },
                        )),
                    tips,
                    "Blend generated audio with any built-in video audio (e.g. LTX-2 dialogue + MusicGen score)",
                )),
        );
    form = form.child(mix_row);

    let cur_gain = audio.tuning.gain_db;
    let id_gain_set = id_for_cb.clone();
    let id_gain_def = id_for_cb.clone();
    form = form.child(simple_slider_row(
        "wi-audio-gain",
        "Track Gain (dB)",
        "Output loudness offset in decibels applied when merging audio into the final MP4 (0.0 dB = unity)",
        cur_gain,
        -12.0,
        6.0,
        0.5,
        false,
        cur_gain.abs() < 0.05,
        !(-12.0..=6.0).contains(&cur_gain),
        "0.0".to_owned(),
        tips,
        t,
        accent,
        move |s: &mut State, v: f32| {
            let snapped = (v * 2.0).round() / 2.0;
            s.mutate_work_item_autosave(&id_gain_set, |wi| {
                wi.audio.tuning.gain_db = snapped;
            });
        },
        Some(move |s: &mut State| {
            s.mutate_work_item_autosave(&id_gain_def, |wi| {
                wi.audio.tuning.gain_db = if wi.audio.tuning.gain_db.abs() < 0.05 {
                    -3.0
                } else {
                    0.0
                };
            });
        }),
    ));

    // Prompt Expansion toggles
    let id_aexp = id_for_cb.clone();
    let exp_tip = if llm_enabled {
        format!(
            "Autotune this audio prompt for {} using Local LLM and the parent video visual context.",
            adapter.label()
        )
    } else {
        "Prompt Expansion unavailable: Enable Local LLM and select a GGUF model in System Config first.".to_owned()
    };
    form = form.child(simple_toggle_row_enabled(
        "wi-audio-expand-prompt",
        "wi-audio-expand-prompt-knob",
        "Prompt Expansion",
        exp_tip,
        audio.expand_prompt,
        llm_enabled,
        tips,
        t,
        accent,
        move |s| {
            let mut now_on = false;
            s.mutate_work_item_autosave(&id_aexp, |wi| {
                wi.audio.expand_prompt = !wi.audio.expand_prompt;
                now_on = wi.audio.expand_prompt;
            });
            if now_on {
                s.expanded_audio_prompt_sections.insert(id_aexp.clone());
            } else {
                s.expanded_audio_prompt_sections.remove(&id_aexp);
            }
        },
    ));
    if caps.uses_negative_prompt && llm_enabled && audio.expand_prompt {
        let id_aneg = id_for_cb.clone();
        form = form.child(simple_toggle_row(
            "wi-audio-expand-neg",
            "wi-audio-expand-neg-knob",
            "Auto-generate Negative Prompt",
            "Ask the local LLM to also generate a tailored audio negative prompt",
            audio.expand_negative_prompt,
            tips,
            t,
            accent,
            move |s| {
                s.mutate_work_item_autosave(&id_aneg, |wi| {
                    wi.audio.expand_negative_prompt = !wi.audio.expand_negative_prompt;
                });
            },
        ));
    }

    // Audio Generation Parameters
    let id_seed = id_for_cb.clone();
    let seed_row = tip(
        row()
            .w_full()
            .items_center()
            .gap(8.0)
            .child(text("Seed").w(120.0).font(type_::LABEL).color(t.text))
            .child(
                text_input(&s.simple_audio_tuning.seed, type_::MONO_CAPTION)
                    .key("wi-audio-seed")
                    .label("Audio RNG seed")
                    .grow(1.0)
                    .min_w(90.0)
                    .px(8.0)
                    .py(4.0)
                    .radius(radius::SM)
                    .fill(t.card)
                    .border(1.0, t.card_border)
                    .color(t.text)
                    .on_edit(|s: &mut State| &mut s.simple_audio_tuning.seed)
                    .on_submit(|s: &mut State, _tx: &mut Tx| {
                        s.autosave_simple_audio_tuning_from_edits()
                    }),
            )
            .child(tip(
                el().key("wi-audio-seed-refresh")
                    .role("button")
                    .label("Randomize audio seed")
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
                            wi.audio.tuning.seed = next_seed;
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
        "Deterministic RNG seed for reproducible audio synthesis",
    );

    form = form
        .child(hairline(t.separator))
        .child(section_header_with_help(
            "AUDIO PARAMETERS",
            "audio",
            "Open Knowledge Base: Audio Generation Parameters",
            tips,
            t,
            accent,
        ))
        .child(seed_row);

    if caps.uses_steps {
        let (st_min, st_max, st_def) = workspace::audio_steps_range(adapter, &audio.model_id);
        let cur_steps = audio.tuning.steps;
        let out_of_range = cur_steps < st_min || cur_steps > st_max;
        let id_st_set = id_for_cb.clone();
        let id_st_def = id_for_cb.clone();
        form = form.child(simple_slider_row(
            "wi-audio-steps",
            "Steps",
            "Denoising / flow-matching steps for this audio model",
            cur_steps as f32,
            st_min as f32,
            st_max as f32,
            1.0,
            true,
            cur_steps == st_def && !out_of_range,
            out_of_range,
            st_def.to_string(),
            tips,
            t,
            accent,
            move |s: &mut State, v: f32| {
                let stepped = v.round().clamp(st_min as f32, st_max as f32) as u32;
                s.mutate_work_item_autosave(&id_st_set, |wi| {
                    wi.audio.tuning.steps = stepped;
                });
            },
            Some(move |s: &mut State| {
                s.mutate_work_item_autosave(&id_st_def, |wi| {
                    wi.audio.tuning.steps = if wi.audio.tuning.steps == st_def {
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

    if caps.uses_guidance_scale {
        let (g_min, g_max, g_def) = workspace::audio_guidance_range(adapter, &audio.model_id);
        let use_def = audio.tuning.guidance_scale.is_none();
        let cur_g = audio.tuning.guidance_scale.unwrap_or(g_def);
        let out_of_range = !use_def && (cur_g < g_min || cur_g > g_max);
        let id_g_set = id_for_cb.clone();
        let id_g_def = id_for_cb.clone();
        form = form.child(simple_slider_row(
            "wi-audio-guidance",
            "Guidance Scale",
            "Classifier-free guidance strength (higher adheres more strictly to the audio prompt)",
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
                    wi.audio.tuning.guidance_scale = Some(snapped);
                });
            },
            Some(move |s: &mut State| {
                s.mutate_work_item_autosave(&id_g_def, |wi| {
                    wi.audio.tuning.guidance_scale = if wi.audio.tuning.guidance_scale.is_some() {
                        None
                    } else {
                        Some(g_def)
                    };
                });
            }),
        ));
    }

    if caps.uses_audio_temperature {
        let (t_min, t_max, t_def) = workspace::audio_temperature_range(adapter);
        let use_def = audio.tuning.temperature.is_none();
        let cur_t = audio.tuning.temperature.unwrap_or(t_def);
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
                    wi.audio.tuning.temperature = Some(snapped);
                });
            },
            Some(move |s: &mut State| {
                s.mutate_work_item_autosave(&id_t_def, |wi| {
                    wi.audio.tuning.temperature = if wi.audio.tuning.temperature.is_some() {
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
        let use_def = audio.tuning.top_k.is_none();
        let cur_k = audio.tuning.top_k.unwrap_or(k_def);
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
                    wi.audio.tuning.top_k = Some(snapped);
                });
            },
            Some(move |s: &mut State| {
                s.mutate_work_item_autosave(&id_k_def, |wi| {
                    wi.audio.tuning.top_k = if wi.audio.tuning.top_k.is_some() {
                        None
                    } else {
                        Some(k_def)
                    };
                });
            }),
        ));
    }

    if caps.uses_audio_strength {
        let use_def = audio.tuning.audio_strength.is_none();
        let cur_as = audio.tuning.audio_strength.unwrap_or(0.75);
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
                    wi.audio.tuning.audio_strength = Some(snapped);
                });
            },
            Some(move |s: &mut State| {
                s.mutate_work_item_autosave(&id_as_def, |wi| {
                    wi.audio.tuning.audio_strength = if wi.audio.tuning.audio_strength.is_some() {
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
        let cur_vp = audio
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
                    wi.audio.tuning.voice_preset = (!val.is_empty()).then_some(val);
                });
            },
        ));
    }

    // Audio References card
    let a_drop_key = format!("tuning-audio-inputs-{}", item.id);
    let a_drop_key_p = a_drop_key.clone();
    let a_drop_key_f = a_drop_key.clone();
    let a_hovered = s.drag_hover_target.as_deref() == Some(a_drop_key.as_str());
    let id_drop_in = id_for_cb.clone();
    let id_drop_os = id_for_cb.clone();
    let mut a_refs_card = col()
        .key("tuning-audio-inputs-dropzone")
        .w_full()
        .gap(6.0)
        .padding(if a_hovered { 6.0 } else { 0.0 })
        .radius(radius::SM)
        .fill(if a_hovered {
            accent.alpha(0.14)
        } else {
            t.bg.alpha(0.0)
        })
        .border(1.0, if a_hovered { accent } else { t.bg.alpha(0.0) })
        .on_payload_hover(move |s: &mut State, hover, _tx: &mut Tx| {
            if hover.phase() == PayloadHoverPhase::Leave {
                if s.drag_hover_target.as_deref() == Some(a_drop_key_p.as_str()) {
                    s.drag_hover_target = None;
                }
            } else {
                s.drag_hover_target = Some(a_drop_key_p.clone());
            }
        })
        .on_payload_drop_as(
            move |s: &mut State, dragged: &LigmaDragItem, _pt, _tx: &mut Tx| {
                s.attach_dropped_item_to_work_item_audio(&id_drop_in, dragged);
            },
        )
        .on_drop_hover(move |s: &mut State, hovered: bool, _tx: &mut Tx| {
            if hovered {
                s.drag_hover_target = Some(a_drop_key_f.clone());
            } else if s.drag_hover_target.as_deref() == Some(a_drop_key_f.as_str()) {
                s.drag_hover_target = None;
            }
        })
        .on_drop_files(move |s: &mut State, files: &[PathBuf], _tx: &mut Tx| {
            s.drag_hover_target = None;
            if !files.is_empty() {
                s.spawn_import_audio_reference_files(id_drop_os.clone(), files.to_vec());
            }
        })
        .child(hairline(t.separator))
        .child(section_header_with_help(
            format!("AUDIO REFERENCES ({})", audio.inputs.len()),
            "work-items",
            "Open Knowledge Base: Audio References & Chaining",
            tips,
            t,
            accent,
        ));

    if audio.inputs.is_empty() {
        a_refs_card = a_refs_card.child(
            text("Drop audio files (.wav, .mp3, .flac, .ogg, .m4a) here for melody/style conditioning, or browse below.")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        );
    } else {
        let danger = tok::accent(2, s.config.dark_mode);
        for (a_idx, inp) in audio.inputs.iter().enumerate() {
            let desc = match inp {
                WorkInput::AssetFile { path, role } => format!("[{}] {}", role.label(), path),
                WorkInput::OutputRef { output_id, role } => {
                    let path = handle
                        .project
                        .output_record_by_id(output_id)
                        .map(|r| r.path.as_str())
                        .unwrap_or("missing output");
                    format!("[{}] {}", role.label(), path)
                }
                WorkInput::WorkItemOutput { work_item_id, role } => {
                    let up_name = handle
                        .project
                        .work_items
                        .iter()
                        .find(|w| w.id == *work_item_id)
                        .map(|w| w.name.as_str())
                        .unwrap_or(work_item_id.as_str());
                    format!("[{}] output of {}", role.label(), up_name)
                }
            };
            let id_rm = id_for_cb.clone();
            a_refs_card = a_refs_card.child(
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
                            .font(type_::MONO_CAPTION)
                            .color(t.text)
                            .truncate(),
                    )
                    .child(tip(
                        el().key(format!("wi-audio-rm-input-{a_idx}"))
                            .role("button")
                            .label("Remove audio reference")
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .size(18.0, 18.0)
                            .radius(4.0)
                            .center()
                            .hover_fill(danger.alpha(0.25))
                            .on_press(move |s: &mut State| {
                                s.mutate_work_item_autosave(&id_rm, |wi| {
                                    wi.audio.remove_input(a_idx);
                                });
                            })
                            .child(text("x").font(type_::MONO_CAPTION).color(t.text_secondary)),
                        tips,
                        "Detach this audio reference",
                    )),
            );
        }
    }

    let id_browse_a = id_for_cb.clone();
    a_refs_card = a_refs_card.child(tip(
        secondary_button_tx(
            "wi-audio-browse-ref-btn",
            "+ Browse Audio Reference...",
            t,
            accent,
            move |s: &mut State, tx: &mut Tx| {
                s.open_audio_reference_file_picker(id_browse_a.clone(), tx);
            },
        )
        .w_full(),
        tips,
        "Select audio reference file(s) (.wav, .mp3, .flac, .ogg, .m4a) to copy into assets/",
    ));

    form.child(a_refs_card)
}
