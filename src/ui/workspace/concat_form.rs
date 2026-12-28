//! Shared UI controls for Video Concatenation, FFmpeg/RIFE Transitions, AI Seam Trimming,
//! and multi-clip sequencing (used by both standalone `WorkItemKind::VideoConcat` and
//! multi-clip `ModelAdapter::VideoPostProcess`).

use std::path::PathBuf;

use rune::tok::{Theme, radius, type_};
use rune::{Color, Cursor, El, PayloadHoverPhase, ScrollSpec, Tx, col, el, hairline, row, text};

use crate::project::{
    CONCAT_AUDIO_XFADE_MAX_S, CONCAT_DURATION_MAX_S, CONCAT_DURATION_MIN_S,
    CONCAT_MORPH_FRAMES_MAX, CONCAT_MORPH_FRAMES_MIN, CONCAT_TRIM_FRAMES_MAX, ConcatConfig,
    ConcatTransitionKind, PostProcessAudioMode, ProjectHandle, VideoCodec, VideoQualityPreset,
    WorkInput, WorkItem, WorkItemKind, is_video_path, sync_video_output_extension,
};
use crate::ui::widgets::{
    secondary_button_tx, section_header_with_help, simple_dropdown, simple_field_row,
    simple_slider_row, simple_toggle_row, tip,
};
use crate::workspace;
use crate::{DragHoverTarget, LigmaDragItem, State};

const LABEL_W: f32 = 108.0;

fn mutate_concat(s: &mut State, item_id: &str, f: impl FnOnce(&mut ConcatConfig)) {
    s.mutate_work_item_autosave(item_id, |wi| {
        f(&mut wi.tuning.concat);
        wi.tuning.concat.sanitize();
    });
}

#[allow(clippy::too_many_arguments)]
fn concat_slider(
    item_id: &str,
    key: &'static str,
    label: &'static str,
    tooltip: &'static str,
    cur: f32,
    range: (f32, f32),
    step: f32,
    integer: bool,
    default: f32,
    tips: bool,
    t: Theme,
    accent: Color,
    set: impl Fn(&mut ConcatConfig, f32) + Clone + 'static,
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
            mutate_concat(s, &id_set, |c| set(c, snapped));
        },
        Some(move |s: &mut State| {
            mutate_concat(s, &id_def, |c| set_def(c, default));
        }),
    )
}

fn concat_pill_row(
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
fn concat_pill_btn(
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

/// Shared multi-clip input card with single & multi-select drag-and-drop, Up/Down clip reordering,
/// per-join transition override selectors, Chain Video dropdown, and + Browse Video File button.
#[allow(clippy::too_many_arguments)]
pub(super) fn video_clips_card(
    s: &State,
    handle: &ProjectHandle,
    item: &WorkItem,
    key_prefix: &'static str,
    tips: bool,
    t: Theme,
    accent: Color,
) -> El {
    let id_base = item.id.clone();
    let id_drop_p = id_base.clone();
    let id_drop_f = id_base.clone();
    let id_accept = id_base.clone();
    let drop_target = DragHoverTarget::WorkItemRefs(id_base.clone());
    let is_hovered = s.drag_hover_target.as_ref() == Some(&drop_target);
    let drop_p = drop_target.clone();
    let drop_f = drop_target;
    let concat = &item.tuning.concat;

    let heading = if item.inputs.len() > 1 {
        format!("INPUT VIDEOS ({})", item.inputs.len())
    } else {
        format!("INPUT VIDEO ({})", item.inputs.len())
    };

    let mut card = col()
        .key(format!("{key_prefix}-input-video-card"))
        .w_full()
        .padding(8.0)
        .gap(6.0)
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
                LigmaDragItem::MultiAssets { rel_paths } => {
                    rel_paths.iter().any(|p| is_video_path(p))
                }
                LigmaDragItem::MultiOutputs { items } => {
                    items.iter().any(|(_, p)| is_video_path(p))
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
                LigmaDragItem::Folder { .. } => false,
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
                .gap(6.0)
                .child(text(heading).font(type_::SECTION).color(t.text_secondary))
                .child(
                    text("Drag 1+ clips from Outputs, Assets, or Work Items")
                        .shrink()
                        .min_w(0.0)
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary)
                        .truncate(),
                ),
        );

    if item.inputs.is_empty() {
        let empty_msg = if item.kind == WorkItemKind::VideoConcat {
            "Attach two or more video clips (.mp4, .mov, .mkv, .webm) in playback order — drag clips here (multi-select supported), chain upstream Video/Concat work items below, or click Browse."
        } else {
            "Attach one or more source video clips (.mp4, .mov, .mkv, .webm) to post-process — attaching 2+ clips automatically enables Clip Stitching & Transitions."
        };
        card = card.child(
            text(empty_msg)
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        );
    } else {
        let danger = crate::ui::widgets::semantic_colors(s.config.dark_mode).danger;
        let clip_count = item.inputs.len();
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
            let id_up_mv = id_base.clone();
            let id_dn_mv = id_base.clone();
            let id_rm = id_base.clone();

            let mut actions = row().items_center().gap(3.0);
            if clip_count >= 2 {
                if inp_idx > 0 {
                    actions = actions.child(tip(
                        el().key(format!("{key_prefix}-move-up-{inp_idx}"))
                            .role("button")
                            .label(format!("Move clip {} earlier", inp_idx + 1))
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .size(18.0, 18.0)
                            .radius(4.0)
                            .center()
                            .fill(t.control_track)
                            .hover_fill(t.hover)
                            .on_press(move |s: &mut State| {
                                s.mutate_work_item_autosave(&id_up_mv, |wi| {
                                    wi.move_input(inp_idx, -1);
                                });
                            })
                            .child(text("↑").font(type_::MONO_CAPTION).color(t.text_secondary)),
                        tips,
                        "Move this clip earlier in the timeline",
                    ));
                }
                if inp_idx + 1 < clip_count {
                    actions = actions.child(tip(
                        el().key(format!("{key_prefix}-move-dn-{inp_idx}"))
                            .role("button")
                            .label(format!("Move clip {} later", inp_idx + 1))
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .size(18.0, 18.0)
                            .radius(4.0)
                            .center()
                            .fill(t.control_track)
                            .hover_fill(t.hover)
                            .on_press(move |s: &mut State| {
                                s.mutate_work_item_autosave(&id_dn_mv, |wi| {
                                    wi.move_input(inp_idx, 1);
                                });
                            })
                            .child(text("↓").font(type_::MONO_CAPTION).color(t.text_secondary)),
                        tips,
                        "Move this clip later in the timeline",
                    ));
                }
            }
            actions = actions.child(tip(
                el().key(format!("{key_prefix}-rm-input-{inp_idx}"))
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
            ));

            let prefix_tag = if clip_count >= 2 {
                format!("#{} ", inp_idx + 1)
            } else {
                "[Video Clip] ".to_owned()
            };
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
                        text(format!("{prefix_tag}{desc}"))
                            .shrink()
                            .min_w(0.0)
                            .font(type_::MONO_CAPTION)
                            .color(t.text)
                            .truncate(),
                    )
                    .child(actions),
            );

            // Per-join transition override pill between clip `inp_idx` and clip `inp_idx + 1`
            if inp_idx + 1 < clip_count {
                let join_dd_key = format!("{key_prefix}-join-dd-{inp_idx}");
                let join_open = s.open_dropdown.as_deref() == Some(join_dd_key.as_str());
                let ov = concat.join_override(inp_idx);
                let is_custom = ov.is_some();
                let join_lbl = if let Some(o) = ov {
                    format!(
                        "Join {}→{}: {} (custom)",
                        inp_idx + 1,
                        inp_idx + 2,
                        o.transition.short_label()
                    )
                } else {
                    format!(
                        "Join {}→{}: Default ({})",
                        inp_idx + 1,
                        inp_idx + 2,
                        concat.transition.short_label()
                    )
                };
                let dd_toggle_key = join_dd_key.clone();
                card = card.child(
                    row()
                        .w_full()
                        .pl(12.0)
                        .items_center()
                        .child(tip(
                            el().key(format!("{key_prefix}-join-btn-{inp_idx}"))
                                .role("button")
                                .label(join_lbl.clone())
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .px(7.0)
                                .py(2.0)
                                .radius(4.0)
                                .fill(if is_custom {
                                    accent.alpha(0.16)
                                } else {
                                    t.card
                                })
                                .hover_fill(accent.alpha(0.22))
                                .border(
                                    1.0,
                                    if is_custom || join_open {
                                        accent.alpha(0.50)
                                    } else {
                                        t.card_border
                                    },
                                )
                                .on_press(move |s: &mut State| {
                                    if s.open_dropdown.as_deref() == Some(dd_toggle_key.as_str()) {
                                        s.open_dropdown = None;
                                    } else {
                                        s.open_dropdown = Some(dd_toggle_key.clone());
                                    }
                                })
                                .child(
                                    text(format!(
                                        "{join_lbl} {}",
                                        if join_open { "▴" } else { "▾" }
                                    ))
                                    .font(type_::MONO_CAPTION)
                                    .color(if is_custom { accent } else { t.text_secondary }),
                                ),
                            tips,
                            "Override the transition specifically for this clip join (or inherit the default transition)",
                        )),
                );

                if join_open {
                    let id_def = id_base.clone();
                    let mut opts =
                        col()
                            .key(format!("{key_prefix}-join-menu-{inp_idx}"))
                            .w_full()
                            .max_h(168.0)
                            .min_h(0.0)
                            .scroll(ScrollSpec::default())
                            .padding(4.0)
                            .gap(2.0)
                            .radius(radius::SM)
                            .fill(t.card)
                            .border(1.0, t.card_border)
                            .child(
                                el().key(format!("{key_prefix}-join-{inp_idx}-opt-default"))
                                    .role("button")
                                    .label("Use Default Transition")
                                    .focusable(true)
                                    .cursor(Cursor::Pointer)
                                    .w_full()
                                    .px(8.0)
                                    .py(4.0)
                                    .radius(4.0)
                                    .fill(if !is_custom {
                                        accent.alpha(0.14)
                                    } else {
                                        t.bg.alpha(0.0)
                                    })
                                    .hover_fill(t.hover)
                                    .on_press(move |s: &mut State| {
                                        s.open_dropdown = None;
                                        mutate_concat(s, &id_def, |c| {
                                            c.set_join_override(inp_idx, None);
                                        });
                                    })
                                    .child(
                                        text(format!(
                                            "Use Default ({})",
                                            concat.transition.short_label()
                                        ))
                                        .font(type_::MONO_CAPTION)
                                        .color(if !is_custom { accent } else { t.text }),
                                    ),
                            );
                    for kind in ConcatTransitionKind::ALL {
                        let id_k = id_base.clone();
                        let selected_k = ov.is_some_and(|o| o.transition == kind);
                        opts = opts.child(tip(
                            el().key(format!("{key_prefix}-join-{inp_idx}-opt-{}", kind.id()))
                                .role("button")
                                .label(kind.label())
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .w_full()
                                .px(8.0)
                                .py(4.0)
                                .radius(4.0)
                                .fill(if selected_k {
                                    accent.alpha(0.14)
                                } else {
                                    t.bg.alpha(0.0)
                                })
                                .hover_fill(t.hover)
                                .on_press(move |s: &mut State| {
                                    s.open_dropdown = None;
                                    mutate_concat(s, &id_k, |c| {
                                        c.set_join_override(inp_idx, Some(kind));
                                    });
                                })
                                .child(
                                    text(kind.label())
                                        .font(type_::MONO_CAPTION)
                                        .color(if selected_k { accent } else { t.text }),
                                ),
                            tips,
                            kind.tooltip(),
                        ));
                    }
                    card = card.child(opts);
                }
            }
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
                format!("Append `{}` (`{}`) as a clip", w.name, w.output_path),
            )
        })
        .collect();
    if !upstream_opts.is_empty() {
        let id_up = id_base.clone();
        let dd_key = if key_prefix == "pp" {
            "pp-add-upstream"
        } else {
            "concat-add-upstream"
        };
        card = card.child(simple_dropdown(
            dd_key,
            "Chain Video",
            "Append an upstream Video, Post-Process, or Concat work item's output to the clip list",
            "Add upstream video...".to_owned(),
            upstream_opts,
            s.open_dropdown.as_deref() == Some(dd_key),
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
                    if !wi.inputs.contains(&next) {
                        wi.inputs.push(next);
                    }
                });
            },
        ));
    }

    let id_browse = id_base;
    let browse_key = if key_prefix == "pp" {
        "pp-browse-video-btn"
    } else {
        "concat-browse-video-btn"
    };
    card.child(tip(
        secondary_button_tx(
            browse_key,
            "+ Browse Video File...",
            t,
            accent,
            move |s: &mut State, tx: &mut Tx| {
                s.open_reference_file_picker(id_browse.clone(), tx);
            },
        )
        .w_full(),
        tips,
        "Choose video file(s) (.mp4, .mov, .mkv, .webm) from disk to copy into assets/ and append to the clip list",
    ))
}

/// Shared Transition & AI Seam Stitching controls used by both `VideoConcat` and multi-clip
/// `VideoPostProcess`.
#[allow(clippy::too_many_arguments)]
pub(super) fn concat_transitions_body(
    s: &State,
    item: &WorkItem,
    key_prefix: &'static str,
    tips: bool,
    t: Theme,
    accent: Color,
) -> El {
    let id_base = item.id.clone();
    let concat = &item.tuning.concat;
    let clip_count = item.inputs.len();
    let joins = clip_count.saturating_sub(1);

    let any_xfade = concat.transition.uses_duration()
        || (0..joins).any(|i| concat.effective_join_transition(i).uses_duration());
    let any_rife = concat.transition.is_rife_morph() || concat.uses_rife_morph(clip_count);

    let trans_opts: Vec<(String, String, String)> = ConcatTransitionKind::ALL
        .iter()
        .map(|k| {
            (
                k.id().to_owned(),
                k.label().to_owned(),
                k.tooltip().to_owned(),
            )
        })
        .collect();
    let trans_dd_key = if key_prefix == "pp" {
        "pp-concat-transition"
    } else {
        "concat-transition"
    };
    let id_trans = id_base.clone();
    let mut body = col().w_full().gap(8.0).child(simple_dropdown(
        trans_dd_key,
        "Default Transition",
        "Default transition applied between every pair of clips (individual joins can be overridden in the clip list above)",
        concat.transition.label().to_owned(),
        trans_opts,
        s.open_dropdown.as_deref() == Some(trans_dd_key),
        tips,
        t,
        accent,
        move |s, val| {
            if let Some(kind) = ConcatTransitionKind::ALL.into_iter().find(|k| k.id() == val) {
                mutate_concat(s, &id_trans, |c| c.transition = kind);
            }
        },
    ));

    if any_xfade {
        body = body.child(concat_slider(
            &id_base,
            if key_prefix == "pp" {
                "pp-concat-dur"
            } else {
                "concat-dur"
            },
            "Transition Duration (s)",
            "Overlap duration in seconds for FFmpeg crossfade/dissolve/dip/wipe transitions (auto-clamped safely for short clips). 0.15s-0.35s Dissolve works best for AI seams.",
            concat.transition_duration_s,
            (CONCAT_DURATION_MIN_S, CONCAT_DURATION_MAX_S),
            0.05,
            false,
            0.35,
            tips,
            t,
            accent,
            |c, v| c.transition_duration_s = v,
        ));
    }

    if any_rife {
        body = body.child(concat_slider(
            &id_base,
            if key_prefix == "pp" {
                "pp-concat-morph-frames"
            } else {
                "concat-morph-frames"
            },
            "Morph Bridge Frames",
            "Number of intermediate warped frames synthesized with RIFE v4.x between Clip A's tail and Clip B's head (4-10 frames is ideal for smooth AI camera/pose joins; falls back to Crossfade if PyTorch/RIFE is unavailable)",
            concat.morph_frames as f32,
            (CONCAT_MORPH_FRAMES_MIN as f32, CONCAT_MORPH_FRAMES_MAX as f32),
            1.0,
            true,
            6.0,
            tips,
            t,
            accent,
            |c, v| c.morph_frames = v.round() as u32,
        ));
    }

    body = body.child(concat_slider(
        &id_base,
        if key_prefix == "pp" {
            "pp-concat-audio-xfade"
        } else {
            "concat-audio-xfade"
        },
        "Audio De-Click (s)",
        "Short micro fade-out/fade-in at Hard Cut joins to eliminate audio pops without breaking A/V sync (0.00 s keeps Hard Cuts eligible for lossless copy; xfade transitions automatically apply matching acrossfade)",
        concat.audio_crossfade_s,
        (0.0, CONCAT_AUDIO_XFADE_MAX_S.min(1.0)),
        0.05,
        false,
        0.0,
        tips,
        t,
        accent,
        |c, v| c.audio_crossfade_s = v,
    ));

    // AI Seam Cleanup controls
    let id_dedup = id_base.clone();
    body = body
        .child(hairline(t.separator))
        .child(
            text("AI BOUNDARY SEAM CLEANUP")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary),
        )
        .child(simple_toggle_row(
            if key_prefix == "pp" {
                "pp-concat-dedup"
            } else {
                "concat-dedup"
            },
            if key_prefix == "pp" {
                "pp-concat-dedup-knob"
            } else {
                "concat-dedup-knob"
            },
            "Drop Duplicate Bridge Frame",
            "Auto-detect when Clip A's last frame matches Clip B's first frame (common in FLF2V / last-frame-chained AI clips) and drop 1 duplicate frame to eliminate visible 2-frame stutters",
            concat.drop_duplicate_bridge_frame,
            tips,
            t,
            accent,
            move |s| {
                mutate_concat(s, &id_dedup, |c| {
                    c.drop_duplicate_bridge_frame = !c.drop_duplicate_bridge_frame;
                });
            },
        ))
        .child(concat_slider(
            &id_base,
            if key_prefix == "pp" {
                "pp-concat-trim-end"
            } else {
                "concat-trim-end"
            },
            "Join Tail Trim (f)",
            "Drop the last N frames from outgoing clips (#1..#N-1) before each join to remove AI tail drift/blur (preserves the final clip's ending)",
            concat.trim_end_frames as f32,
            (0.0, CONCAT_TRIM_FRAMES_MAX as f32),
            1.0,
            true,
            0.0,
            tips,
            t,
            accent,
            |c, v| c.trim_end_frames = v.round() as u32,
        ))
        .child(concat_slider(
            &id_base,
            if key_prefix == "pp" {
                "pp-concat-trim-start"
            } else {
                "concat-trim-start"
            },
            "Join Head Trim (f)",
            "Drop the first N frames from incoming clips (#2..#N) at each join to remove AI frame-1 keyframe pop (preserves Clip 1's opening)",
            concat.trim_start_frames as f32,
            (0.0, CONCAT_TRIM_FRAMES_MAX as f32),
            1.0,
            true,
            0.0,
            tips,
            t,
            accent,
            |c, v| c.trim_start_frames = v.round() as u32,
        ));

    body
}

/// Dedicated Simple Tuning form for standalone `WorkItemKind::VideoConcat` work items.
pub(super) fn simple_concat_view(s: &State, item_id: &str, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let Some(handle) = &s.active_project else {
        return col();
    };
    let Some(item) = handle.project.work_items.iter().find(|w| w.id == item_id) else {
        return col();
    };

    let id_base = item.id.clone();
    let concat = &item.tuning.concat;

    let summary_text = format!(
        "{} · {}",
        concat.compact_summary(item.inputs.len()),
        if concat.lossless_copy_when_matching && concat.transition == ConcatTransitionKind::HardCut
        {
            format!("Lossless copy or {}", concat.encoding.codec.short_label())
        } else {
            concat.encoding.codec.short_label().to_owned()
        }
    );

    let mut form = col()
        .key(format!("simple-concat-config-{item_id}"))
        .grow(1.0)
        .w_full()
        .min_h(0.0)
        .scroll(ScrollSpec::default())
        .padding(12.0)
        .gap(10.0)
        .child(section_header_with_help(
            "VIDEO CONCAT & TRANSITIONS (CAT)",
            "post-process",
            "Open Knowledge Base: Video Post-Processing & Multi-Clip Stitching Guide",
            tips,
            t,
            accent,
        ))
        .child(
            row()
                .key("concat-summary-banner")
                .w_full()
                .px(10.0)
                .py(6.0)
                .radius(radius::SM)
                .fill(accent.alpha(0.10))
                .border(1.0, accent.alpha(0.32))
                .items_center()
                .justify_between()
                .gap(8.0)
                .child(text("Timeline").font(type_::MONO_CAPTION).color(accent))
                .child(
                    text(summary_text)
                        .shrink()
                        .min_w(0.0)
                        .font(type_::MONO_CAPTION)
                        .color(t.text)
                        .truncate(),
                ),
        )
        .child(simple_field_row(
            "wi-output-path",
            "Output Path",
            "Project-relative path where the concatenated video will be saved (extension syncs automatically when switching re-encode codecs)",
            &s.simple_tuning.output_path,
            "outputs/concat-1.mp4",
            tips,
            t,
            |s| &mut s.simple_tuning.output_path,
        ))
        .child(video_clips_card(
            s, handle, item, "concat", tips, t, accent,
        ));

    // Transitions & AI Seam Stitching card
    form = form.child(
        col()
            .key("concat-transitions-card")
            .w_full()
            .padding(8.0)
            .gap(8.0)
            .radius(radius::SM)
            .fill(t.card.alpha(0.45))
            .border(1.0, t.card_border)
            .child(
                text("TRANSITIONS & SEAM STITCHING")
                    .font(type_::SECTION)
                    .color(t.text_secondary),
            )
            .child(concat_transitions_body(s, item, "concat", tips, t, accent)),
    );

    // Output Frame Rate & Encoding card
    let mut fps_pills: Vec<El> = Vec::new();
    let id_fps_match = id_base.clone();
    fps_pills.push(concat_pill_btn(
        "wi-fps-match",
        "Match Clip 1 FPS",
        "Match Clip 1",
        concat.target_fps.is_none(),
        "Keep Clip 1's exact frame rate (including 48/60 fps from RIFE post-processing)",
        tips,
        t,
        accent,
        move |s| mutate_concat(s, &id_fps_match, |c| c.target_fps = None),
    ));
    for &fps_v in &[16u32, 24, 30, 48, 60] {
        let id_f = id_base.clone();
        fps_pills.push(concat_pill_btn(
            format!("wi-fps-{fps_v}"),
            format!("{fps_v} fps"),
            format!("{fps_v}"),
            concat.target_fps == Some(fps_v),
            format!("Resample concatenated output to constant {fps_v} fps"),
            tips,
            t,
            accent,
            move |s| mutate_concat(s, &id_f, |c| c.target_fps = Some(fps_v)),
        ));
    }

    let codec_pills: Vec<El> = VideoCodec::ALL
        .iter()
        .map(|&codec| {
            let id_c = id_base.clone();
            concat_pill_btn(
                format!("concat-codec-{}", codec.id()),
                codec.label(),
                codec.short_label(),
                concat.encoding.codec == codec,
                format!("Re-encode with {}", codec.label()),
                tips,
                t,
                accent,
                move |s| {
                    s.mutate_work_item_autosave(&id_c, |wi| {
                        wi.tuning.concat.encoding.codec = codec;
                        wi.tuning.concat.encoding.crf =
                            wi.tuning.concat.encoding.quality.default_crf_for(codec);
                        wi.tuning.concat.sanitize();
                        wi.output_path = sync_video_output_extension(&wi.output_path, codec);
                    });
                    s.sync_simple_edits_from_selection();
                },
            )
        })
        .collect();

    let id_lossless = id_base.clone();
    let mut enc_card = col()
        .key("concat-encoding-card")
        .w_full()
        .padding(8.0)
        .gap(8.0)
        .radius(radius::SM)
        .fill(t.card.alpha(0.45))
        .border(1.0, t.card_border)
        .child(
            text("OUTPUT & ENCODING")
                .font(type_::SECTION)
                .color(t.text_secondary),
        )
        .child(concat_pill_row(
            "Frame Rate",
            "Match Clip 1's native frame rate (required for lossless copy) or enforce a constant target FPS",
            fps_pills,
            tips,
            t,
        ))
        .child(simple_toggle_row(
            "concat-lossless-copy",
            "concat-lossless-copy-knob",
            "Lossless Copy When Matching",
            "Use zero-loss ffmpeg -c copy when all joins are Hard Cut with no trims/FPS override and every clip matches in codec, pixel format, dimensions, FPS, and audio",
            concat.lossless_copy_when_matching,
            tips,
            t,
            accent,
            move |s| {
                mutate_concat(s, &id_lossless, |c| {
                    c.lossless_copy_when_matching = !c.lossless_copy_when_matching;
                });
            },
        ))
        .child(concat_pill_row(
            "Re-encode Codec",
            "Codec used whenever transitions, seam trims, FPS overrides, or mismatched clips require re-encoding (preserves 10-bit H.265 or ProRes 422 HQ instead of downgrading to 8-bit H.264)",
            codec_pills,
            tips,
            t,
        ));

    if concat.encoding.codec != VideoCodec::ProRes422Hq {
        let cur_codec = concat.encoding.codec;
        let q_pills: Vec<El> = [
            VideoQualityPreset::WebCompact,
            VideoQualityPreset::HighQuality,
            VideoQualityPreset::NearLossless,
        ]
        .iter()
        .map(|&q| {
            let id_q = id_base.clone();
            concat_pill_btn(
                format!("concat-quality-{}", q.id()),
                q.label_for(cur_codec),
                q.label_for(cur_codec),
                concat.encoding.quality == q,
                "Set CRF target for re-encoded output",
                tips,
                t,
                accent,
                move |s| {
                    mutate_concat(s, &id_q, |c| {
                        c.encoding.quality = q;
                        c.encoding.crf = q.default_crf_for(c.encoding.codec);
                    });
                },
            )
        })
        .collect();
        let (min_crf, max_crf) = cur_codec.crf_range();
        let def_crf = VideoQualityPreset::HighQuality.default_crf_for(cur_codec) as f32;
        enc_card = enc_card
            .child(concat_pill_row(
                "Quality",
                "Quick CRF presets for re-encoded output",
                q_pills,
                tips,
                t,
            ))
            .child(concat_slider(
                &id_base,
                "concat-crf",
                "Quality (CRF)",
                "Constant Rate Factor (lower = higher visual quality, larger file)",
                concat.encoding.crf as f32,
                (min_crf as f32, max_crf as f32),
                1.0,
                true,
                def_crf,
                tips,
                t,
                accent,
                |c, v| {
                    c.encoding.crf = v.round() as u32;
                    c.encoding.quality = VideoQualityPreset::Custom;
                },
            ));
    }

    if concat.encoding.codec.supports_10bit() && concat.encoding.codec != VideoCodec::ProRes422Hq {
        let id_10b = id_base.clone();
        enc_card = enc_card.child(simple_toggle_row(
            "concat-10bit",
            "concat-10bit-knob",
            "10-Bit Color",
            "Encode using 10-bit pixel format (yuv420p10le) to prevent gradient banding across transitions",
            concat.encoding.bit_depth_10bit,
            tips,
            t,
            accent,
            move |s| {
                mutate_concat(s, &id_10b, |c| {
                    c.encoding.bit_depth_10bit = !c.encoding.bit_depth_10bit;
                });
            },
        ));
    }

    let aud_pills: Vec<El> = PostProcessAudioMode::ALL
        .iter()
        .map(|&mode| {
            let id_a = id_base.clone();
            concat_pill_btn(
                format!("concat-audio-{}", mode.id()),
                mode.label(),
                mode.label(),
                concat.encoding.audio_mode == mode,
                "Keep original audio tracks (inserting silence for silent clips when mixed) or strip audio completely",
                tips,
                t,
                accent,
                move |s| mutate_concat(s, &id_a, |c| c.encoding.audio_mode = mode),
            )
        })
        .collect();
    enc_card = enc_card.child(concat_pill_row(
        "Audio",
        "Preserve/crossfade clip audio or output silent video",
        aud_pills,
        tips,
        t,
    ));

    form.child(enc_card)
}
