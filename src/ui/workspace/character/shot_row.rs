use std::path::PathBuf;

use rune::tok::{Theme, radius, type_};
use rune::{Color, Cursor, El, PayloadHoverPhase, Tx, col, el, row, text, text_input};

use crate::models::ReferenceSupport;
use crate::project::{
    CharacterDatasetConfig, CharacterModelProfile, CharacterRunMode, CharacterShotSpec, WorkItem,
    is_image_path,
};
use crate::ui::widgets::{SemanticColors, status_badge, tip};
use crate::{DragHoverTarget, LigmaDragItem, State};

use super::{ShotLiveStatus, format_yaw_label, mutate_char_cfg};

#[allow(clippy::too_many_arguments)]
pub(super) fn render_shot_row(
    s: &State,
    item: &WorkItem,
    shot: &CharacterShotSpec,
    ui_key: &str,
    cfg: &CharacterDatasetConfig,
    item_id: &str,
    is_stage1: bool,
    ref_support: ReferenceSupport,
    hero_ref_count: usize,
    can_run: bool,
    live_status: Option<ShotLiveStatus>,
    tips: bool,
    t: Theme,
    accent: Color,
    sem: SemanticColors,
) -> El {
    let is_expanded = s.expanded_character_shot_id.as_deref() == Some(shot.id.as_str());
    let sid_expand = shot.id.clone();
    let cands = cfg.candidates.get(&shot.id);
    let inspected_oid = s
        .inspected_character_candidates
        .get(&(item_id.to_owned(), shot.id.clone()))
        .map(String::as_str);
    let active_cand = cands.and_then(|list| {
        inspected_oid
            .and_then(|oid| list.iter().find(|c| c.output_id == oid))
            .or_else(|| list.iter().find(|c| c.selected))
            .or_else(|| list.iter().find(|c| c.promoted_anchor))
            .or_else(|| list.last())
    });
    let thresh = cfg.effective_threshold_for_shot(shot);

    let id_toggle = item_id.to_owned();
    let sid_toggle = shot.id.clone();
    let id_reroll = item_id.to_owned();
    let sid_reroll = shot.id.clone();
    let is_custom_shot = shot.id.starts_with("s2-custom-");

    let mut right_controls = row()
        .key(format!("char-shot-ctrl-{ui_key}"))
        .flex_wrap()
        .max_w_full()
        .items_center()
        .gap(4.0);

    if let Some(st) = live_status {
        let (lbl, col_fg, col_bg) = match st {
            ShotLiveStatus::Running => ("Running", accent, accent.alpha(0.18)),
            ShotLiveStatus::Queued => ("Queued", t.text_secondary, t.control_track),
        };
        right_controls = right_controls
            .child(status_badge(lbl, col_fg, col_bg).key(format!("char-shot-live-{ui_key}")));
    }

    if let Some(cand) = active_cand {
        if let Some(sc) = cand.effective_score() {
            let sc_col = if sc >= thresh + 0.10 {
                sem.ok
            } else if sc >= thresh {
                sem.warn
            } else {
                sem.danger
            };
            let prefix = if cand.identity_score.is_some() {
                "ID"
            } else {
                "VLM"
            };
            let sc_tip = cand.vision_note.clone().unwrap_or_else(|| {
                format!(
                    "Identity consistency score {sc:.2} (threshold {thresh:.2}, face {}px)",
                    cand.face_px
                )
            });
            right_controls = right_controls.child(tip(
                status_badge(format!("{prefix} {sc:.2}"), sc_col, sc_col.alpha(0.18))
                    .key(format!("char-shot-score-{ui_key}")),
                tips,
                sc_tip,
            ));
        }
        if let Some(yaw) = cand.yaw_short_label() {
            right_controls = right_controls.child(
                status_badge(yaw, t.text_secondary, t.control_track)
                    .key(format!("char-shot-yaw-{ui_key}")),
            );
        }
        if cand.duplicate_of.is_some() {
            right_controls = right_controls.child(tip(
                status_badge("Dup", sem.warn, sem.warn.alpha(0.20))
                    .key(format!("char-shot-dup-{ui_key}")),
                tips,
                "Near-duplicate of another shot detected — consider re-rolling with a new seed",
            ));
        }

        if is_stage1 {
            let id_anc = item_id.to_owned();
            let sid_anc = shot.id.clone();
            let oid_anc = cand.output_id.clone();
            let promoted = cand.promoted_anchor;
            right_controls = right_controls.child(tip(
                el().key(format!("char-promote-{ui_key}"))
                    .role("button")
                    .label(format!("Toggle anchor promotion for {}", shot.label))
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .px(6.0)
                    .py(2.0)
                    .radius(4.0)
                    .fill(if promoted { sem.ok } else { t.control_track })
                    .hover_fill(if promoted {
                        sem.ok.mix(Color::WHITE, 0.10)
                    } else {
                        t.hover
                    })
                    .on_press(move |s: &mut State| {
                        s.inspected_character_candidates
                            .insert((id_anc.clone(), sid_anc.clone()), oid_anc.clone());
                        mutate_char_cfg(s, &id_anc, |c| {
                            c.toggle_anchor_promotion(&sid_anc, &oid_anc);
                        });
                    })
                    .child(
                        text(if promoted { "Anchored" } else { "Anchor" })
                            .font(type_::MONO_CAPTION)
                            .color(if promoted { t.knob } else { t.text }),
                    ),
                tips,
                "Promote this Stage 1 candidate as the active multi-reference anchor for this angle in Stage 2 (replaces any prior anchor on this shot)",
            ));
        }

        let id_keep = item_id.to_owned();
        let sid_keep = shot.id.clone();
        let oid_keep = cand.output_id.clone();
        let is_kept = cand.selected;
        let keep_label = if is_kept {
            "In LoRA"
        } else if is_stage1 {
            "LoRA"
        } else {
            "Pick LoRA"
        };
        let keep_tip = if is_kept {
            "This candidate is picked for the +LoRA training dataset — click to exclude this shot from LoRA"
        } else {
            "Pick this candidate for the +LoRA training dataset for this shot (replaces any prior LoRA pick on this shot)"
        };
        right_controls = right_controls.child(tip(
            el().key(format!("char-keep-{ui_key}"))
                .role("button")
                .label(format!("Toggle LoRA dataset pick for {}", shot.label))
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(6.0)
                .py(2.0)
                .radius(4.0)
                .fill(if is_kept { accent } else { t.control_track })
                .hover_fill(if is_kept {
                    accent.mix(Color::WHITE, 0.12)
                } else {
                    t.hover
                })
                .on_press(move |s: &mut State| {
                    s.inspected_character_candidates
                        .insert((id_keep.clone(), sid_keep.clone()), oid_keep.clone());
                    mutate_char_cfg(s, &id_keep, |c| {
                        c.set_candidate_selected(&sid_keep, &oid_keep, !is_kept);
                    });
                })
                .child(
                    text(keep_label)
                        .font(type_::MONO_CAPTION)
                        .color(if is_kept { t.knob } else { t.text }),
                ),
            tips,
            keep_tip,
        ));

        let rel_prev = cand.rel_path.clone();
        let id_prev = item_id.to_owned();
        let sid_prev = shot.id.clone();
        let oid_prev = cand.output_id.clone();
        right_controls = right_controls.child(tip(
            el().key(format!("char-preview-{ui_key}"))
                .role("button")
                .label(format!("Preview {}", shot.label))
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(6.0)
                .py(2.0)
                .radius(4.0)
                .fill(t.control_track)
                .hover_fill(t.hover)
                .on_press(move |s: &mut State| {
                    s.inspected_character_candidates
                        .insert((id_prev.clone(), sid_prev.clone()), oid_prev.clone());
                    s.spawn_load_preview(rel_prev.clone());
                })
                .child(text("View").font(type_::MONO_CAPTION).color(t.text)),
            tips,
            "Preview this generated candidate in the right Preview pane",
        ));
    }

    let id_attach = item_id.to_owned();
    let sid_attach = shot.id.clone();
    right_controls = right_controls.child(tip(
        el().key(format!("char-attach-{ui_key}"))
            .role("button")
            .label(format!("Attach existing output or asset to {}", shot.label))
            .focusable(true)
            .cursor(Cursor::Pointer)
            .px(6.0)
            .py(2.0)
            .radius(4.0)
            .fill(t.control_track)
            .hover_fill(accent.alpha(0.22))
            .on_press(move |s: &mut State| {
                s.open_attach_character_shot_modal(id_attach.clone(), sid_attach.clone());
            })
            .child(text("+ Attach").font(type_::MONO_CAPTION).color(t.text)),
        tips,
        "Reuse an existing image from Outputs, Assets, or disk on this shot without regenerating (or drag & drop directly onto this shot card)",
    ));

    let reroll_base = el()
        .key(format!("char-reroll-{ui_key}"))
        .role("button")
        .label(format!("Re-roll {}", shot.label))
        .focusable(can_run)
        .aria_disabled(!can_run)
        .px(6.0)
        .py(2.0)
        .radius(4.0)
        .fill(t.control_track)
        .opacity(if can_run { 1.0 } else { 0.45 })
        .child(text("Re-roll").font(type_::MONO_CAPTION).color(if can_run {
            t.text
        } else {
            t.text_secondary
        }));
    let reroll_btn = if can_run {
        reroll_base
            .cursor(Cursor::Pointer)
            .hover_fill(accent.alpha(0.22))
            .on_press(move |s: &mut State| {
                s.enqueue_character_shots(
                    id_reroll.clone(),
                    CharacterRunMode::SingleShot {
                        shot_id: sid_reroll.clone(),
                        reroll_seed: true,
                    },
                    true,
                );
            })
    } else {
        reroll_base
    };
    right_controls = right_controls.child(tip(
        reroll_btn,
        tips,
        "Generate a fresh random-seed candidate for just this shot",
    ));

    if is_custom_shot {
        let id_del_shot = item_id.to_owned();
        let sid_del_shot = shot.id.clone();
        right_controls = right_controls.child(tip(
            el().key(format!("char-shot-del-{ui_key}"))
                .role("button")
                .label(format!("Delete custom shot {}", shot.label))
                .focusable(true)
                .cursor(Cursor::Pointer)
                .size(18.0, 18.0)
                .radius(4.0)
                .center()
                .hover_fill(sem.danger.alpha(0.28))
                .on_press(move |s: &mut State| {
                    s.inspected_character_candidates
                        .remove(&(id_del_shot.clone(), sid_del_shot.clone()));
                    if s.expanded_character_shot_id.as_deref() == Some(sid_del_shot.as_str()) {
                        s.expanded_character_shot_id = None;
                    }
                    mutate_char_cfg(s, &id_del_shot, |c| {
                        c.remove_custom_shot(&sid_del_shot);
                    });
                })
                .child(text("x").font(type_::MONO_CAPTION).color(t.text_secondary)),
            tips,
            "Delete this custom Stage 2 shot slot",
        ));
    }

    let grid_bypasses_en = is_stage1 && cfg.use_turnaround_grid_stage1;
    let shot_drop_target = DragHoverTarget::CharacterShot {
        work_item_id: item_id.to_owned(),
        shot_id: shot.id.clone(),
    };
    let drop_p = shot_drop_target.clone();
    let drop_f = shot_drop_target.clone();
    let drop_hovered = s.drag_hover_target.as_ref() == Some(&shot_drop_target);
    let id_drop_in = item_id.to_owned();
    let sid_drop_in = shot.id.clone();
    let id_drop_os = item_id.to_owned();
    let sid_drop_os = shot.id.clone();
    let id_expand = item_id.to_owned();

    let mut card = col()
        .key(format!("char-shot-row-{ui_key}"))
        .w_full()
        .px(8.0)
        .py(5.0)
        .gap(4.0)
        .radius(radius::SM)
        .fill(if drop_hovered {
            accent.alpha(0.16)
        } else {
            t.bg.alpha(if shot.enabled || grid_bypasses_en {
                0.58
            } else {
                0.28
            })
        })
        .border(1.0, if drop_hovered { accent } else { t.card_border })
        .accepts_payload(|_: &State, payload| {
            payload
                .downcast_ref::<LigmaDragItem>()
                .is_some_and(|d| match d {
                    LigmaDragItem::Asset { rel_path } | LigmaDragItem::Output { rel_path, .. } => {
                        is_image_path(rel_path)
                    }
                    LigmaDragItem::MultiAssets { rel_paths } => {
                        rel_paths.iter().any(|p| is_image_path(p))
                    }
                    LigmaDragItem::MultiOutputs { items } => {
                        items.iter().any(|(_, p)| is_image_path(p))
                    }
                    LigmaDragItem::WorkItem { .. } | LigmaDragItem::Folder { .. } => false,
                })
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
                s.attach_dropped_item_to_character_shot(&id_drop_in, &sid_drop_in, dragged);
            },
        )
        .on_drop_hover(move |s: &mut State, inside: bool, _tx: &mut Tx| {
            if inside {
                s.drag_hover_target = Some(drop_f.clone());
            } else if s.drag_hover_target.as_ref() == Some(&drop_f) {
                s.drag_hover_target = None;
            }
        })
        .on_drop_files(move |s: &mut State, files: &[PathBuf], _tx: &mut Tx| {
            s.drag_hover_target = None;
            if !files.is_empty() {
                s.spawn_import_character_shot_files(
                    id_drop_os.clone(),
                    sid_drop_os.clone(),
                    files.to_vec(),
                );
            }
        })
        .child(
            row()
                .key(format!("char-shot-hdr-{ui_key}"))
                .w_full()
                .flex_wrap()
                .items_center()
                .justify_between()
                .gap(6.0)
                .child(
                    row()
                        .shrink()
                        .min_w(0.0)
                        .items_center()
                        .gap(6.0)
                        .child(
                            el().key(format!("char-en-{ui_key}"))
                                .role("checkbox")
                                .checked(shot.enabled)
                                .label(format!("Enable {}", shot.label))
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .size(16.0, 16.0)
                                .radius(3.0)
                                .center()
                                .opacity(if grid_bypasses_en { 0.45 } else { 1.0 })
                                .fill(if shot.enabled {
                                    accent
                                } else {
                                    t.control_track
                                })
                                .hover_fill(if shot.enabled {
                                    accent.mix(Color::WHITE, 0.14)
                                } else {
                                    t.hover
                                })
                                .on_press(move |s: &mut State| {
                                    mutate_char_cfg(s, &id_toggle, |c| {
                                        if let Some(sh) =
                                            c.shots.iter_mut().find(|x| x.id == sid_toggle)
                                        {
                                            sh.enabled = !sh.enabled;
                                        }
                                    });
                                })
                                .child(
                                    text(if shot.enabled { "✓" } else { "" })
                                        .font(type_::MONO_CAPTION)
                                        .color(t.knob),
                                ),
                        )
                        .child(status_badge(
                            shot.category.short_label(),
                            t.text_secondary,
                            t.control_track,
                        ))
                        .child(tip(
                            el().key(format!("char-expand-{ui_key}"))
                                .role("button")
                                .label(format!("Inspect prompt & caption for {}", shot.label))
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .shrink()
                                .min_w(0.0)
                                .on_press(move |s: &mut State| {
                                    s.toggle_expanded_character_shot(&id_expand, &sid_expand);
                                })
                                .child(
                                    text(format!(
                                        "{} {}",
                                        if is_expanded { "▾" } else { "▸" },
                                        shot.label
                                    ))
                                    .shrink()
                                    .min_w(0.0)
                                    .font(type_::LABEL)
                                    .color(if shot.enabled || grid_bypasses_en {
                                        t.text
                                    } else {
                                        t.text_secondary
                                    })
                                    .truncate(),
                                ),
                            tips,
                            "Click to inspect the composed adapter prompt and anti-bleed LoRA training caption for this shot",
                        )),
                )
                .child(right_controls),
        );

    if let Some(list) = cands
        && !list.is_empty()
    {
        let active_oid = active_cand.map(|c| c.output_id.as_str());
        let mut pills = row()
            .key(format!("char-shot-cands-{ui_key}"))
            .w_full()
            .flex_wrap()
            .items_center()
            .gap(4.0)
            .child(
                text("Candidates:")
                    .key(format!("char-shot-cands-lbl-{ui_key}"))
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary),
            );
        for (c_idx, cand) in list.iter().enumerate() {
            let id_pick = item_id.to_owned();
            let sid_pick = shot.id.clone();
            let oid_pick = cand.output_id.clone();
            let rel_pick = cand.rel_path.clone();
            let id_rm = item_id.to_owned();
            let sid_rm = shot.id.clone();
            let oid_rm = cand.output_id.clone();
            let rel_rm = cand.rel_path.clone();
            let is_active = active_oid == Some(cand.output_id.as_str());
            let mut badges = String::new();
            if cand.promoted_anchor {
                badges.push('★');
            }
            if cand.selected {
                badges.push('✓');
            }
            let badge_suffix = if badges.is_empty() {
                String::new()
            } else {
                format!(" {badges}")
            };
            let lbl = match cand.effective_score() {
                Some(sc) => format!("#{}{badge_suffix} ({sc:.2})", c_idx + 1),
                None => format!("#{}{badge_suffix}", c_idx + 1),
            };
            let pill_fill = if is_active && cand.selected {
                accent
            } else if cand.selected {
                accent.alpha(0.24)
            } else if is_active {
                t.hover
            } else if cand.promoted_anchor {
                sem.ok.alpha(0.18)
            } else {
                t.control_track
            };
            let pill_hover = if is_active && cand.selected {
                accent.mix(Color::WHITE, 0.12)
            } else if cand.selected {
                accent.alpha(0.34)
            } else {
                t.hover
            };
            let pill_fg = if is_active && cand.selected {
                t.knob
            } else if cand.selected {
                accent
            } else if cand.promoted_anchor {
                sem.ok
            } else {
                t.text
            };
            let pill_btn = el()
                .key(format!("char-cand-{ui_key}-{c_idx}"))
                .role("button")
                .label(format!(
                    "Inspect candidate {} for {}",
                    c_idx + 1,
                    shot.label
                ))
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(6.0)
                .py(1.0)
                .radius(3.0)
                .fill(pill_fill)
                .hover_fill(pill_hover)
                .on_press(move |s: &mut State| {
                    s.inspected_character_candidates
                        .insert((id_pick.clone(), sid_pick.clone()), oid_pick.clone());
                    s.spawn_load_preview(rel_pick.clone());
                })
                .child(text(lbl).font(type_::MONO_CAPTION).color(pill_fg));
            let mut role_notes: Vec<&str> = Vec::new();
            if cand.promoted_anchor {
                role_notes.push("promoted Stage 1 anchor");
            }
            if cand.selected {
                role_notes.push("picked for LoRA training");
            }
            let pill_tip = if role_notes.is_empty() {
                format!(
                    "Candidate #{} (seed {}) — click to inspect & preview without changing your Anchor or LoRA pick.",
                    c_idx + 1,
                    cand.seed
                )
            } else {
                format!(
                    "Candidate #{} (seed {}) — {}. Click to inspect & preview without changing your Anchor or LoRA pick.",
                    c_idx + 1,
                    cand.seed,
                    role_notes.join(", ")
                )
            };
            let rm_btn =
                el().key(format!("char-cand-rm-{ui_key}-{c_idx}"))
                    .role("button")
                    .label(format!(
                        "Remove candidate {} from {}",
                        c_idx + 1,
                        shot.label
                    ))
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .px(4.0)
                    .py(1.0)
                    .radius(3.0)
                    .fill(pill_fill)
                    .hover_fill(sem.danger.alpha(0.35))
                    .on_press(move |s: &mut State| {
                        let key = (id_rm.clone(), sid_rm.clone());
                        let was_inspected = s
                            .inspected_character_candidates
                            .get(&key)
                            .is_some_and(|oid| oid == &oid_rm);
                        let was_previewed = matches!(
                            &s.preview,
                            crate::workspace::PreviewContent::Image { rel_path, .. }
                                if rel_path == &rel_rm
                        );
                        mutate_char_cfg(s, &id_rm, |c| {
                            c.remove_candidate(&sid_rm, &oid_rm);
                        });
                        let fallback = s
                            .active_project
                            .as_ref()
                            .and_then(|h| h.project.work_items.iter().find(|w| w.id == id_rm))
                            .and_then(|w| w.tuning.character_dataset.candidates.get(&sid_rm))
                            .and_then(|remaining| {
                                remaining
                                    .iter()
                                    .find(|c| c.selected)
                                    .or_else(|| remaining.iter().find(|c| c.promoted_anchor))
                                    .or_else(|| remaining.get(c_idx.min(remaining.len() - 1)))
                                    .map(|c| (c.output_id.clone(), c.rel_path.clone()))
                            });
                        if let Some((next_oid, next_rel)) = fallback {
                            if was_inspected {
                                s.inspected_character_candidates.insert(key, next_oid);
                            }
                            if was_previewed {
                                s.spawn_load_preview(next_rel);
                            }
                        } else {
                            s.inspected_character_candidates.remove(&key);
                        }
                    })
                    .child(text("×").font(type_::MONO_CAPTION).color(
                        if is_active && cand.selected {
                            t.knob
                        } else {
                            t.text_secondary
                        },
                    ));
            let mut chip = row()
                .key(format!("char-cand-chip-{ui_key}-{}", cand.output_id))
                .items_center()
                .gap(1.0)
                .radius(3.0)
                .child(tip(pill_btn, tips, pill_tip))
                .child(tip(
                    rm_btn,
                    tips,
                    format!(
                        "Remove candidate #{} from this shot's list (remaining candidates shift down; keeps the file in Outputs)",
                        c_idx + 1
                    ),
                ));
            if is_active {
                chip = chip.border(1.5, t.text.alpha(0.75));
            } else if cand.selected {
                chip = chip.border(1.0, accent);
            } else if cand.promoted_anchor {
                chip = chip.border(1.0, sem.ok.alpha(0.7));
            }
            pills = pills.child(chip);
        }
        card = card.child(pills);
    }

    if !cfg.concept_tags.is_empty() {
        let mut tag_row = row()
            .key(format!("char-shot-tags-{ui_key}"))
            .w_full()
            .flex_wrap()
            .items_center()
            .gap(4.0)
            .child(
                text("Tags:")
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary),
            );
        for tag in &cfg.concept_tags {
            let active = shot.concept_tag_ids.iter().any(|id| id == &tag.id);
            let eligible = tag.scope.matches_shot(shot);
            let id_tg = item_id.to_owned();
            let sid_tg = shot.id.clone();
            let tid_tg = tag.id.clone();
            let lbl = if active {
                format!("✓ {}", tag.display_name())
            } else {
                format!("+ {}", tag.display_name())
            };
            let tip_msg = if active {
                format!(
                    "Active on this shot: prompt injects visual description, LoRA caption emits `{}`. Click to switch this shot to an untagged contrast shot.",
                    tag.effective_caption_phrase()
                )
            } else if eligible {
                format!(
                    "Untagged contrast shot for `{}` (prevents bleed into main trigger). Click to tag this shot with `{}`.",
                    tag.display_name(),
                    tag.display_name()
                )
            } else {
                format!(
                    "Outside `{}` visibility scope ({}), click to manually override on this shot.",
                    tag.display_name(),
                    tag.scope.short_label()
                )
            };
            tag_row = tag_row.child(tip(
                el().key(format!("char-shot-tag-{ui_key}-{}", tag.id))
                    .role("button")
                    .label(format!("Toggle {} on {}", tag.display_name(), shot.label))
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .px(6.0)
                    .py(2.0)
                    .radius(4.0)
                    .fill(if active {
                        accent.alpha(0.22)
                    } else {
                        t.control_track.alpha(if eligible { 0.8 } else { 0.4 })
                    })
                    .hover_fill(if active { accent.alpha(0.32) } else { t.hover })
                    .border(
                        1.0,
                        if active {
                            accent.alpha(0.75)
                        } else {
                            Color::TRANSPARENT
                        },
                    )
                    .on_press(move |s: &mut State| {
                        mutate_char_cfg(s, &id_tg, |c| {
                            c.toggle_shot_concept_tag(&sid_tg, &tid_tg);
                        });
                    })
                    .child(text(lbl).font(type_::MONO_CAPTION).color(if active {
                        accent
                    } else {
                        t.text_secondary
                    })),
                tips,
                tip_msg,
            ));
        }
        card = card.child(tag_row);
    }

    if is_expanded {
        let model_profile =
            CharacterModelProfile::resolve(item.adapter, &item.model_id, cfg.domain);
        let (char_ref_cnt, tag_ref_slots) = cfg.preview_ref_plan_for_shot(
            shot,
            ref_support,
            hero_ref_count,
            model_profile.max_references,
        );
        let composed = cfg.compose_shot_prompt_with_refs(
            item.adapter,
            &item.model_id,
            shot,
            char_ref_cnt,
            &tag_ref_slots,
        );
        let caption = cfg.build_anti_bleed_caption(shot);
        let eff_neg = cfg.effective_negative_prompt(item.adapter, &item.model_id);
        let mut details = col()
            .key(format!("char-shot-details-{ui_key}"))
            .w_full()
            .padding(6.0)
            .gap(5.0)
            .radius(4.0)
            .fill(t.card.alpha(0.55))
            .border(1.0, t.card_border)
            .child(
                text(format!(
                    "{}×{} · seed {} · target yaw: {} · {}",
                    shot.width,
                    shot.height,
                    shot.seed,
                    format_yaw_label(&shot.expected_yaw),
                    model_profile.profile_label,
                ))
                .max_w_full()
                .font(type_::MONO_CAPTION)
                .color(accent)
                .wrap(),
            );
        if let Some(ed) = s
            .expanded_shot_edits
            .as_ref()
            .filter(|e| e.work_item_id == item_id && e.shot_id == shot.id)
        {
            let shot_field = |key: String,
                              lbl: &'static str,
                              edit: &rune::TextEdit,
                              accessor: fn(
                &mut crate::ExpandedShotEdits,
            ) -> &mut rune::TextEdit|
             -> El {
                row()
                    .w_full()
                    .flex_wrap()
                    .items_center()
                    .gap(6.0)
                    .child(
                        text(lbl)
                            .w(88.0)
                            .font(type_::MONO_CAPTION)
                            .color(t.text_secondary)
                            .truncate(),
                    )
                    .child(
                        text_input(edit, type_::MONO_CAPTION)
                            .key(key)
                            .label(lbl)
                            .grow(1.0)
                            .min_w(160.0)
                            .px(6.0)
                            .py(3.0)
                            .radius(radius::SM)
                            .fill(t.bg.alpha(0.6))
                            .border(1.0, t.card_border)
                            .color(t.text)
                            .on_edit(move |s: &mut State| {
                                let ed = s.expanded_shot_edits.get_or_insert_with(Default::default);
                                accessor(ed)
                            })
                            .on_submit(|s: &mut State, _tx: &mut Tx| {
                                s.apply_expanded_shot_edits();
                            }),
                    )
            };
            details = details
                .child(shot_field(
                    format!("char-shot-ed-lbl-{ui_key}"),
                    "Title",
                    &ed.label,
                    |e| &mut e.label,
                ))
                .child(shot_field(
                    format!("char-shot-ed-body-{ui_key}"),
                    "Prompt Body",
                    &ed.prompt_body,
                    |e| &mut e.prompt_body,
                ))
                .child(shot_field(
                    format!("char-shot-ed-outfit-{ui_key}"),
                    "Outfit Hint",
                    &ed.outfit_hint,
                    |e| &mut e.outfit_hint,
                ))
                .child(shot_field(
                    format!("char-shot-ed-cap-{ui_key}"),
                    "Caption Tmpl",
                    &ed.caption_template,
                    |e| &mut e.caption_template,
                ))
                .child(
                    row().w_full().justify_end().child(
                        el().key(format!("char-shot-ed-apply-{ui_key}"))
                            .role("button")
                            .label("Save inline shot edits")
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .px(8.0)
                            .py(3.0)
                            .radius(4.0)
                            .fill(accent.alpha(0.22))
                            .hover_fill(accent.alpha(0.35))
                            .on_press(|s: &mut State| {
                                s.apply_expanded_shot_edits();
                            })
                            .child(
                                text("Apply Shot Edits")
                                    .font(type_::MONO_CAPTION)
                                    .color(accent),
                            ),
                    ),
                );
        }
        details = details
            .child(
                text(format!("Composed Prompt: {composed}"))
                    .max_w_full()
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary)
                    .wrap(),
            )
            .child(
                text(format!("LoRA Caption: {caption}"))
                    .max_w_full()
                    .font(type_::MONO_CAPTION)
                    .color(t.text)
                    .wrap(),
            );
        if model_profile.supports_negative && !eff_neg.is_empty() {
            details = details.child(
                text(format!("Negative: {eff_neg}"))
                    .max_w_full()
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary)
                    .wrap(),
            );
        }
        card = card.child(details);
    }

    card
}
