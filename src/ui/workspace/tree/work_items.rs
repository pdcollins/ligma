//! Work items section of the workspace tree and inline model selector dropdown.

use std::path::{Path, PathBuf};

use rune::tok::{self, Theme, motion, radius, type_};
use rune::{
    Color, Cursor, El, PayloadHoverPhase, PointerPress, ScrollSpec, Tx, col, el, row, text,
};

use super::{InlineRenameKeys, InlineRenameLabels, InlineRenameStyle, inline_rename_row};
use crate::hf::cache::{self, ModelCategory};
use crate::models::model_option_tooltip;
use crate::project::{self, ModelAdapter, WorkInput, WorkItem, WorkItemKind};
use crate::ui::widgets::{compact_button, tip, tree_row_owned};
use crate::workspace::{TreeNavNode, TreeSelection};
use crate::{
    ActiveRenameTarget, ContextMenuState, ContextMenuTarget, DragHoverTarget, LigmaDragItem,
    MenuTab, RenameOutputSource, State, WorkItemBadgeTone,
};

pub(super) fn render_work_items_section(
    s: &State,
    handle: &project::ProjectHandle,
    tips: bool,
    t: Theme,
    accent: Color,
) -> El {
    let work_items_bytes = s.project_files.total_work_items_bytes();
    let wi_chevron = if s.work_items_collapsed { "▸" } else { "▾" };
    let wi_sec_focused = s.is_tree_nav_focused(&TreeNavNode::WorkItemsSection);
    let wi_header = row()
        .w_full()
        .flex_wrap()
        .justify_between()
        .items_center()
        .gap(6.0)
        .child(
            row()
                .items_center()
                .gap(6.0)
                .child(tip(
                    el().key("toggle-work-items-section")
                        .role("button")
                        .label("Toggle Work Items section")
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(4.0)
                        .py(2.0)
                        .radius(4.0)
                        .fill(if wi_sec_focused {
                            t.hover
                        } else {
                            t.bg.alpha(0.0)
                        })
                        .border(
                            1.0,
                            if wi_sec_focused {
                                accent
                            } else {
                                t.bg.alpha(0.0)
                            },
                        )
                        .hover_fill(t.hover)
                        .on_press(|s: &mut State| {
                            s.work_items_collapsed = !s.work_items_collapsed;
                            s.tree_nav_focus = Some(TreeNavNode::WorkItemsSection);
                        })
                        .child(
                            text(format!(
                                "{wi_chevron} WORK ITEMS ({})",
                                handle.project.work_items.len()
                            ))
                            .font(type_::SECTION)
                            .color(if wi_sec_focused {
                                t.text
                            } else {
                                t.text_secondary
                            }),
                        ),
                    tips,
                    "Expand or collapse the Work Items section",
                ))
                .child(if work_items_bytes > 0 {
                    text(cache::format_bytes(work_items_bytes))
                        .key("tree-work-items-size")
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary)
                } else {
                    el()
                }),
        )
        .child(
            row()
                .flex_wrap()
                .max_w_full()
                .items_center()
                .gap(4.0)
                .child(tip(
                    compact_button("wi-add-image", "+ Image", t, accent, |s| {
                        let id = s
                            .active_project
                            .as_ref()
                            .map(|h| h.project.next_work_item_id("img"))
                            .unwrap_or_else(project::new_uuid_v4);
                        let (label, out_path) = s
                            .active_project
                            .as_ref()
                            .map(|h| {
                                h.project.next_unique_work_item_name_and_path(
                                    Some(&h.root),
                                    "Image",
                                    "png",
                                )
                            })
                            .unwrap_or_else(|| {
                                ("Image 1".to_owned(), "outputs/image-1.png".to_owned())
                            });
                        let mut item = WorkItem::new_image(id, label);
                        item.model_id.clear();
                        item.output_path = out_path;
                        s.work_items_collapsed = false;
                        s.add_work_item(item);
                    }),
                    tips,
                    "Add a new image generation or editing work item (FLUX.3/2/1, Kontext, Ideogram 4.6, Qwen-Image/Edit, Z-Image, SDXL, SD 3.5, SD 1.5, HiDream-I1)",
                ))
                .child(tip(
                    compact_button("wi-add-video", "+ Video", t, accent, |s| {
                        let id = s
                            .active_project
                            .as_ref()
                            .map(|h| h.project.next_work_item_id("vid"))
                            .unwrap_or_else(project::new_uuid_v4);
                        let (label, out_path) = s
                            .active_project
                            .as_ref()
                            .map(|h| {
                                h.project.next_unique_work_item_name_and_path(
                                    Some(&h.root),
                                    "Video",
                                    "mp4",
                                )
                            })
                            .unwrap_or_else(|| {
                                ("Video 1".to_owned(), "outputs/video-1.mp4".to_owned())
                            });
                        let mut item = WorkItem::new_video(id, label);
                        item.model_id.clear();
                        item.audio.model_id.clear();
                        item.output_path = out_path;
                        s.work_items_collapsed = false;
                        s.add_work_item(item);
                    }),
                    tips,
                    "Add a new video generation or Video Post-Process work item (Wan 2.2/2.1, MiniMax-H3, LTX-2/LTX-Video, HunyuanVideo, CogVideoX, Video Post-Process)",
                ))
                .child(tip(
                    compact_button("wi-add-audio", "+ Audio", t, accent, |s| {
                        let id = s
                            .active_project
                            .as_ref()
                            .map(|h| h.project.next_work_item_id("aud"))
                            .unwrap_or_else(project::new_uuid_v4);
                        let (label, out_path) = s
                            .active_project
                            .as_ref()
                            .map(|h| {
                                h.project.next_unique_work_item_name_and_path(
                                    Some(&h.root),
                                    "Audio",
                                    "wav",
                                )
                            })
                            .unwrap_or_else(|| {
                                ("Audio 1".to_owned(), "outputs/audio-1.wav".to_owned())
                            });
                        let mut item = WorkItem::new_audio(id, label);
                        item.model_id.clear();
                        item.output_path = out_path;
                        s.work_items_collapsed = false;
                        s.add_work_item(item);
                    }),
                    tips,
                    "Add a standalone audio generation work item (AudioLDM 2, Stable Audio Open, MusicGen, MMAudio, TangoFlux, Bark, HunyuanVideo-Foley, MLX Audio)",
                ))
                .child(tip(
                    compact_button("wi-add-concat", "+ Concat", t, accent, |s| {
                        let id = s
                            .active_project
                            .as_ref()
                            .map(|h| h.project.next_work_item_id("cat"))
                            .unwrap_or_else(project::new_uuid_v4);
                        let (label, out_path) = s
                            .active_project
                            .as_ref()
                            .map(|h| {
                                h.project.next_unique_work_item_name_and_path(
                                    Some(&h.root),
                                    "Concat",
                                    "mp4",
                                )
                            })
                            .unwrap_or_else(|| {
                                ("Concat 1".to_owned(), "outputs/concat-1.mp4".to_owned())
                            });
                        let mut item = WorkItem::new_concat(id, label);
                        item.output_path = out_path;
                        s.work_items_collapsed = false;
                        s.add_work_item(item);
                    }),
                    tips,
                    "Add a video concatenation step to join clips losslessly or with 12 transitions including RIFE Optical-Flow Morph",
                ))
                .child(tip(
                    compact_button("wi-add-lora", "+ LoRA", t, accent, |s| {
                        let id = s
                            .active_project
                            .as_ref()
                            .map(|h| h.project.next_work_item_id("lora"))
                            .unwrap_or_else(project::new_uuid_v4);
                        let (label, out_path) = s
                            .active_project
                            .as_ref()
                            .map(|h| {
                                h.project.next_unique_work_item_name_and_path(
                                    Some(&h.root),
                                    "LoRA",
                                    "safetensors",
                                )
                            })
                            .unwrap_or_else(|| {
                                ("LoRA 1".to_owned(), "outputs/lora-1.safetensors".to_owned())
                            });
                        let mut item = WorkItem::new_lora_train(id, label);
                        item.output_path = out_path;
                        s.work_items_collapsed = false;
                        s.add_work_item(item);
                    }),
                    tips,
                    "Add a LoRA training work item to train a custom .safetensors LoRA adapter (Character, Style, Object, Clothing, Concept) for FLUX.2-klein, FLUX.1, Z-Image, Qwen-Image, or SDXL",
                ))
                .child(tip(
                    compact_button("wi-add-character", "+ Character", t, accent, |s| {
                        let id = s
                            .active_project
                            .as_ref()
                            .map(|h| h.project.next_work_item_id("char"))
                            .unwrap_or_else(project::new_uuid_v4);
                        let (label, out_path) = s
                            .active_project
                            .as_ref()
                            .map(|h| {
                                h.project.next_unique_work_item_name_and_path(
                                    Some(&h.root),
                                    "Character",
                                    "png",
                                )
                            })
                            .unwrap_or_else(|| {
                                (
                                    "Character 1".to_owned(),
                                    "outputs/character-1.png".to_owned(),
                                )
                            });
                        let mut item = WorkItem::new_character_dataset(id.clone(), label.clone());
                        item.output_path = out_path;
                        item.tuning.character_dataset.character_name = label;
                        if let Some((repo_id, det)) = s.best_cached_character_model() {
                            item.select_model(repo_id, det);
                        }
                        s.work_items_collapsed = false;
                        s.add_work_item(item);
                        s.expanded_items.insert(id.clone());
                        s.select_tree_node(TreeSelection::WorkItemConfig(id));
                    }),
                    tips,
                    "Add a Character Consistency Studio item to expand a single hero character image into a curated multi-angle LoRA dataset",
                ))
                .child(tip(
                    compact_button("wi-add-story", "+ Story", t, accent, |s| {
                        let id = s
                            .active_project
                            .as_ref()
                            .map(|h| h.project.next_work_item_id("story"))
                            .unwrap_or_else(project::new_uuid_v4);
                        let (label, out_path) = s
                            .active_project
                            .as_ref()
                            .map(|h| {
                                h.project.next_unique_work_item_name_and_path(
                                    Some(&h.root),
                                    "Story",
                                    "json",
                                )
                            })
                            .unwrap_or_else(|| {
                                ("Story 1".to_owned(), "outputs/story-1.json".to_owned())
                            });
                        let mut item = WorkItem::new_story(id.clone(), label);
                        item.output_path = out_path;
                        s.work_items_collapsed = false;
                        s.add_work_item(item);
                        s.expanded_items.insert(id.clone());
                        s.select_tree_node(TreeSelection::WorkItemConfig(id));
                    }),
                    tips,
                    "Add a Story Director work item to author rich multi-paragraph prose and synthesize a tailored Character Dataset via Local LLM",
                )),
        );

    let llm_on = handle.project.system.local_llm.enabled
        && !handle.project.system.local_llm.model_id.trim().is_empty();

    let mut wi_section = col()
        .key("section-work-items")
        .w_full()
        .padding(8.0)
        .gap(6.0)
        .radius(radius::MD)
        .fill(t.card.alpha(0.45))
        .border(1.0, t.card_border)
        .child(wi_header);

    if !s.work_items_collapsed {
        if handle.project.work_items.is_empty() {
            wi_section = wi_section.child(
                text(
                    "Use + Image, + Video, + Audio, + Concat, + LoRA, + Character, or + Story above to add a work item.",
                )
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
            );
        } else {
            let danger = tok::accent(2, s.config.dark_mode);
            let warn_color = tok::accent(3, s.config.dark_mode);
            let ok_color = tok::accent(4, s.config.dark_mode);

            for (idx, item) in handle.project.work_items.iter().enumerate() {
                let expanded = s.expanded_items.contains(&item.id);
                let is_renaming = matches!(
                    &s.active_rename,
                    Some(ActiveRenameTarget::WorkItem(rid)) if rid == &item.id
                );
                let live_badge = s.work_item_live_badge(&item.id);
                let pending_q_count = handle.project.queued_count_for_work_item(&item.id);

                let item_id_toggle = item.id.clone();
                let item_id_select = item.id.clone();
                let item_id_rename = item.id.clone();
                let item_id_ctx = item.id.clone();
                let item_id_drop_in = item.id.clone();
                let item_id_drop_os = item.id.clone();
                let drop_target = DragHoverTarget::WorkItem(item.id.clone());
                let drop_target_p = drop_target.clone();
                let drop_target_f = drop_target.clone();
                let is_drop_hovered = s.drag_hover_target.as_ref() == Some(&drop_target);
                let header_nav_focused =
                    s.is_tree_nav_focused(&TreeNavNode::WorkItemHeader(item.id.clone()));
                let caps = item.adapter.capabilities(&item.model_id);

                let mut header_row = row()
                    .key(format!("tree-wi-{idx}"))
                    .w_full()
                    .items_center()
                    .justify_between()
                    .gap(6.0)
                    .px(8.0)
                    .py(5.0)
                    .radius(radius::SM)
                    .fill(if is_drop_hovered {
                        accent.alpha(0.22)
                    } else if header_nav_focused
                        || s.tree_selection.work_item_id() == Some(item.id.as_str())
                    {
                        t.hover
                    } else {
                        t.card
                    })
                    .border(
                        1.0,
                        if is_drop_hovered || header_nav_focused {
                            accent
                        } else {
                            t.card_border
                        },
                    )
                    .drag_payload(LigmaDragItem::WorkItem {
                        work_item_id: item.id.clone(),
                    })
                    .drag_preview_label(format!("Chain: {}", item.name))
                    .on_payload_drag_end(|s: &mut State, _outcome, _tx: &mut Tx| {
                        s.drag_hover_target = None;
                    })
                    .accepts_payload(|_: &State, payload| {
                        payload
                            .downcast_ref::<LigmaDragItem>()
                            .is_some_and(|d| !matches!(d, LigmaDragItem::Folder { .. }))
                    })
                    .on_payload_hover(move |s: &mut State, hover, _tx: &mut Tx| {
                        if hover.phase() == PayloadHoverPhase::Leave {
                            if s.drag_hover_target.as_ref() == Some(&drop_target_p) {
                                s.drag_hover_target = None;
                            }
                        } else {
                            s.drag_hover_target = Some(drop_target_p.clone());
                        }
                    })
                    .on_payload_drop_as(
                        move |s: &mut State, dragged: &LigmaDragItem, _pt, _tx: &mut Tx| {
                            s.attach_dropped_item_to_work_item(&item_id_drop_in, dragged);
                        },
                    )
                    .on_drop_hover(move |s: &mut State, hovered: bool, _tx: &mut Tx| {
                        if hovered {
                            s.drag_hover_target = Some(drop_target_f.clone());
                        } else if s.drag_hover_target.as_ref() == Some(&drop_target_f) {
                            s.drag_hover_target = None;
                        }
                    })
                    .on_drop_files(move |s: &mut State, files: &[PathBuf], _tx: &mut Tx| {
                        s.drag_hover_target = None;
                        if !files.is_empty() {
                            s.spawn_import_reference_files(item_id_drop_os.clone(), files.to_vec());
                        }
                    })
                    .on_secondary_press(move |s: &mut State, pos: PointerPress, _tx: &mut Tx| {
                        s.cancel_active_rename();
                        s.open_dropdown = None;
                        s.context_menu = Some(ContextMenuState {
                            target: ContextMenuTarget::WorkItem {
                                work_item_id: item_id_ctx.clone(),
                            },
                            x: pos.x,
                            y: pos.y,
                        });
                    });

                let name_widget = if is_renaming {
                    let id_blur = item.id.clone();
                    inline_rename_row(
                        s,
                        InlineRenameKeys {
                            row_key: format!("tree-wi-rename-{idx}"),
                            input_key: format!("tree-wi-rename-input-{idx}"),
                            ok_key: format!("tree-wi-rename-ok-{idx}"),
                            cancel_key: format!("tree-wi-rename-cancel-{idx}"),
                        },
                        InlineRenameLabels {
                            input_label: "Rename work item",
                            ok_label: "Save name",
                            ok_tooltip: "Confirm new name (Enter)",
                        },
                        InlineRenameStyle::Embedded,
                        tips,
                        t,
                        accent,
                        move |s| {
                            matches!(
                                &s.active_rename,
                                Some(ActiveRenameTarget::WorkItem(rid)) if rid == &id_blur
                            )
                        },
                        |s| s.commit_rename_work_item(),
                        |s| s.cancel_rename_work_item(),
                    )
                } else {
                    let default_sel = if caps.uses_prompt
                        && !matches!(
                            item.kind,
                            WorkItemKind::CharacterDataset | WorkItemKind::Story
                        ) {
                        TreeSelection::WorkItemPrompt(item_id_select.clone())
                    } else {
                        TreeSelection::WorkItemConfig(item_id_select.clone())
                    };
                    tip(
                        el().key(format!("tree-wi-select-{idx}"))
                            .role("button")
                            .label(format!("Select {}", item.name))
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .grow(1.0)
                            .min_w(0.0)
                            .on_press(move |s: &mut State| {
                                s.expanded_items.insert(item_id_select.clone());
                                s.select_tree_node(default_sel.clone());
                            })
                            .on_double_press(move |s: &mut State, tx: &mut Tx| {
                                s.begin_rename_work_item_tx(item_id_rename.clone(), tx);
                            })
                            .child(
                                text(item.name.clone())
                                    .font(type_::LABEL)
                                    .color(t.text)
                                    .truncate(),
                            ),
                        tips,
                        "Click to select · Double-click to rename · Right-click for actions",
                    )
                };

                let left_part = row()
                    .grow(1.0)
                    .min_w(0.0)
                    .items_center()
                    .gap(6.0)
                    .child(tip(
                        el().key(format!("tree-wi-expand-{idx}"))
                            .role("button")
                            .label(format!("Toggle {}", item.name))
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .size(18.0, 18.0)
                            .radius(radius::SM)
                            .center()
                            .hover_fill(t.control_track)
                            .on_press(move |s: &mut State| {
                                if !s.expanded_items.remove(&item_id_toggle) {
                                    s.expanded_items.insert(item_id_toggle.clone());
                                }
                                s.tree_nav_focus =
                                    Some(TreeNavNode::WorkItemHeader(item_id_toggle.clone()));
                            })
                            .child(
                                text(if expanded { "v" } else { ">" })
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text_secondary),
                            ),
                        tips,
                        "Expand or collapse work item details",
                    ))
                    .child(
                        el().px(5.0)
                            .py(1.0)
                            .radius(4.0)
                            .fill(t.control_track)
                            .child(text(item.badge()).font(type_::MONO_CAPTION).color(accent)),
                    )
                    .child(name_widget);

                let mut actions = row().items_center().gap(4.0);
                if let Some(badge) = live_badge {
                    let status_color = match badge.tone {
                        WorkItemBadgeTone::Active => accent,
                        WorkItemBadgeTone::Muted => t.text_secondary,
                        WorkItemBadgeTone::Success => ok_color,
                        WorkItemBadgeTone::Warning => warn_color,
                        WorkItemBadgeTone::Danger => danger,
                    };
                    if let Some(report_id) = badge.report_key {
                        let pill_col = if badge.tone == WorkItemBadgeTone::Warning {
                            warn_color
                        } else {
                            danger
                        };
                        actions = actions.child(tip(
                            el().key(format!("wi-failed-badge-{idx}"))
                                .role("button")
                                .label(format!("View error report for {}", item.name))
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .px(5.0)
                                .py(1.0)
                                .radius(4.0)
                                .fill(pill_col.alpha(0.18))
                                .hover_fill(pill_col.alpha(0.32))
                                .on_press(move |s: &mut State| {
                                    s.show_work_item_report(&report_id);
                                })
                                .child(text(badge.label).font(type_::MONO_CAPTION).color(pill_col)),
                            tips,
                            badge.tooltip,
                        ));
                    } else {
                        actions = actions.child(tip(
                            text(badge.label)
                                .font(type_::MONO_CAPTION)
                                .color(status_color),
                            tips,
                            badge.tooltip,
                        ));
                    }
                }

                if item.kind != WorkItemKind::Story {
                    let enqueue_tip = if pending_q_count > 0 {
                        format!(
                            "Add an immutable snapshot of '{}' to the queue ({pending_q_count} currently queued — safe to edit afterwards)",
                            item.name
                        )
                    } else {
                        format!(
                            "Add an immutable snapshot of '{}' to the queue (safe to edit afterwards)",
                            item.name
                        )
                    };
                    if pending_q_count > 0 {
                        actions = actions.child(
                            el().px(4.0)
                                .py(1.0)
                                .radius(4.0)
                                .fill(accent.alpha(0.16))
                                .child(
                                    text(format!("×{pending_q_count}"))
                                        .font(type_::MONO_CAPTION)
                                        .color(accent),
                                ),
                        );
                    }
                    actions = actions.child(tip(
                        el().key(format!("wi-enqueue-{idx}"))
                            .role("button")
                            .label(format!("Add {} to queue", item.name))
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .px(6.0)
                            .py(2.0)
                            .radius(4.0)
                            .fill(accent.alpha(0.18))
                            .hover_fill(accent.alpha(0.32))
                            .press_fill(accent.alpha(0.45))
                            .on_press(move |s: &mut State| s.enqueue_work_item(idx))
                            .child(text("+").font(type_::MONO_CAPTION).color(accent)),
                        tips,
                        enqueue_tip,
                    ));

                    if idx > 0 {
                        actions = actions.child(tip(
                            el().key(format!("wi-chain-prev-{idx}"))
                                .role("button")
                                .label(format!("Chain previous output into {}", item.name))
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .px(5.0)
                                .py(2.0)
                                .radius(4.0)
                                .fill(t.control_track)
                                .hover_fill(t.hover)
                                .on_press(move |s: &mut State| s.chain_previous_work_item(idx))
                                .child(
                                    text("+In")
                                        .font(type_::MONO_CAPTION)
                                        .color(t.text_secondary),
                                ),
                            tips,
                            "Chain the previous work item's output as an input to this work item",
                        ));
                    }
                }

                actions = actions
                    .child(tip(
                        el().key(format!("wi-dup-{idx}"))
                            .role("button")
                            .label(format!("Duplicate {}", item.name))
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .px(5.0)
                            .py(2.0)
                            .radius(4.0)
                            .fill(t.control_track)
                            .hover_fill(t.hover)
                            .on_press(move |s: &mut State| s.duplicate_work_item(idx))
                            .child(
                                text("Dup")
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text_secondary),
                            ),
                        tips,
                        "Duplicate this work item with a new output path",
                    ))
                    .child(tip(
                        el().key(format!("wi-del-{idx}"))
                            .role("button")
                            .label(format!("Delete {}", item.name))
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .size(20.0, 20.0)
                            .radius(4.0)
                            .center()
                            .hover_fill(danger.alpha(0.25))
                            .press_fill(danger.alpha(0.45))
                            .on_press(move |s: &mut State| s.delete_work_item(idx))
                            .child(text("x").font(type_::MONO_CAPTION).color(t.text_secondary)),
                        tips,
                        "Delete this work item from the project",
                    ));

                header_row = header_row.child(left_part).child(actions);
                wi_section = wi_section.child(header_row);

                if expanded {
                    let id_p = item.id.clone();
                    let id_exp = item.id.clone();
                    let id_n = item.id.clone();
                    let id_c = item.id.clone();
                    let id_browse = item.id.clone();
                    let latest_rec = handle.project.latest_output_for_work_item(&item.id);
                    let out_rel = latest_rec
                        .map(|r| r.path.clone())
                        .unwrap_or_else(|| item.output_path.clone());
                    let out_rec_id = latest_rec.map(|r| r.id.clone());
                    let out_rel_ctx = out_rel.clone();
                    let out_size_meta = s
                        .project_files
                        .work_item_bytes
                        .get(&item.id)
                        .copied()
                        .or_else(|| s.project_files.file_sizes.get(&out_rel).copied())
                        .filter(|&b| b > 0)
                        .map(cache::format_bytes);
                    let model_selected = item.has_model_selected();
                    let inputs_meta = if item.is_video_post_process() {
                        item.tuning.post_process.compact_summary()
                    } else if item.kind == WorkItemKind::LoraTrain {
                        if model_selected {
                            item.tuning.lora_train.compact_summary(item.inputs.len())
                        } else {
                            "select base model".to_owned()
                        }
                    } else if item.kind == WorkItemKind::CharacterDataset {
                        if model_selected {
                            item.tuning.character_dataset.compact_summary()
                        } else {
                            "select reference model".to_owned()
                        }
                    } else if item.kind == WorkItemKind::Story {
                        item.tuning.story.compact_summary()
                    } else if model_selected {
                        format!("{} in · {}", item.inputs.len(), item.adapter.label())
                    } else {
                        "select model".to_owned()
                    };

                    // 0. Model selection FIRST in work item fields (cached models only)
                    if !matches!(item.kind, WorkItemKind::VideoConcat | WorkItemKind::Story) {
                        let (target_cat, empty_hint) = match item.kind {
                            WorkItemKind::ImageGenerate => (
                                ModelCategory::ImageGeneration,
                                "No cached image models found",
                            ),
                            WorkItemKind::VideoGenerate => (
                                ModelCategory::VideoGeneration,
                                "No cached video models found",
                            ),
                            WorkItemKind::AudioGenerate => (
                                ModelCategory::AudioGeneration,
                                "No cached audio models found",
                            ),
                            WorkItemKind::LoraTrain => (
                                ModelCategory::ImageGeneration,
                                "No cached trainable base models found (download FLUX.2-klein-base, FLUX.1-dev, Z-Image, Qwen-Image, or SDXL in Hugging Face)",
                            ),
                            WorkItemKind::CharacterDataset => (
                                ModelCategory::ImageGeneration,
                                "No cached reference image models found (download FLUX.2-klein-9b-kv, Qwen-Image-Edit, or FLUX.1-Kontext in Hugging Face)",
                            ),
                            WorkItemKind::VideoConcat | WorkItemKind::Story => unreachable!(),
                        };
                        let mut cached_opts: Vec<(String, String, String, Option<ModelAdapter>)> =
                            Vec::new();
                        if item.kind == WorkItemKind::VideoGenerate {
                            cached_opts.push((
                                project::VIDEO_POST_PROCESS_MODEL_ID.to_owned(),
                                "Video Post-Process (Upscale / VFI / Enhance)".to_owned(),
                                model_option_tooltip(project::VIDEO_POST_PROCESS_MODEL_ID, 0),
                                Some(ModelAdapter::VideoPostProcess),
                            ));
                        }
                        if item.kind == WorkItemKind::LoraTrain {
                            let mut trainable: Vec<_> = s
                                .effective_cached_models()
                                .iter()
                                .filter(|m| crate::models::is_lora_trainable_model(m))
                                .collect();
                            // Sort undistilled base checkpoints first (`base-9B`, `base-4B`).
                            trainable.sort_by_key(|m| {
                                (
                                    crate::models::is_lora_train_distilled_checkpoint(&m.repo_id),
                                    m.repo_id.to_ascii_lowercase(),
                                )
                            });
                            cached_opts.extend(trainable.into_iter().map(|m| {
                                let distilled_tag =
                                    if crate::models::is_lora_train_distilled_checkpoint(&m.repo_id)
                                    {
                                        " · distilled"
                                    } else {
                                        " · recommended base"
                                    };
                                (
                                    m.repo_id.clone(),
                                    format!(
                                        "{} ({}{})",
                                        m.repo_id,
                                        cache::format_bytes(m.size_bytes),
                                        distilled_tag
                                    ),
                                    model_option_tooltip(&m.repo_id, m.size_bytes),
                                    Some(ModelAdapter::LoraTrain),
                                )
                            }));
                        } else if item.kind == WorkItemKind::CharacterDataset {
                            let mut ref_models: Vec<_> = s
                                .effective_cached_models()
                                .iter()
                                .filter_map(|m| {
                                    let prio = crate::models::character_model_priority(m)?;
                                    Some((prio, m))
                                })
                                .collect();
                            ref_models.sort_by(|a, b| {
                                a.0.cmp(&b.0).then_with(|| {
                                    a.1.repo_id
                                        .to_ascii_lowercase()
                                        .cmp(&b.1.repo_id.to_ascii_lowercase())
                                })
                            });
                            cached_opts.extend(ref_models.into_iter().map(|(_, m)| {
                                let adapter = m.detected_adapter.unwrap_or_else(|| {
                                    ModelAdapter::infer_for_model(
                                        WorkItemKind::CharacterDataset,
                                        &m.repo_id,
                                    )
                                });
                                let sup =
                                    crate::models::character_reference_support(adapter, &m.repo_id);
                                (
                                    m.repo_id.clone(),
                                    format!(
                                        "{} ({} · {})",
                                        m.repo_id,
                                        cache::format_bytes(m.size_bytes),
                                        sup.badge()
                                    ),
                                    model_option_tooltip(&m.repo_id, m.size_bytes),
                                    m.detected_adapter,
                                )
                            }));
                        } else {
                            cached_opts.extend(
                                s.effective_cached_models()
                                    .iter()
                                    .filter(|m| {
                                        m.supports_category(target_cat)
                                            && m.supported
                                            && (item.kind != WorkItemKind::AudioGenerate
                                                || m.detected_adapter
                                                    .map(|a| {
                                                        a.is_valid_for_kind(
                                                            WorkItemKind::AudioGenerate,
                                                        )
                                                    })
                                                    .unwrap_or_else(|| {
                                                        ModelAdapter::infer_for_audio_model(
                                                            &m.repo_id,
                                                        )
                                                        .is_valid_for_kind(
                                                            WorkItemKind::AudioGenerate,
                                                        )
                                                    }))
                                    })
                                    .map(|m| {
                                        (
                                            m.repo_id.clone(),
                                            format!(
                                                "{} ({})",
                                                m.repo_id,
                                                cache::format_bytes(m.size_bytes)
                                            ),
                                            model_option_tooltip(&m.repo_id, m.size_bytes),
                                            m.detected_adapter,
                                        )
                                    }),
                            );
                        }
                        let dd_id = format!("wi-model-{}", item.id);
                        wi_section = wi_section.child(tree_model_dropdown(
                            dd_id.clone(),
                            format!("dd-wi-model-{idx}"),
                            format!("dd-opt-wi-model-{idx}"),
                            item.model_id.clone(),
                            "Select model...",
                            empty_hint,
                            "Choose an available cached model for this work item (tuning is disabled until a model is selected; changing models resets tuning defaults)",
                            cached_opts,
                            18.0,
                            s.open_dropdown.as_deref() == Some(dd_id.as_str()),
                            tips,
                            t,
                            accent,
                            item.id.clone(),
                            false,
                        ));
                    }

                    if caps.uses_prompt
                        && !matches!(
                            item.kind,
                            WorkItemKind::CharacterDataset | WorkItemKind::Story
                        )
                    {
                        let id_exp_neg = item.id.clone();
                        // 1. User-authored Prompt (#26)
                        wi_section = wi_section.child(tip(
                        tree_row_owned(
                            format!("tree-wi-{idx}-prompt"),
                            "Prompt".to_owned(),
                            None,
                            s.is_tree_leaf_selected(
                                &TreeNavNode::WorkItemPrompt(item.id.clone()),
                                &TreeSelection::WorkItemPrompt(item.id.clone()),
                            ),
                            18.0,
                            t,
                            accent,
                            move |s: &mut State| {
                                s.select_tree_node(TreeSelection::WorkItemPrompt(id_p.clone()));
                            },
                        ),
                        tips,
                        "Primary prompt describing what to generate or edit (always preserved verbatim)",
                    ));

                        // 2. User-authored Negative Prompt (when model selected & supports negative prompts) (#5)
                        if model_selected && caps.uses_negative_prompt {
                            wi_section = wi_section.child(tip(
                                tree_row_owned(
                                    format!("tree-wi-{idx}-neg"),
                                    "Negative Prompt".to_owned(),
                                    None,
                                    s.is_tree_leaf_selected(
                                        &TreeNavNode::WorkItemNegative(item.id.clone()),
                                        &TreeSelection::WorkItemNegative(item.id.clone()),
                                    ),
                                    18.0,
                                    t,
                                    accent,
                                    move |s: &mut State| {
                                        s.select_tree_node(TreeSelection::WorkItemNegative(
                                            id_n.clone(),
                                        ));
                                    },
                                ),
                                tips,
                                "Negative prompt: artifacts, styles, or motion to discourage during generation (used by SDXL, SD 3.5, SD 1.5, Z-Image base, Qwen-Image/Edit, HiDream-I1-Full, Wan 2.2, LTX, HunyuanVideo, and CogVideoX)",
                            ));
                        }

                        // 2b. Collapsible Prompt Expansion toggle + indented Expanded Prompt / Expanded Negative Prompt
                        let id_exp_toggle = item.id.clone();
                        let id_exp_section = item.id.clone();
                        let toggle_on = llm_on && item.expand_prompt;
                        let exp_section_open =
                            llm_on && s.expanded_prompt_sections.contains(&item.id);
                        let exp_chevron = if exp_section_open { "▾" } else { "▸" };
                        let exp_toggle_tip = if llm_on {
                            "Expand & autotune this work item's prompt (including reference descriptions) using Local LLM before generation. Click the label to collapse or expand LLM output fields.".to_owned()
                        } else {
                            "Prompt Expansion unavailable: Enable Local LLM and select a GGUF model in System Config first.".to_owned()
                        };
                        let mut exp_switch = el()
                            .key(format!("tree-wi-{idx}-expand-toggle"))
                            .role("switch")
                            .checked(toggle_on)
                            .label(format!("Expand prompt for {}", item.name))
                            .focusable(llm_on)
                            .cursor(if llm_on {
                                Cursor::Pointer
                            } else {
                                Cursor::Default
                            })
                            .size(30.0, 16.0)
                            .radius(8.0)
                            .fill(if toggle_on { accent } else { t.control_off })
                            .motion(motion::SNAPPY)
                            .child(
                                el().key(format!("tree-wi-{idx}-expand-toggle-knob"))
                                    .size(12.0, 12.0)
                                    .radius(6.0)
                                    .fill(t.knob)
                                    .absolute(if toggle_on { 16.0 } else { 2.0 }, 2.0),
                            );
                        if llm_on {
                            let id_exp_open = item.id.clone();
                            exp_switch = exp_switch.on_press(move |s: &mut State| {
                                let mut now_on = false;
                                s.mutate_work_item_autosave(&id_exp_toggle, |wi| {
                                    wi.expand_prompt = !wi.expand_prompt;
                                    now_on = wi.expand_prompt;
                                });
                                if now_on {
                                    s.expanded_prompt_sections.insert(id_exp_open.clone());
                                } else {
                                    s.expanded_prompt_sections.remove(&id_exp_open);
                                }
                            });
                        }
                        let exp_nav_focused = s.is_tree_nav_focused(
                            &TreeNavNode::WorkItemPromptExpansion(item.id.clone()),
                        );
                        let mut exp_label_btn = el()
                            .key(format!("tree-wi-{idx}-expand-section"))
                            .role("button")
                            .label(format!("Toggle Prompt Expansion fields for {}", item.name))
                            .focusable(llm_on)
                            .cursor(if llm_on {
                                Cursor::Pointer
                            } else {
                                Cursor::Default
                            })
                            .grow(1.0)
                            .min_w(0.0)
                            .px(4.0)
                            .py(1.0)
                            .radius(4.0)
                            .fill(if exp_nav_focused {
                                t.hover
                            } else {
                                t.bg.alpha(0.0)
                            })
                            .border(
                                1.0,
                                if exp_nav_focused {
                                    accent
                                } else {
                                    t.bg.alpha(0.0)
                                },
                            )
                            .child(
                                text(format!("{exp_chevron} Prompt Expansion"))
                                    .shrink()
                                    .min_w(0.0)
                                    .font(type_::MONO_CAPTION)
                                    .color(if toggle_on || exp_nav_focused {
                                        t.text
                                    } else {
                                        t.text_secondary
                                    })
                                    .truncate(),
                            );
                        if llm_on {
                            exp_label_btn = exp_label_btn.on_press(move |s: &mut State| {
                                if !s.expanded_prompt_sections.remove(&id_exp_section) {
                                    s.expanded_prompt_sections.insert(id_exp_section.clone());
                                }
                                s.tree_nav_focus = Some(TreeNavNode::WorkItemPromptExpansion(
                                    id_exp_section.clone(),
                                ));
                            });
                        }
                        wi_section = wi_section.child(tip(
                            row()
                                .w_full()
                                .pl(26.0)
                                .pr(8.0)
                                .py(3.0)
                                .justify_between()
                                .items_center()
                                .gap(6.0)
                                .opacity(if llm_on { 1.0 } else { 0.45 })
                                .aria_disabled(!llm_on)
                                .child(exp_label_btn)
                                .child(exp_switch),
                            tips,
                            exp_toggle_tip,
                        ));

                        if exp_section_open {
                            // 3. Expanded Prompt (indented underneath Prompt Expansion)
                            let exp_active = llm_on && item.expand_prompt;
                            let exp_meta = if item.expanded_prompt.is_some() {
                                Some("LLM".to_owned())
                            } else if exp_active {
                                Some("pending".to_owned())
                            } else {
                                Some("disabled".to_owned())
                            };
                            let exp_tip = if !llm_on {
                                "Expanded Prompt (disabled): Enable Local LLM in System Config to autotune prompts for this model."
                            } else if !item.expand_prompt {
                                "Expanded Prompt (disabled): Turn on Prompt Expansion above to generate an expanded prompt."
                            } else {
                                "Prompt autotuned by the local LLM for this model at run time; saved separately so your original prompt is never overwritten."
                            };
                            let exp_row = if llm_on
                                && (exp_active || item.expanded_prompt.is_some())
                            {
                                tree_row_owned(
                                    format!("tree-wi-{idx}-expanded"),
                                    "Expanded Prompt".to_owned(),
                                    exp_meta,
                                    s.is_tree_leaf_selected(
                                        &TreeNavNode::WorkItemExpandedPrompt(item.id.clone()),
                                        &TreeSelection::WorkItemExpandedPrompt(item.id.clone()),
                                    ),
                                    32.0,
                                    t,
                                    accent,
                                    move |s: &mut State| {
                                        s.select_tree_node(TreeSelection::WorkItemExpandedPrompt(
                                            id_exp.clone(),
                                        ));
                                    },
                                )
                            } else {
                                tree_row_owned(
                                    format!("tree-wi-{idx}-expanded"),
                                    "Expanded Prompt".to_owned(),
                                    exp_meta,
                                    false,
                                    32.0,
                                    t,
                                    t.text_secondary,
                                    |_| {},
                                )
                                .opacity(0.45)
                                .aria_disabled(true)
                            };
                            wi_section = wi_section.child(tip(exp_row, tips, exp_tip));

                            // 4. Expanded Negative Prompt (indented underneath Prompt Expansion)
                            let show_neg_exp = model_selected && caps.uses_negative_prompt;
                            if show_neg_exp {
                                let exp_neg_active =
                                    llm_on && item.expand_prompt && item.expand_negative_prompt;
                                let exp_neg_meta = if item.expanded_negative_prompt.is_some() {
                                    Some("LLM".to_owned())
                                } else if exp_neg_active {
                                    Some("pending".to_owned())
                                } else {
                                    Some("disabled".to_owned())
                                };
                                let exp_neg_tip = if !llm_on {
                                    "Expanded Negative Prompt (disabled): Enable Local LLM to auto-generate negative prompts."
                                } else if !item.expand_prompt || !item.expand_negative_prompt {
                                    "Expanded Negative Prompt (disabled): Enable Prompt Expansion and Auto-generate Negative Prompt in Tuning."
                                } else {
                                    "Negative prompt auto-generated by the local LLM tailored to your positive prompt."
                                };
                                let exp_neg_row = if llm_on
                                    && (exp_neg_active || item.expanded_negative_prompt.is_some())
                                {
                                    tree_row_owned(
                                        format!("tree-wi-{idx}-expanded-neg"),
                                        "Expanded Negative Prompt".to_owned(),
                                        exp_neg_meta,
                                        s.is_tree_leaf_selected(
                                            &TreeNavNode::WorkItemExpandedNegativePrompt(
                                                item.id.clone(),
                                            ),
                                            &TreeSelection::WorkItemExpandedNegativePrompt(
                                                item.id.clone(),
                                            ),
                                        ),
                                        32.0,
                                        t,
                                        accent,
                                        move |s: &mut State| {
                                            s.select_tree_node(
                                                TreeSelection::WorkItemExpandedNegativePrompt(
                                                    id_exp_neg.clone(),
                                                ),
                                            );
                                        },
                                    )
                                } else {
                                    tree_row_owned(
                                        format!("tree-wi-{idx}-expanded-neg"),
                                        "Expanded Negative Prompt".to_owned(),
                                        exp_neg_meta,
                                        false,
                                        32.0,
                                        t,
                                        t.text_secondary,
                                        |_| {},
                                    )
                                    .opacity(0.45)
                                    .aria_disabled(true)
                                };
                                wi_section = wi_section.child(tip(exp_neg_row, tips, exp_neg_tip));
                            }
                        }
                    }

                    let tuning_row = if model_selected
                        || matches!(
                            item.kind,
                            WorkItemKind::CharacterDataset | WorkItemKind::Story
                        ) {
                        let row_label = if item.kind == WorkItemKind::Story {
                            "Story Studio"
                        } else {
                            "Tuning"
                        };
                        let row_tip = if item.kind == WorkItemKind::Story {
                            "Edit multi-paragraph story prose, character synthesis settings, and editable Hero portrait prompt"
                        } else {
                            "Locked to the selected model: chained inputs, resolution, seed, steps, and model-specific tuning parameters"
                        };
                        tip(
                            tree_row_owned(
                                format!("tree-wi-{idx}-config"),
                                row_label.to_owned(),
                                Some(inputs_meta),
                                s.is_tree_leaf_selected(
                                    &TreeNavNode::WorkItemConfig(item.id.clone()),
                                    &TreeSelection::WorkItemConfig(item.id.clone()),
                                ),
                                18.0,
                                t,
                                accent,
                                move |s: &mut State| {
                                    s.select_tree_node(TreeSelection::WorkItemConfig(id_c.clone()));
                                },
                            ),
                            tips,
                            row_tip,
                        )
                    } else {
                        tip(
                            tree_row_owned(
                                format!("tree-wi-{idx}-config"),
                                "Tuning".to_owned(),
                                Some(inputs_meta),
                                false,
                                18.0,
                                t,
                                t.text_secondary,
                                |_| {},
                            )
                            .opacity(0.45)
                            .aria_disabled(true),
                            tips,
                            "Tuning (disabled): Select a cached model above before configuring tuning parameters.",
                        )
                    };
                    wi_section = wi_section.child(tuning_row);

                    // Reference images / inputs directly inside the work item dropdown (also a drop target).
                    let ref_drop_target = DragHoverTarget::WorkItemRefs(item.id.clone());
                    let ref_drop_p = ref_drop_target.clone();
                    let ref_drop_f = ref_drop_target.clone();
                    let ref_drop_id_p = item.id.clone();
                    let ref_drop_id_f = item.id.clone();
                    let ref_drop_hovered = s.drag_hover_target.as_ref() == Some(&ref_drop_target);

                    wi_section = wi_section.child(
                    row()
                        .key(format!("tree-wi-{idx}-refs-header"))
                        .w_full()
                        .pl(26.0)
                        .pr(8.0)
                        .py(3.0)
                        .radius(4.0)
                        .fill(if ref_drop_hovered {
                            accent.alpha(0.18)
                        } else {
                            t.bg.alpha(0.0)
                        })
                        .justify_between()
                        .items_center()
                        .gap(6.0)
                        .accepts_payload(|_: &State, payload| {
                            payload
                                .downcast_ref::<LigmaDragItem>()
                                .is_some_and(|d| !matches!(d, LigmaDragItem::Folder { .. }))
                        })
                        .on_payload_hover(move |s: &mut State, hover, _tx: &mut Tx| {
                            if hover.phase() == PayloadHoverPhase::Leave {
                                if s.drag_hover_target.as_ref() == Some(&ref_drop_p) {
                                    s.drag_hover_target = None;
                                }
                            } else {
                                s.drag_hover_target = Some(ref_drop_p.clone());
                            }
                        })
                        .on_payload_drop_as(
                            move |s: &mut State, dragged: &LigmaDragItem, _pt, _tx: &mut Tx| {
                                s.attach_dropped_item_to_work_item(&ref_drop_id_p, dragged);
                            },
                        )
                        .on_drop_hover(move |s: &mut State, hovered: bool, _tx: &mut Tx| {
                            if hovered {
                                s.drag_hover_target = Some(ref_drop_f.clone());
                            } else if s.drag_hover_target.as_ref() == Some(&ref_drop_f) {
                                s.drag_hover_target = None;
                            }
                        })
                        .on_drop_files(move |s: &mut State, files: &[PathBuf], _tx: &mut Tx| {
                            s.drag_hover_target = None;
                            if !files.is_empty() {
                                s.spawn_import_reference_files(ref_drop_id_f.clone(), files.to_vec());
                            }
                        })
                        .child(
                            text(if item.is_video_post_process() {
                                format!("Input Video ({})", item.inputs.len())
                            } else if item.kind == WorkItemKind::LoraTrain {
                                format!("Training Images ({})", item.inputs.len())
                            } else if item.kind == WorkItemKind::CharacterDataset {
                                format!("Hero Reference ({})", item.inputs.len())
                            } else if item.kind == WorkItemKind::Story {
                                format!("Optional Hero ({})", item.inputs.len())
                            } else {
                                format!("References ({})", item.inputs.len())
                            })
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary),
                        )
                        .child(tip(
                            el().key(format!("tree-wi-{idx}-add-ref"))
                                .role("button")
                                .label(format!("Add reference file to {}", item.name))
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .px(6.0)
                                .py(2.0)
                                .radius(4.0)
                                .fill(t.control_track)
                                .hover_fill(t.hover)
                                .on_press(move |s: &mut State, tx: &mut Tx| {
                                    s.open_reference_file_picker(id_browse.clone(), tx);
                                })
                                .child(
                                    text("+ Browse...")
                                        .font(type_::MONO_CAPTION)
                                        .color(accent),
                                ),
                            tips,
                            "Browse your computer for reference image(s) — copies them into the project's assets/ folder, or drag previews/assets right here",
                        )),
                );

                    for (inp_idx, inp) in item.inputs.iter().enumerate() {
                        let (ref_label, ref_meta, ref_rel_path, ref_tip) = match inp {
                            WorkInput::AssetFile { path, role } => {
                                let preserved = project::is_preserved_input_path(path);
                                let fname = if preserved {
                                    project::display_name_for_input_path(path).to_owned()
                                } else {
                                    handle.project.asset_display_name(path)
                                };
                                let base_meta = s
                                    .project_files
                                    .file_sizes
                                    .get(path)
                                    .map(|&b| {
                                        format!("{} · {}", role.label(), cache::format_bytes(b))
                                    })
                                    .unwrap_or_else(|| role.label().to_owned());
                                let sz = if preserved {
                                    format!("{base_meta} · preserved")
                                } else {
                                    base_meta
                                };
                                let tip_msg = if preserved {
                                    "Preserved immutable reference copy owned by this work item · Click to preview · Right-click to reveal or remove"
                                } else {
                                    "Click to preview reference image · Right-click to show in file browser or remove"
                                };
                                (fname, Some(sz), Some(path.clone()), tip_msg)
                            }
                            WorkInput::OutputRef { output_id, role } => {
                                let rec = handle.project.output_record_by_id(output_id);
                                let rel = rec.map(|r| r.path.clone());
                                let fname = rec
                                    .map(|r| handle.project.output_display_name(r))
                                    .unwrap_or_else(|| "missing output".to_owned());
                                let sz = rel
                                    .as_deref()
                                    .and_then(|p| s.project_files.file_sizes.get(p).copied())
                                    .map(|b| {
                                        format!("{} · {}", role.label(), cache::format_bytes(b))
                                    })
                                    .unwrap_or_else(|| format!("{} · output", role.label()));
                                (
                                    fname,
                                    Some(sz),
                                    rel,
                                    "Linked historical output (stays connected even if renamed) · Click to preview · Right-click to reveal or remove",
                                )
                            }
                            WorkInput::WorkItemOutput {
                                work_item_id: up_id,
                                role,
                            } => {
                                let up_name = handle
                                    .project
                                    .work_items
                                    .iter()
                                    .find(|w| w.id == *up_id)
                                    .map(|w| w.name.clone())
                                    .unwrap_or_else(|| up_id.clone());
                                let up_path = handle
                                    .project
                                    .latest_output_for_work_item(up_id)
                                    .map(|r| r.path.clone())
                                    .or_else(|| {
                                        handle
                                            .project
                                            .work_items
                                            .iter()
                                            .find(|w| w.id == *up_id)
                                            .map(|w| w.output_path.clone())
                                    });
                                let exists = up_path
                                    .as_ref()
                                    .is_some_and(|p| s.project_files.file_sizes.contains_key(p));
                                let meta = if exists {
                                    format!("{} · ready", role.label())
                                } else {
                                    format!("{} · pending", role.label())
                                };
                                (
                                    format!("From: {up_name}"),
                                    Some(meta),
                                    if exists { up_path } else { None },
                                    "Chained upstream output — previews once generated (pending upstream outputs are allowed before running)",
                                )
                            }
                        };

                        let id_sel_ref = item.id.clone();
                        let id_ctx_ref = item.id.clone();
                        let id_rm_ref = item.id.clone();
                        let has_desc = !item.input_description(inp_idx).trim().is_empty();
                        let ref_meta_display = match (ref_meta, has_desc) {
                            (Some(m), true) => Some(format!("{m} · desc")),
                            (Some(m), false) => Some(m),
                            (None, true) => Some("desc".to_owned()),
                            (None, false) => None,
                        };
                        let selected_ref = s.is_tree_leaf_selected(
                            &TreeNavNode::WorkItemInput {
                                work_item_id: item.id.clone(),
                                input_idx: inp_idx,
                            },
                            &TreeSelection::WorkItemInput {
                                work_item_id: item.id.clone(),
                                input_idx: inp_idx,
                            },
                        );
                        wi_section = wi_section.child(
                            row()
                                .w_full()
                                .items_center()
                                .gap(4.0)
                                .child(
                                    tip(
                                        tree_row_owned(
                                            format!("tree-wi-{idx}-ref-{inp_idx}"),
                                            ref_label,
                                            ref_meta_display,
                                            selected_ref,
                                            28.0,
                                            t,
                                            accent,
                                            move |s: &mut State| {
                                                s.select_tree_node(TreeSelection::WorkItemInput {
                                                    work_item_id: id_sel_ref.clone(),
                                                    input_idx: inp_idx,
                                                });
                                            },
                                        )
                                        .grow(1.0)
                                        .min_w(0.0)
                                        .on_secondary_press(
                                            move |s: &mut State, pos: PointerPress, _tx: &mut Tx| {
                                                s.cancel_active_rename();
                                                s.open_dropdown = None;
                                                s.context_menu = Some(ContextMenuState {
                                                    target: ContextMenuTarget::ReferenceInput {
                                                        work_item_id: id_ctx_ref.clone(),
                                                        input_idx: inp_idx,
                                                        rel_path: ref_rel_path.clone(),
                                                        is_audio: false,
                                                    },
                                                    x: pos.x,
                                                    y: pos.y,
                                                });
                                            },
                                        ),
                                        tips,
                                        ref_tip,
                                    )
                                    .grow(1.0)
                                    .min_w(0.0),
                                )
                                .child(tip(
                                    el().key(format!("tree-wi-{idx}-ref-del-{inp_idx}"))
                                        .role("button")
                                        .label(format!("Remove reference {}", inp_idx + 1))
                                        .focusable(true)
                                        .cursor(Cursor::Pointer)
                                        .px(5.0)
                                        .py(2.0)
                                        .radius(4.0)
                                        .fill(t.control_track)
                                        .hover_fill(danger.alpha(0.24))
                                        .on_press(move |s: &mut State| {
                                            s.mutate_work_item_autosave(&id_rm_ref, |wi| {
                                                wi.remove_input(inp_idx);
                                            });
                                            s.spawn_prune_provenance_and_rescan();
                                        })
                                        .child(
                                            text("x")
                                                .font(type_::MONO_CAPTION)
                                                .color(t.text_secondary),
                                        ),
                                    tips,
                                    "Remove this reference input from the work item",
                                )),
                        );
                    }

                    // Collapsible Audio sub-section on Video work items (below References, above Output).
                    if item.kind == WorkItemKind::VideoGenerate {
                        let audio_expanded = s.expanded_audio_sections.contains(&item.id);
                        let audio_model_selected = item.audio.has_model_selected();
                        let audio_eff_adapter = item.audio.effective_adapter();
                        let audio_caps = item.audio.capabilities();
                        let audio_on = item.audio.enabled;
                        let audio_chevron = if audio_expanded { "▾" } else { "▸" };
                        let audio_meta_text = if audio_on {
                            if audio_model_selected {
                                format!("on · {}", audio_eff_adapter.label())
                            } else {
                                "on · select model".to_owned()
                            }
                        } else if item.has_builtin_video_audio() {
                            if item.adapter == ModelAdapter::MiniMaxH3 {
                                "built-in (MiniMax-H3)".to_owned()
                            } else {
                                "built-in (LTX-2)".to_owned()
                            }
                        } else {
                            "off".to_owned()
                        };
                        let id_aud_toggle_exp = item.id.clone();
                        let id_aud_enable = item.id.clone();
                        let id_aud_enable_exp = item.id.clone();

                        let audio_switch = tip(
                            el().key(format!("tree-wi-{idx}-audio-enable"))
                                .role("switch")
                                .checked(audio_on)
                                .label(format!("Enable audio generation for {}", item.name))
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .size(30.0, 16.0)
                                .radius(8.0)
                                .fill(if audio_on { accent } else { t.control_off })
                                .motion(motion::SNAPPY)
                                .on_press(move |s: &mut State| {
                                    let mut now_on = false;
                                    s.mutate_work_item_autosave(&id_aud_enable, |wi| {
                                        wi.audio.enabled = !wi.audio.enabled;
                                        now_on = wi.audio.enabled;
                                    });
                                    if now_on {
                                        s.expanded_audio_sections.insert(id_aud_enable_exp.clone());
                                    }
                                })
                                .child(
                                    el().key(format!("tree-wi-{idx}-audio-enable-knob"))
                                        .size(12.0, 12.0)
                                        .radius(6.0)
                                        .fill(t.knob)
                                        .absolute(if audio_on { 16.0 } else { 2.0 }, 2.0),
                                ),
                            tips,
                            if audio_on {
                                "Audio generation enabled — runs after video renders and merges into the final MP4"
                            } else if item.has_builtin_video_audio() {
                                if item.adapter == ModelAdapter::MiniMaxH3 {
                                    "Using MiniMax-H3 built-in synchronized audio — toggle on to replace or mix with a dedicated audio model"
                                } else {
                                    "Using LTX-2 built-in synchronized audio — toggle on to replace or mix with a dedicated audio model"
                                }
                            } else {
                                "Enable post-video audio generation (Foley, SFX, ambience, music, or speech) and merge into final MP4"
                            },
                        );

                        let audio_nav_focused = s.is_tree_nav_focused(
                            &TreeNavNode::WorkItemAudioSection(item.id.clone()),
                        );
                        wi_section = wi_section.child(
                            row()
                                .key(format!("tree-wi-{idx}-audio-header"))
                                .w_full()
                                .pl(18.0)
                                .pr(8.0)
                                .py(4.0)
                                .radius(radius::SM)
                                .items_center()
                                .justify_between()
                                .gap(6.0)
                                .fill(if audio_nav_focused {
                                    t.hover
                                } else if audio_expanded {
                                    t.card.alpha(0.75)
                                } else {
                                    t.bg.alpha(0.0)
                                })
                                .border(
                                    1.0,
                                    if audio_nav_focused {
                                        accent
                                    } else {
                                        t.bg.alpha(0.0)
                                    },
                                )
                                .hover_fill(t.hover)
                                .child(
                                    tip(
                                        el().key(format!("tree-wi-{idx}-audio-expand"))
                                            .role("button")
                                            .label(format!("Toggle Audio section for {}", item.name))
                                            .focusable(true)
                                            .cursor(Cursor::Pointer)
                                            .grow(1.0)
                                            .min_w(0.0)
                                            .on_press(move |s: &mut State| {
                                                if !s
                                                    .expanded_audio_sections
                                                    .remove(&id_aud_toggle_exp)
                                                {
                                                    s.expanded_audio_sections
                                                        .insert(id_aud_toggle_exp.clone());
                                                }
                                                s.tree_nav_focus =
                                                    Some(TreeNavNode::WorkItemAudioSection(
                                                        id_aud_toggle_exp.clone(),
                                                    ));
                                            })
                                            .child(
                                                row()
                                                    .w_full()
                                                    .items_center()
                                                    .gap(6.0)
                                                    .child(
                                                        text(format!("{audio_chevron} Audio"))
                                                            .font(type_::LABEL)
                                                            .color(if audio_on {
                                                                t.text
                                                            } else {
                                                                t.text_secondary
                                                            }),
                                                    )
                                                    .child(
                                                        text(audio_meta_text)
                                                            .shrink()
                                                            .font(type_::MONO_CAPTION)
                                                            .color(if audio_on {
                                                                accent
                                                            } else {
                                                                t.text_secondary
                                                            })
                                                            .truncate(),
                                                    ),
                                            ),
                                        tips,
                                        "Expand or collapse Audio prompt, tuning, and references for this video",
                                    )
                                    .grow(1.0)
                                    .min_w(0.0),
                                )
                                .child(audio_switch),
                        );

                        if audio_expanded {
                            let id_ap = item.id.clone();
                            let id_an = item.id.clone();
                            let id_a_exp = item.id.clone();
                            let id_a_exp_neg = item.id.clone();
                            let id_a_cfg = item.id.clone();
                            let id_a_exp_toggle = item.id.clone();
                            let id_a_browse = item.id.clone();

                            // 0. Audio Model selection FIRST (available cached audio-capable models)
                            let audio_cached_opts: Vec<(
                                String,
                                String,
                                String,
                                Option<ModelAdapter>,
                            )> = s
                                .effective_cached_models()
                                .iter()
                                .filter(|m| {
                                    m.supports_category(ModelCategory::AudioGeneration)
                                        && m.supported
                                })
                                .map(|m| {
                                    (
                                        m.repo_id.clone(),
                                        format!(
                                            "{} ({})",
                                            m.repo_id,
                                            cache::format_bytes(m.size_bytes)
                                        ),
                                        model_option_tooltip(&m.repo_id, m.size_bytes),
                                        m.detected_adapter,
                                    )
                                })
                                .collect();
                            let audio_dd_id = format!("wi-audio-model-{}", item.id);
                            wi_section = wi_section.child(tree_model_dropdown(
                                audio_dd_id.clone(),
                                format!("dd-wi-audio-model-{idx}"),
                                format!("dd-opt-wi-audio-model-{idx}"),
                                item.audio.model_id.clone(),
                                "Select audio model...",
                                "No cached audio models found",
                                "Choose an available cached audio model for this video (Audio Tuning is disabled until a model is selected; changing models resets audio tuning defaults)",
                                audio_cached_opts,
                                32.0,
                                s.open_dropdown.as_deref() == Some(audio_dd_id.as_str()),
                                tips,
                                t,
                                accent,
                                item.id.clone(),
                                true,
                            ));

                            // 1. Audio Prompt
                            wi_section = wi_section.child(tip(
                                tree_row_owned(
                                    format!("tree-wi-{idx}-audio-prompt"),
                                    "Prompt".to_owned(),
                                    None,
                                    s.is_tree_leaf_selected(
                                        &TreeNavNode::WorkItemAudioPrompt(item.id.clone()),
                                        &TreeSelection::WorkItemAudioPrompt(item.id.clone()),
                                    ),
                                    32.0,
                                    t,
                                    accent,
                                    move |s: &mut State| {
                                        s.select_tree_node(TreeSelection::WorkItemAudioPrompt(
                                            id_ap.clone(),
                                        ));
                                    },
                                ),
                                tips,
                                "Audio prompt describing Foley, ambient soundscape, music, or narration (leave blank to infer from parent video prompt)",
                            ));

                            // 2. Audio Negative Prompt
                            if audio_model_selected && audio_caps.uses_negative_prompt {
                                wi_section = wi_section.child(tip(
                                    tree_row_owned(
                                        format!("tree-wi-{idx}-audio-neg"),
                                        "Negative Prompt".to_owned(),
                                        None,
                                        s.is_tree_leaf_selected(
                                            &TreeNavNode::WorkItemAudioNegative(item.id.clone()),
                                            &TreeSelection::WorkItemAudioNegative(
                                                item.id.clone(),
                                            ),
                                        ),
                                        32.0,
                                        t,
                                        accent,
                                        move |s: &mut State| {
                                            s.select_tree_node(
                                                TreeSelection::WorkItemAudioNegative(
                                                    id_an.clone(),
                                                ),
                                            );
                                        },
                                    ),
                                    tips,
                                    "Audio negative prompt: acoustic artifacts, speech, or music to avoid during synthesis",
                                ));
                            }

                            // 2b. Collapsible Audio Prompt Expansion toggle + indented Expanded Prompt / Negative Prompt
                            let id_a_exp_section = item.id.clone();
                            let a_toggle_on = llm_on && item.audio.expand_prompt;
                            let a_exp_section_open =
                                llm_on && s.expanded_audio_prompt_sections.contains(&item.id);
                            let a_exp_chevron = if a_exp_section_open { "▾" } else { "▸" };
                            let a_exp_tip = if llm_on {
                                "Expand & autotune this video's audio prompt using Local LLM (with parent video visual context). Click the label to collapse or expand LLM output fields.".to_owned()
                            } else {
                                "Prompt Expansion unavailable: Enable Local LLM and select a GGUF model in System Config first.".to_owned()
                            };
                            let mut a_exp_switch = el()
                                .key(format!("tree-wi-{idx}-audio-expand-toggle"))
                                .role("switch")
                                .checked(a_toggle_on)
                                .label(format!("Expand audio prompt for {}", item.name))
                                .focusable(llm_on)
                                .cursor(if llm_on {
                                    Cursor::Pointer
                                } else {
                                    Cursor::Default
                                })
                                .size(30.0, 16.0)
                                .radius(8.0)
                                .fill(if a_toggle_on { accent } else { t.control_off })
                                .motion(motion::SNAPPY)
                                .child(
                                    el().key(format!("tree-wi-{idx}-audio-expand-toggle-knob"))
                                        .size(12.0, 12.0)
                                        .radius(6.0)
                                        .fill(t.knob)
                                        .absolute(if a_toggle_on { 16.0 } else { 2.0 }, 2.0),
                                );
                            if llm_on {
                                let id_a_exp_open = item.id.clone();
                                a_exp_switch = a_exp_switch.on_press(move |s: &mut State| {
                                    let mut now_on = false;
                                    s.mutate_work_item_autosave(&id_a_exp_toggle, |wi| {
                                        wi.audio.expand_prompt = !wi.audio.expand_prompt;
                                        now_on = wi.audio.expand_prompt;
                                    });
                                    if now_on {
                                        s.expanded_audio_prompt_sections
                                            .insert(id_a_exp_open.clone());
                                    } else {
                                        s.expanded_audio_prompt_sections.remove(&id_a_exp_open);
                                    }
                                });
                            }
                            let a_exp_nav_focused = s.is_tree_nav_focused(
                                &TreeNavNode::WorkItemAudioPromptExpansion(item.id.clone()),
                            );
                            let mut a_exp_label_btn = el()
                                .key(format!("tree-wi-{idx}-audio-expand-section"))
                                .role("button")
                                .label(format!(
                                    "Toggle Audio Prompt Expansion fields for {}",
                                    item.name
                                ))
                                .focusable(llm_on)
                                .cursor(if llm_on {
                                    Cursor::Pointer
                                } else {
                                    Cursor::Default
                                })
                                .grow(1.0)
                                .min_w(0.0)
                                .px(4.0)
                                .py(1.0)
                                .radius(4.0)
                                .fill(if a_exp_nav_focused {
                                    t.hover
                                } else {
                                    t.bg.alpha(0.0)
                                })
                                .border(
                                    1.0,
                                    if a_exp_nav_focused {
                                        accent
                                    } else {
                                        t.bg.alpha(0.0)
                                    },
                                )
                                .child(
                                    text(format!("{a_exp_chevron} Prompt Expansion"))
                                        .shrink()
                                        .min_w(0.0)
                                        .font(type_::MONO_CAPTION)
                                        .color(if a_toggle_on || a_exp_nav_focused {
                                            t.text
                                        } else {
                                            t.text_secondary
                                        })
                                        .truncate(),
                                );
                            if llm_on {
                                a_exp_label_btn = a_exp_label_btn.on_press(move |s: &mut State| {
                                    if !s.expanded_audio_prompt_sections.remove(&id_a_exp_section) {
                                        s.expanded_audio_prompt_sections
                                            .insert(id_a_exp_section.clone());
                                    }
                                    s.tree_nav_focus =
                                        Some(TreeNavNode::WorkItemAudioPromptExpansion(
                                            id_a_exp_section.clone(),
                                        ));
                                });
                            }
                            wi_section = wi_section.child(tip(
                                row()
                                    .w_full()
                                    .pl(40.0)
                                    .pr(8.0)
                                    .py(3.0)
                                    .justify_between()
                                    .items_center()
                                    .gap(6.0)
                                    .opacity(if llm_on { 1.0 } else { 0.45 })
                                    .aria_disabled(!llm_on)
                                    .child(a_exp_label_btn)
                                    .child(a_exp_switch),
                                tips,
                                a_exp_tip,
                            ));

                            if a_exp_section_open {
                                // 3. Audio Expanded Prompt (indented underneath Prompt Expansion)
                                let a_exp_active = llm_on && item.audio.expand_prompt;
                                let a_exp_meta = if item.audio.expanded_prompt.is_some() {
                                    Some("LLM".to_owned())
                                } else if a_exp_active {
                                    Some("pending".to_owned())
                                } else {
                                    Some("disabled".to_owned())
                                };
                                let a_exp_row = if llm_on
                                    && (a_exp_active || item.audio.expanded_prompt.is_some())
                                {
                                    tree_row_owned(
                                        format!("tree-wi-{idx}-audio-expanded"),
                                        "Expanded Prompt".to_owned(),
                                        a_exp_meta,
                                        s.is_tree_leaf_selected(
                                            &TreeNavNode::WorkItemAudioExpandedPrompt(
                                                item.id.clone(),
                                            ),
                                            &TreeSelection::WorkItemAudioExpandedPrompt(
                                                item.id.clone(),
                                            ),
                                        ),
                                        46.0,
                                        t,
                                        accent,
                                        move |s: &mut State| {
                                            s.select_tree_node(
                                                TreeSelection::WorkItemAudioExpandedPrompt(
                                                    id_a_exp.clone(),
                                                ),
                                            );
                                        },
                                    )
                                } else {
                                    tree_row_owned(
                                        format!("tree-wi-{idx}-audio-expanded"),
                                        "Expanded Prompt".to_owned(),
                                        a_exp_meta,
                                        false,
                                        46.0,
                                        t,
                                        t.text_secondary,
                                        |_| {},
                                    )
                                    .opacity(0.45)
                                    .aria_disabled(true)
                                };
                                wi_section = wi_section.child(tip(
                                    a_exp_row,
                                    tips,
                                    "Audio prompt autotuned by the local LLM using the packaged audio guide and parent video context",
                                ));

                                // 4. Audio Expanded Negative Prompt (indented underneath Prompt Expansion)
                                let show_a_neg_exp =
                                    audio_model_selected && audio_caps.uses_negative_prompt;
                                if show_a_neg_exp {
                                    let a_exp_neg_active = llm_on
                                        && item.audio.expand_prompt
                                        && item.audio.expand_negative_prompt;
                                    let a_exp_neg_meta =
                                        if item.audio.expanded_negative_prompt.is_some() {
                                            Some("LLM".to_owned())
                                        } else if a_exp_neg_active {
                                            Some("pending".to_owned())
                                        } else {
                                            Some("disabled".to_owned())
                                        };
                                    let a_exp_neg_row = if llm_on
                                        && (a_exp_neg_active
                                            || item.audio.expanded_negative_prompt.is_some())
                                    {
                                        tree_row_owned(
                                            format!("tree-wi-{idx}-audio-expanded-neg"),
                                            "Expanded Negative Prompt".to_owned(),
                                            a_exp_neg_meta,
                                            s.is_tree_leaf_selected(
                                                &TreeNavNode::WorkItemAudioExpandedNegativePrompt(
                                                    item.id.clone(),
                                                ),
                                                &TreeSelection::WorkItemAudioExpandedNegativePrompt(
                                                    item.id.clone(),
                                                ),
                                            ),
                                            46.0,
                                            t,
                                            accent,
                                            move |s: &mut State| {
                                                s.select_tree_node(
                                                    TreeSelection::WorkItemAudioExpandedNegativePrompt(
                                                        id_a_exp_neg.clone(),
                                                    ),
                                                );
                                            },
                                        )
                                    } else {
                                        tree_row_owned(
                                            format!("tree-wi-{idx}-audio-expanded-neg"),
                                            "Expanded Negative Prompt".to_owned(),
                                            a_exp_neg_meta,
                                            false,
                                            46.0,
                                            t,
                                            t.text_secondary,
                                            |_| {},
                                        )
                                        .opacity(0.45)
                                        .aria_disabled(true)
                                    };
                                    wi_section = wi_section.child(tip(
                                        a_exp_neg_row,
                                        tips,
                                        "Audio negative prompt auto-generated by the local LLM for the selected audio model",
                                    ));
                                }
                            }

                            // 5. Audio Tuning (disabled until an audio model is selected)
                            let audio_inputs_meta = if audio_model_selected {
                                format!(
                                    "{} in · {}",
                                    item.audio.inputs.len(),
                                    audio_eff_adapter.label()
                                )
                            } else {
                                "select model".to_owned()
                            };
                            let audio_tuning_row = if audio_model_selected {
                                tip(
                                    tree_row_owned(
                                        format!("tree-wi-{idx}-audio-config"),
                                        "Tuning".to_owned(),
                                        Some(audio_inputs_meta),
                                        s.is_tree_leaf_selected(
                                            &TreeNavNode::WorkItemAudioConfig(item.id.clone()),
                                            &TreeSelection::WorkItemAudioConfig(item.id.clone()),
                                        ),
                                        32.0,
                                        t,
                                        accent,
                                        move |s: &mut State| {
                                            s.select_tree_node(TreeSelection::WorkItemAudioConfig(
                                                id_a_cfg.clone(),
                                            ));
                                        },
                                    ),
                                    tips,
                                    "Locked to the selected audio model: seed, steps, guidance, mix mode, and model-specific audio parameters (video duration & fps are inferred automatically)",
                                )
                            } else {
                                tip(
                                    tree_row_owned(
                                        format!("tree-wi-{idx}-audio-config"),
                                        "Tuning".to_owned(),
                                        Some(audio_inputs_meta),
                                        false,
                                        32.0,
                                        t,
                                        t.text_secondary,
                                        |_| {},
                                    )
                                    .opacity(0.45)
                                    .aria_disabled(true),
                                    tips,
                                    "Audio Tuning (disabled): Select a cached audio model above before configuring audio tuning parameters.",
                                )
                            };
                            wi_section = wi_section.child(audio_tuning_row);

                            // 6. Audio References header & dropzone
                            let a_ref_drop_target =
                                DragHoverTarget::WorkItemAudioRefs(item.id.clone());
                            let a_ref_drop_p = a_ref_drop_target.clone();
                            let a_ref_drop_f = a_ref_drop_target.clone();
                            let a_ref_drop_id_p = item.id.clone();
                            let a_ref_drop_id_f = item.id.clone();
                            let a_ref_drop_hovered =
                                s.drag_hover_target.as_ref() == Some(&a_ref_drop_target);

                            wi_section = wi_section.child(
                                row()
                                    .key(format!("tree-wi-{idx}-audio-refs-header"))
                                    .w_full()
                                    .pl(40.0)
                                    .pr(8.0)
                                    .py(3.0)
                                    .radius(4.0)
                                    .fill(if a_ref_drop_hovered {
                                        accent.alpha(0.18)
                                    } else {
                                        t.bg.alpha(0.0)
                                    })
                                    .justify_between()
                                    .items_center()
                                    .gap(6.0)
                                    .accepts_payload(|_: &State, payload| {
                                        payload.downcast_ref::<LigmaDragItem>().is_some_and(|d| {
                                            !matches!(d, LigmaDragItem::Folder { .. })
                                        })
                                    })
                                    .on_payload_hover(move |s: &mut State, hover, _tx: &mut Tx| {
                                        if hover.phase() == PayloadHoverPhase::Leave {
                                            if s.drag_hover_target.as_ref() == Some(&a_ref_drop_p) {
                                                s.drag_hover_target = None;
                                            }
                                        } else {
                                            s.drag_hover_target = Some(a_ref_drop_p.clone());
                                        }
                                    })
                                    .on_payload_drop_as(
                                        move |s: &mut State,
                                              dragged: &LigmaDragItem,
                                              _pt,
                                              _tx: &mut Tx| {
                                            s.attach_dropped_item_to_work_item_audio(
                                                &a_ref_drop_id_p,
                                                dragged,
                                            );
                                        },
                                    )
                                    .on_drop_hover(move |s: &mut State, hovered: bool, _tx: &mut Tx| {
                                        if hovered {
                                            s.drag_hover_target = Some(a_ref_drop_f.clone());
                                        } else if s.drag_hover_target.as_ref()
                                            == Some(&a_ref_drop_f)
                                        {
                                            s.drag_hover_target = None;
                                        }
                                    })
                                    .on_drop_files(
                                        move |s: &mut State, files: &[PathBuf], _tx: &mut Tx| {
                                            s.drag_hover_target = None;
                                            if !files.is_empty() {
                                                s.spawn_import_audio_reference_files(
                                                    a_ref_drop_id_f.clone(),
                                                    files.to_vec(),
                                                );
                                            }
                                        },
                                    )
                                    .child(
                                        text(format!("References ({})", item.audio.inputs.len()))
                                            .font(type_::MONO_CAPTION)
                                            .color(t.text_secondary),
                                    )
                                    .child(tip(
                                        el().key(format!("tree-wi-{idx}-audio-add-ref"))
                                            .role("button")
                                            .label(format!(
                                                "Add audio reference file to {}",
                                                item.name
                                            ))
                                            .focusable(true)
                                            .cursor(Cursor::Pointer)
                                            .px(6.0)
                                            .py(2.0)
                                            .radius(4.0)
                                            .fill(t.control_track)
                                            .hover_fill(t.hover)
                                            .on_press(move |s: &mut State, tx: &mut Tx| {
                                                s.open_audio_reference_file_picker(
                                                    id_a_browse.clone(),
                                                    tx,
                                                );
                                            })
                                            .child(
                                                text("+ Browse...")
                                                    .font(type_::MONO_CAPTION)
                                                    .color(accent),
                                            ),
                                        tips,
                                        "Browse for audio reference files (.wav, .mp3, .flac, .ogg, .m4a) for melody/style conditioning or drop files here",
                                    )),
                            );

                            for (a_idx, inp) in item.audio.inputs.iter().enumerate() {
                                let (a_label, a_meta, a_rel_path) = match inp {
                                    WorkInput::AssetFile { path, role } => {
                                        let fname = project::display_name_for_input_path(path);
                                        let preserved = project::is_preserved_input_path(path);
                                        let base_meta = s
                                            .project_files
                                            .file_sizes
                                            .get(path)
                                            .map(|&b| {
                                                format!(
                                                    "{} · {}",
                                                    role.label(),
                                                    cache::format_bytes(b)
                                                )
                                            })
                                            .unwrap_or_else(|| role.label().to_owned());
                                        let sz = if preserved {
                                            format!("{base_meta} · preserved")
                                        } else {
                                            base_meta
                                        };
                                        (fname.to_owned(), Some(sz), Some(path.clone()))
                                    }
                                    WorkInput::OutputRef { output_id, role } => {
                                        let rec = handle.project.output_record_by_id(output_id);
                                        let rel = rec.map(|r| r.path.clone());
                                        let fname = rel
                                            .as_deref()
                                            .and_then(|p| Path::new(p).file_name())
                                            .and_then(|n| n.to_str())
                                            .unwrap_or("missing output")
                                            .to_owned();
                                        (fname, Some(format!("{} · output", role.label())), rel)
                                    }
                                    WorkInput::WorkItemOutput {
                                        work_item_id: up_id,
                                        role,
                                    } => {
                                        let up_name = handle
                                            .project
                                            .work_items
                                            .iter()
                                            .find(|w| w.id == *up_id)
                                            .map(|w| w.name.clone())
                                            .unwrap_or_else(|| up_id.clone());
                                        (
                                            format!("From: {up_name}"),
                                            Some(role.label().to_owned()),
                                            None,
                                        )
                                    }
                                };
                                let id_sel_aref = item.id.clone();
                                let id_ctx_aref = item.id.clone();
                                let id_rm_aref = item.id.clone();
                                let has_desc =
                                    !item.audio.input_description(a_idx).trim().is_empty();
                                let a_meta_disp = match (a_meta, has_desc) {
                                    (Some(m), true) => Some(format!("{m} · desc")),
                                    (Some(m), false) => Some(m),
                                    (None, true) => Some("desc".to_owned()),
                                    (None, false) => None,
                                };
                                let sel_aref = s.is_tree_leaf_selected(
                                    &TreeNavNode::WorkItemAudioInput {
                                        work_item_id: item.id.clone(),
                                        input_idx: a_idx,
                                    },
                                    &TreeSelection::WorkItemAudioInput {
                                        work_item_id: item.id.clone(),
                                        input_idx: a_idx,
                                    },
                                );
                                wi_section = wi_section.child(
                                    row()
                                        .w_full()
                                        .items_center()
                                        .gap(4.0)
                                        .child(
                                            tip(
                                                tree_row_owned(
                                                    format!("tree-wi-{idx}-audio-ref-{a_idx}"),
                                                    a_label,
                                                    a_meta_disp,
                                                    sel_aref,
                                                    42.0,
                                                    t,
                                                    accent,
                                                    move |s: &mut State| {
                                                        s.select_tree_node(
                                                            TreeSelection::WorkItemAudioInput {
                                                                work_item_id: id_sel_aref.clone(),
                                                                input_idx: a_idx,
                                                            },
                                                        );
                                                    },
                                                )
                                                .grow(1.0)
                                                .min_w(0.0)
                                                .on_secondary_press(
                                                    move |s: &mut State,
                                                          pos: PointerPress,
                                                          _tx: &mut Tx| {
                                                        s.cancel_active_rename();
                                                        s.open_dropdown = None;
                                                        s.context_menu = Some(ContextMenuState {
                                                            target:
                                                                ContextMenuTarget::ReferenceInput {
                                                                    work_item_id: id_ctx_aref
                                                                        .clone(),
                                                                    input_idx: a_idx,
                                                                    rel_path: a_rel_path.clone(),
                                                                    is_audio: true,
                                                                },
                                                            x: pos.x,
                                                            y: pos.y,
                                                        });
                                                    },
                                                ),
                                                tips,
                                                "Click to preview/describe audio reference · Right-click to reveal or remove",
                                            )
                                            .grow(1.0)
                                            .min_w(0.0),
                                        )
                                        .child(tip(
                                            el().key(format!(
                                                "tree-wi-{idx}-audio-ref-del-{a_idx}"
                                            ))
                                            .role("button")
                                            .label(format!("Remove audio reference {}", a_idx + 1))
                                            .focusable(true)
                                            .cursor(Cursor::Pointer)
                                            .px(5.0)
                                            .py(2.0)
                                            .radius(4.0)
                                            .fill(t.control_track)
                                            .hover_fill(danger.alpha(0.24))
                                            .on_press(move |s: &mut State| {
                                                s.mutate_work_item_autosave(&id_rm_aref, |wi| {
                                                    wi.audio.remove_input(a_idx);
                                                });
                                                s.spawn_prune_provenance_and_rescan();
                                            })
                                            .child(
                                                text("x")
                                                    .font(type_::MONO_CAPTION)
                                                    .color(t.text_secondary),
                                            ),
                                            tips,
                                            "Remove this audio reference",
                                        )),
                                );
                            }
                        }
                    }

                    let out_disp_name = handle.project.output_display_name_for_path(&out_rel);
                    let out_exists =
                        s.project_files.file_sizes.contains_key(&out_rel) || out_rec_id.is_some();
                    let is_renaming_wi_out = out_exists
                        && matches!(
                            &s.active_rename,
                            Some(ActiveRenameTarget::Output {
                                rel_path,
                                source,
                                ..
                            }) if rel_path == &out_rel
                                && *source == RenameOutputSource::WorkItemRow(item.id.clone())
                        );
                    if !out_exists {
                        wi_section = wi_section.child(tip(
                            tree_row_owned(
                                format!("tree-wi-{idx}-output"),
                                "Output: n/a".to_owned(),
                                Some("not generated".to_owned()),
                                false,
                                18.0,
                                t,
                                t.text_secondary,
                                |_| {},
                            )
                            .opacity(0.46)
                            .aria_disabled(true),
                            tips,
                            "No output file exists yet (or it was deleted). Run the queue to generate this output.",
                        ));
                    } else if is_renaming_wi_out {
                        let rel_blur = out_rel.clone();
                        let src_blur = RenameOutputSource::WorkItemRow(item.id.clone());
                        wi_section = wi_section.child(inline_rename_row(
                            s,
                            InlineRenameKeys {
                                row_key: format!("tree-wi-{idx}-output-rename"),
                                input_key: format!("tree-wi-{idx}-output-rename-input"),
                                ok_key: format!("tree-wi-{idx}-output-rename-ok"),
                                cancel_key: format!("tree-wi-{idx}-output-rename-cancel"),
                            },
                            InlineRenameLabels {
                                input_label: "Rename output",
                                ok_label: "Save output name",
                                ok_tooltip: "Confirm output name (Enter)",
                            },
                            InlineRenameStyle::CardRow {
                                indent: 18.0,
                                mono: true,
                                leading_folder_icon: false,
                            },
                            tips,
                            t,
                            accent,
                            move |s| {
                                matches!(
                                    &s.active_rename,
                                    Some(ActiveRenameTarget::Output {
                                        rel_path,
                                        source,
                                        ..
                                    }) if rel_path == &rel_blur && source == &src_blur
                                )
                            },
                            |s| s.commit_active_rename(),
                            |s| s.cancel_active_rename(),
                        ));
                    } else {
                        let out_rel_dbl = out_rel.clone();
                        let wi_id_dbl = item.id.clone();
                        let wi_id_ctx = item.id.clone();
                        let wi_id_out_sel = item.id.clone();
                        let wi_out_tip = format!(
                            "File: {out_rel} · Click to preview · Double-click to rename · Drag onto any work item to use as input · Right-click for actions"
                        );
                        let wi_out_selected = s.is_tree_leaf_selected(
                            &TreeNavNode::WorkItemOutput(item.id.clone()),
                            &TreeSelection::OutputFile(out_rel.clone()),
                        );
                        wi_section = wi_section.child(tip(
                            tree_row_owned(
                                format!("tree-wi-{idx}-output"),
                                format!("Output: {out_disp_name}"),
                                out_size_meta,
                                wi_out_selected,
                                18.0,
                                t,
                                accent,
                                move |s: &mut State| {
                                    s.select_tree_node_with_nav(
                                        TreeSelection::OutputFile(out_rel.clone()),
                                        TreeNavNode::WorkItemOutput(wi_id_out_sel.clone()),
                                    );
                                },
                            )
                            .on_double_press(move |s: &mut State, tx: &mut Tx| {
                                s.begin_rename_output_from_tx(
                                    out_rel_dbl.clone(),
                                    RenameOutputSource::WorkItemRow(wi_id_dbl.clone()),
                                    tx,
                                );
                            })
                            .drag_payload(LigmaDragItem::Output {
                                output_id: out_rec_id.clone(),
                                rel_path: out_rel_ctx.clone(),
                            })
                            .drag_preview_label(format!("Output: {out_disp_name}"))
                            .on_payload_drag_end(|s: &mut State, _outcome, _tx: &mut Tx| {
                                s.drag_hover_target = None;
                            })
                            .on_secondary_press(
                                move |s: &mut State, pos: PointerPress, _tx: &mut Tx| {
                                    s.cancel_active_rename();
                                    s.open_dropdown = None;
                                    s.context_menu = Some(ContextMenuState {
                                        target: ContextMenuTarget::Output {
                                            rel_path: out_rel_ctx.clone(),
                                            output_record_id: out_rec_id.clone(),
                                            source: RenameOutputSource::WorkItemRow(
                                                wi_id_ctx.clone(),
                                            ),
                                        },
                                        x: pos.x,
                                        y: pos.y,
                                    });
                                },
                            ),
                            tips,
                            wi_out_tip,
                        ));
                    }
                }
            }
        }
    }

    wi_section
}

#[allow(clippy::too_many_arguments)]
fn tree_model_dropdown(
    dropdown_id: String,
    trigger_key: String,
    opt_key_prefix: String,
    current_model_id: String,
    placeholder: &'static str,
    empty_hint: &'static str,
    tooltip: &'static str,
    options: Vec<(String, String, String, Option<ModelAdapter>)>,
    indent: f32,
    is_open: bool,
    tips: bool,
    t: Theme,
    accent: Color,
    work_item_id: String,
    is_audio: bool,
) -> El {
    let has_selection = !current_model_id.trim().is_empty();
    let current_display = if current_model_id == project::VIDEO_POST_PROCESS_MODEL_ID {
        "Video Post-Process".to_owned()
    } else if has_selection {
        current_model_id.clone()
    } else {
        placeholder.to_owned()
    };
    let dd_toggle = dropdown_id.clone();

    let trigger = tip(
        row()
            .w_full()
            .pl(8.0 + indent)
            .pr(8.0)
            .py(3.0)
            .items_center()
            .justify_between()
            .gap(6.0)
            .child(text("Model").font(type_::BODY).color(if has_selection {
                t.text_secondary
            } else {
                t.text
            }))
            .child(
                el().key(trigger_key)
                    .role("button")
                    .label(format!("Model: {current_display}"))
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .grow(1.0)
                    .min_w(60.0)
                    .px(7.0)
                    .py(3.0)
                    .radius(radius::SM)
                    .fill(t.card)
                    .hover_fill(t.hover)
                    .border(1.0, if is_open { accent } else { t.card_border })
                    .on_press(move |s: &mut State| {
                        if s.open_dropdown.as_deref() == Some(dd_toggle.as_str()) {
                            s.open_dropdown = None;
                        } else {
                            s.open_dropdown = Some(dd_toggle.clone());
                        }
                    })
                    .child(
                        row()
                            .w_full()
                            .justify_between()
                            .items_center()
                            .gap(6.0)
                            .child(
                                text(current_display)
                                    .shrink()
                                    .min_w(0.0)
                                    .font(type_::MONO_CAPTION)
                                    .color(if has_selection {
                                        t.text
                                    } else {
                                        t.text_secondary
                                    })
                                    .truncate(),
                            )
                            .child(
                                text(if is_open { "^" } else { "v" })
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text_secondary),
                            ),
                    ),
            ),
        tips,
        tooltip,
    );

    let mut wrapper = col().w_full().gap(3.0).child(trigger);
    if is_open {
        let mut menu = col()
            .key(format!("dd-menu-{dropdown_id}"))
            .w_full()
            .max_h(180.0)
            .min_h(0.0)
            .scroll(ScrollSpec::default())
            .padding(4.0)
            .gap(2.0)
            .radius(radius::SM)
            .fill(t.card)
            .border(1.0, accent.alpha(0.6));

        if options.is_empty() {
            menu = menu
                .child(
                    text(empty_hint)
                        .px(6.0)
                        .py(4.0)
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary)
                        .wrap(),
                )
                .child(
                    el().key(format!("{opt_key_prefix}-open-hf"))
                        .role("button")
                        .label("Open Hugging Face to download models")
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .w_full()
                        .px(6.0)
                        .py(4.0)
                        .radius(4.0)
                        .fill(accent.alpha(0.14))
                        .hover_fill(accent.alpha(0.24))
                        .on_press(|s: &mut State| {
                            s.open_dropdown = None;
                            s.active_menu = Some(MenuTab::HuggingFace);
                        })
                        .child(
                            text("Open Hugging Face to download models...")
                                .font(type_::MONO_CAPTION)
                                .color(accent)
                                .truncate(),
                        ),
                );
        } else {
            for (i, (repo_id, display, opt_tip, detected)) in options.into_iter().enumerate() {
                let selected = repo_id == current_model_id;
                let wi_id = work_item_id.clone();
                let val_clone = repo_id.clone();
                let item_el = el()
                    .key(format!("{opt_key_prefix}-{i}"))
                    .role("button")
                    .label(display.clone())
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .w_full()
                    .px(7.0)
                    .py(4.0)
                    .radius(4.0)
                    .fill(if selected {
                        accent.alpha(0.18)
                    } else {
                        t.control_track.alpha(0.02)
                    })
                    .hover_fill(t.hover)
                    .on_press(move |s: &mut State| {
                        s.request_model_change(
                            wi_id.clone(),
                            is_audio,
                            val_clone.clone(),
                            detected,
                        );
                    })
                    .child(
                        row()
                            .w_full()
                            .justify_between()
                            .items_center()
                            .gap(6.0)
                            .child(
                                text(display)
                                    .shrink()
                                    .min_w(0.0)
                                    .font(type_::MONO_CAPTION)
                                    .color(if selected { accent } else { t.text })
                                    .truncate(),
                            )
                            .child(
                                text(if selected { "*" } else { "" })
                                    .font(type_::MONO_CAPTION)
                                    .color(accent),
                            ),
                    );
                menu = menu.child(if opt_tip.is_empty() {
                    item_el
                } else {
                    tip(item_el, tips, opt_tip)
                });
            }
        }
        wrapper = wrapper.child(col().w_full().pl(8.0 + indent).pr(8.0).child(menu));
    }
    wrapper
}
