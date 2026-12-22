//! Project file tree, work items tree, drag-and-drop, and inline context actions.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use rune::tok::{self, Theme, motion, radius, type_};
use rune::{
    Color, Cursor, El, KeyEvent, PayloadHoverPhase, PointerPress, ScrollSpec, Tx, col, el, icon,
    row, text, text_input,
};

use crate::hf::cache::{self, ModelCategory};
use crate::icons::ICON_FOLDER;
use crate::models::model_option_tooltip;
use crate::project::{
    self, ModelAdapter, OrganizedEntry, SECTION_ROOT_KEY, TreeSectionKind, WorkInput, WorkItem,
    WorkItemKind,
};
use crate::queue::WorkItemRunState;
use crate::ui::widgets::{compact_button, tip, tree_row, tree_row_owned};
use crate::workspace::{TreeNavNode, TreeSelection};
use crate::{
    ActiveRenameTarget, ContextMenuState, ContextMenuTarget, DragHoverTarget, DropPosition,
    LigmaDragItem, MenuTab, RenameOutputSource, State,
};

pub(super) fn workspace_tree_view(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let mut tree = col()
        .key("workspace-tree")
        .grow(s.workspace_editor_split_frac)
        .w_full()
        .min_h(110.0)
        .scroll(ScrollSpec::default())
        .scroll_margin(16.0)
        .on_key(|s: &mut State, ev: &KeyEvent, tx: &mut Tx| s.handle_workspace_tree_key(ev, tx))
        .padding(12.0)
        .gap(8.0);

    let Some(handle) = &s.active_project else {
        return tree.child(
            col()
                .w_full()
                .padding(14.0)
                .gap(6.0)
                .radius(radius::MD)
                .fill(t.card)
                .border(1.0, t.card_border)
                .child(text("No project open").font(type_::LABEL).color(t.text))
                .child(
                    text("Open or create a project from the Projects menu to manage work items, prompts, and System Config.")
                        .font(type_::BODY)
                        .color(t.text_secondary)
                        .wrap(),
                ),
        );
    };

    let sys_selected =
        s.is_tree_leaf_selected(&TreeNavNode::SystemConfig, &TreeSelection::SystemConfig);
    let sys_card = col()
        .key("section-system-config")
        .w_full()
        .padding(8.0)
        .gap(4.0)
        .radius(radius::MD)
        .fill(t.card.alpha(0.45))
        .border(1.0, t.card_border)
        .child(tip(
            tree_row(
                "tree-system-config",
                "System Config",
                None,
                sys_selected,
                0.0,
                t,
                accent,
                |s: &mut State| s.select_tree_node(TreeSelection::SystemConfig),
            ),
            tips,
            "Project-level hardware, Python runtime, VRAM offload, and Local LLM (llama-server) settings",
        ));
    tree = tree.child(sys_card);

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
                    "Add a new image generation or editing work item (FLUX.2, FLUX.1/Kontext, Ideogram 4.6, Qwen-Image/Edit, Z-Image, SDXL, SD 3.5, SD 1.5, HiDream-I1)",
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
                    "Add a new video generation work item (Wan 2.2/2.1, MiniMax-H3, LTX-2/LTX-Video, HunyuanVideo, CogVideoX)",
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
                    "Add a standalone audio generation work item (AudioLDM 2, Stable Audio Open, MusicGen, MMAudio, TangoFlux, Bark, HunyuanVideo-Foley)",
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
                    "Add an ffmpeg lossless video concatenation step to join prior video clips",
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
                text("Use + Image, + Video, + Audio, or + Concat above to add a work item.")
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary)
                    .wrap(),
            );
        } else {
            let danger = tok::accent(2, s.config.dark_mode);
            let ok_color = tok::accent(4, s.config.dark_mode);

            for (idx, item) in handle.project.work_items.iter().enumerate() {
                let expanded = s.expanded_items.contains(&item.id);
                let is_renaming = matches!(
                    &s.active_rename,
                    Some(ActiveRenameTarget::WorkItem(rid)) if rid == &item.id
                );
                let run_state = s.work_item_states.get(&item.id);
                let report_key = s.report_key_for_work_item(&item.id);
                let has_report = report_key.is_some();
                let pending_q_count = handle.project.queued_count_for_work_item(&item.id);
                let status_tag = if let Some(var_run) = s.active_variation_run_for_base(&item.id) {
                    match run_state {
                        Some(WorkItemRunState::Running { step, total, .. }) => {
                            let v = var_run
                                .current_variation
                                .unwrap_or((var_run.completed + 1).min(var_run.total));
                            if *total > 0 {
                                format!("var {v}/{} · {step}/{total}", var_run.total)
                            } else {
                                format!("var {v}/{}", var_run.total)
                            }
                        }
                        Some(WorkItemRunState::Queued) => {
                            format!("var 0/{}", var_run.total)
                        }
                        _ => run_state
                            .map(WorkItemRunState::short_label)
                            .unwrap_or_default(),
                    }
                } else {
                    run_state
                        .map(WorkItemRunState::short_label)
                        .unwrap_or_default()
                };
                let status_color = match run_state {
                    Some(WorkItemRunState::Completed) => ok_color,
                    Some(WorkItemRunState::Failed { .. }) => danger,
                    Some(WorkItemRunState::Running { .. }) => accent,
                    _ => t.text_secondary,
                };

                let item_id_toggle = item.id.clone();
                let item_id_select = item.id.clone();
                let item_id_rename = item.id.clone();
                let item_id_ctx = item.id.clone();
                let item_id_report = report_key.unwrap_or_else(|| item.id.clone());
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
                    row()
                        .key(format!("tree-wi-rename-{idx}"))
                        .grow(1.0)
                        .min_w(0.0)
                        .items_center()
                        .gap(4.0)
                        .preserve_focus_on_press(true)
                        .on_focus_within_change(move |s: &mut State, within: bool, _tx: &mut Tx| {
                            if !within
                                && matches!(
                                    &s.active_rename,
                                    Some(ActiveRenameTarget::WorkItem(rid)) if rid == &id_blur
                                )
                            {
                                s.cancel_rename_work_item();
                            }
                        })
                        .child(
                            text_input(&s.rename_edit, type_::LABEL)
                                .key(format!("tree-wi-rename-input-{idx}"))
                                .label("Rename work item")
                                .single_line()
                                .autofocus()
                                .grow(1.0)
                                .min_w(40.0)
                                .px(6.0)
                                .py(2.0)
                                .radius(4.0)
                                .fill(t.bg)
                                .border(1.0, accent)
                                .color(t.text)
                                .on_edit(|s: &mut State| &mut s.rename_edit)
                                .on_input_key(|s: &mut State, ev: &KeyEvent, tx: &mut Tx| {
                                    s.handle_rename_input_key(ev, tx)
                                })
                                .on_submit(|s: &mut State, _tx: &mut Tx| {
                                    s.commit_rename_work_item()
                                }),
                        )
                        .child(tip(
                            el().key(format!("tree-wi-rename-ok-{idx}"))
                                .role("button")
                                .label("Save name")
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .px(5.0)
                                .py(2.0)
                                .radius(4.0)
                                .fill(accent)
                                .on_press(|s: &mut State| s.commit_rename_work_item())
                                .child(text("OK").font(type_::MONO_CAPTION).color(t.knob)),
                            tips,
                            "Confirm new name (Enter)",
                        ))
                        .child(tip(
                            el().key(format!("tree-wi-rename-cancel-{idx}"))
                                .role("button")
                                .label("Cancel rename")
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .px(5.0)
                                .py(2.0)
                                .radius(4.0)
                                .fill(t.control_track)
                                .on_press(|s: &mut State| s.cancel_rename_work_item())
                                .child(text("x").font(type_::MONO_CAPTION).color(t.text_secondary)),
                            tips,
                            "Cancel rename (Esc)",
                        ))
                } else {
                    let default_sel = if caps.uses_prompt {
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
                            .child(
                                text(item.kind.badge())
                                    .font(type_::MONO_CAPTION)
                                    .color(accent),
                            ),
                    )
                    .child(name_widget);

                let mut actions = row().items_center().gap(4.0);
                if !status_tag.is_empty() {
                    if has_report {
                        actions = actions.child(tip(
                        el().key(format!("wi-failed-badge-{idx}"))
                            .role("button")
                            .label(format!("View error report for {}", item.name))
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .px(5.0)
                            .py(1.0)
                            .radius(4.0)
                            .fill(danger.alpha(0.18))
                            .hover_fill(danger.alpha(0.32))
                            .on_press(move |s: &mut State| {
                                s.show_work_item_report(&item_id_report);
                            })
                            .child(text(status_tag).font(type_::MONO_CAPTION).color(danger)),
                        tips,
                        "Failed — click to open the full error report & logs in the Preview panel",
                    ));
                    } else {
                        actions = actions.child(
                            text(status_tag)
                                .font(type_::MONO_CAPTION)
                                .color(status_color),
                        );
                    }
                }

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
                    let inputs_meta = if model_selected {
                        format!("{} in · {}", item.inputs.len(), item.adapter.label())
                    } else {
                        "select model".to_owned()
                    };

                    // 0. Model selection FIRST in work item fields (cached models only)
                    if item.kind != WorkItemKind::VideoConcat {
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
                            WorkItemKind::VideoConcat => unreachable!(),
                        };
                        let cached_opts: Vec<(String, String, String, Option<ModelAdapter>)> = s
                            .effective_cached_models()
                            .iter()
                            .filter(|m| {
                                m.supports_category(target_cat)
                                    && m.supported
                                    && (item.kind != WorkItemKind::AudioGenerate
                                        || m.detected_adapter
                                            .map(|a| {
                                                a.is_valid_for_kind(WorkItemKind::AudioGenerate)
                                            })
                                            .unwrap_or_else(|| {
                                                ModelAdapter::infer_for_audio_model(&m.repo_id)
                                                    .is_valid_for_kind(WorkItemKind::AudioGenerate)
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
                            })
                            .collect();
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

                    if caps.uses_prompt {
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

                    let tuning_row = if model_selected {
                        tip(
                            tree_row_owned(
                                format!("tree-wi-{idx}-config"),
                                "Tuning".to_owned(),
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
                            "Locked to the selected model: chained inputs, resolution, seed, steps, and model-specific tuning parameters",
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
                            text(format!("References ({})", item.inputs.len()))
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
                    let out_exists = s.project_files.file_sizes.contains_key(&out_rel)
                        || handle.root.join(&out_rel).is_file()
                        || out_rec_id.is_some();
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
                        wi_section = wi_section.child(
                            row()
                                .key(format!("tree-wi-{idx}-output-rename"))
                                .w_full()
                                .items_center()
                                .gap(4.0)
                                .pl(18.0)
                                .pr(4.0)
                                .py(3.0)
                                .radius(radius::SM)
                                .fill(t.card)
                                .border(1.0, accent)
                                .preserve_focus_on_press(true)
                                .on_focus_within_change(
                                    move |s: &mut State, within: bool, _tx: &mut Tx| {
                                        if !within
                                            && matches!(
                                                &s.active_rename,
                                                Some(ActiveRenameTarget::Output {
                                                    rel_path,
                                                    source,
                                                    ..
                                                }) if rel_path == &rel_blur && source == &src_blur
                                            )
                                        {
                                            s.cancel_active_rename();
                                        }
                                    },
                                )
                                .child(
                                    text_input(&s.rename_edit, type_::MONO_CAPTION)
                                        .key(format!("tree-wi-{idx}-output-rename-input"))
                                        .label("Rename output")
                                        .single_line()
                                        .autofocus()
                                        .grow(1.0)
                                        .min_w(60.0)
                                        .px(6.0)
                                        .py(2.0)
                                        .radius(4.0)
                                        .fill(t.bg)
                                        .border(1.0, t.card_border)
                                        .color(t.text)
                                        .on_edit(|s: &mut State| &mut s.rename_edit)
                                        .on_input_key(
                                            |s: &mut State, ev: &KeyEvent, tx: &mut Tx| {
                                                s.handle_rename_input_key(ev, tx)
                                            },
                                        )
                                        .on_submit(|s: &mut State, _tx: &mut Tx| {
                                            s.commit_active_rename()
                                        }),
                                )
                                .child(tip(
                                    el().key(format!("tree-wi-{idx}-output-rename-ok"))
                                        .role("button")
                                        .label("Save output name")
                                        .focusable(true)
                                        .cursor(Cursor::Pointer)
                                        .px(5.0)
                                        .py(2.0)
                                        .radius(4.0)
                                        .fill(accent)
                                        .on_press(|s: &mut State| s.commit_active_rename())
                                        .child(text("OK").font(type_::MONO_CAPTION).color(t.knob)),
                                    tips,
                                    "Confirm output name (Enter)",
                                ))
                                .child(tip(
                                    el().key(format!("tree-wi-{idx}-output-rename-cancel"))
                                        .role("button")
                                        .label("Cancel rename")
                                        .focusable(true)
                                        .cursor(Cursor::Pointer)
                                        .px(5.0)
                                        .py(2.0)
                                        .radius(4.0)
                                        .fill(t.control_track)
                                        .on_press(|s: &mut State| s.cancel_active_rename())
                                        .child(
                                            text("x")
                                                .font(type_::MONO_CAPTION)
                                                .color(t.text_secondary),
                                        ),
                                    tips,
                                    "Cancel rename (Esc)",
                                )),
                        );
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
    tree = tree.child(wi_section);

    if !s.project_files.prompts.is_empty() {
        tree = tree.child(
            row()
                .w_full()
                .justify_between()
                .items_center()
                .child(
                    text(format!("PROMPTS ({})", s.project_files.prompts.len()))
                        .font(type_::SECTION)
                        .color(t.text_secondary),
                )
                .child(
                    text(cache::format_bytes(s.project_files.prompts_bytes))
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary),
                ),
        );
        for (idx, rel) in s.project_files.prompts.iter().enumerate() {
            let rel_clone = rel.clone();
            tree = tree.child(tip(
                tree_row_owned(
                    format!("tree-prompt-file-{idx}"),
                    rel.clone(),
                    None,
                    s.is_tree_leaf_selected(
                        &TreeNavNode::PromptFile(rel.clone()),
                        &TreeSelection::PromptFile(rel.clone()),
                    ),
                    8.0,
                    t,
                    accent,
                    move |s: &mut State| {
                        s.select_tree_node(TreeSelection::PromptFile(rel_clone.clone()))
                    },
                ),
                tips,
                "Open and edit this prompt file from the project's prompts/ folder",
            ));
        }
    }

    let assets_drop_hovered = s.drag_hover_target == Some(DragHoverTarget::AssetsSectionRoot);
    let assets_chevron = if s.assets_collapsed { "▸" } else { "▾" };
    let assets_sec_focused = s.is_tree_nav_focused(&TreeNavNode::AssetsSection);
    let eff_assets = handle
        .project
        .assets_tree
        .effective_children(&s.project_files.assets, false);
    let assets_has_any =
        !s.project_files.assets.is_empty() || !handle.project.assets_tree.folders.is_empty();

    let assets_header = row()
        .key("tree-assets-header")
        .w_full()
        .flex_wrap()
        .justify_between()
        .items_center()
        .gap(6.0)
        .radius(4.0)
        .fill(if assets_drop_hovered {
            accent.alpha(0.18)
        } else {
            t.bg.alpha(0.0)
        })
        .accepts_payload(|s: &State, payload| {
            payload.downcast_ref::<LigmaDragItem>().is_some_and(|d| {
                s.can_drop_in_section_folder(TreeSectionKind::Assets, d, None)
            })
        })
        .on_payload_hover(|s: &mut State, hover, _tx: &mut Tx| {
            if hover.phase() == PayloadHoverPhase::Leave {
                if s.drag_hover_target == Some(DragHoverTarget::AssetsSectionRoot) {
                    s.drag_hover_target = None;
                }
            } else {
                s.drag_hover_target = Some(DragHoverTarget::AssetsSectionRoot);
            }
        })
        .on_payload_drop_as(|s: &mut State, dragged: &LigmaDragItem, _pt, _tx: &mut Tx| {
            s.move_dragged_entry_into_folder(TreeSectionKind::Assets, dragged, None);
        })
        .on_secondary_press(|s: &mut State, pos: PointerPress, _tx: &mut Tx| {
            s.cancel_active_rename();
            s.open_dropdown = None;
            s.context_menu = Some(ContextMenuState {
                target: ContextMenuTarget::SectionHeader {
                    section: TreeSectionKind::Assets,
                },
                x: pos.x,
                y: pos.y,
            });
        })
        .child(tip(
            el().key("toggle-assets-section")
                .role("button")
                .label("Toggle Assets section")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(4.0)
                .py(2.0)
                .radius(4.0)
                .fill(if assets_sec_focused {
                    t.hover
                } else {
                    t.bg.alpha(0.0)
                })
                .border(
                    1.0,
                    if assets_sec_focused {
                        accent
                    } else {
                        t.bg.alpha(0.0)
                    },
                )
                .hover_fill(t.hover)
                .on_press(|s: &mut State| {
                    s.assets_collapsed = !s.assets_collapsed;
                    s.tree_nav_focus = Some(TreeNavNode::AssetsSection);
                })
                .child(
                    text(format!(
                        "{assets_chevron} ASSETS ({})",
                        s.project_files.assets.len()
                    ))
                    .font(type_::SECTION)
                    .color(if assets_sec_focused {
                        t.text
                    } else {
                        t.text_secondary
                    }),
                ),
            tips,
            "External reference images/videos copied into this project's assets/ folder. Drop nested items here to move to root; right-click for New Folder.",
        ))
        .child(
            row()
                .items_center()
                .gap(4.0)
                .child(if s.project_files.assets_bytes > 0 {
                    text(cache::format_bytes(s.project_files.assets_bytes))
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary)
                } else {
                    el()
                })
                .child(tip(
                    el().key("assets-new-folder-btn")
                        .role("button")
                        .label("New Assets folder")
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(6.0)
                        .py(2.0)
                        .radius(4.0)
                        .fill(t.control_track)
                        .hover_fill(t.hover)
                        .on_press(|s: &mut State, tx: &mut Tx| {
                            s.create_folder_and_rename_tx(TreeSectionKind::Assets, None, tx);
                        })
                        .child(
                            text("+ Folder")
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary),
                        ),
                    tips,
                    "Create a new virtual folder in Assets (supports nested folders and drag-and-drop)",
                ))
                .child(tip(
                    el().key("assets-add-btn")
                        .role("button")
                        .label("Add reference asset")
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(6.0)
                        .py(2.0)
                        .radius(4.0)
                        .fill(t.control_track)
                        .hover_fill(t.hover)
                        .on_press(|s: &mut State, tx: &mut Tx| {
                            s.assets_collapsed = false;
                            s.open_add_asset_file_dialog(tx);
                        })
                        .child(
                            text("+ Add Reference...")
                                .font(type_::MONO_CAPTION)
                                .color(accent),
                        ),
                    tips,
                    "Select an external image or video file to copy into this project's assets/ folder for previewing and dragging into work items",
                )),
        );

    let mut assets_section = col()
        .key("section-assets")
        .w_full()
        .padding(8.0)
        .gap(4.0)
        .radius(radius::MD)
        .fill(if assets_drop_hovered {
            accent.alpha(0.14)
        } else {
            t.card.alpha(0.45)
        })
        .border(
            1.0,
            if assets_drop_hovered {
                accent
            } else {
                t.card_border
            },
        )
        .on_drop_hover(|s: &mut State, hovered: bool, _tx: &mut Tx| {
            if hovered {
                s.drag_hover_target = Some(DragHoverTarget::AssetsSectionRoot);
            } else if s.drag_hover_target == Some(DragHoverTarget::AssetsSectionRoot) {
                s.drag_hover_target = None;
            }
        })
        .on_drop_files(|s: &mut State, files: &[PathBuf], _tx: &mut Tx| {
            s.drag_hover_target = None;
            if !files.is_empty() {
                s.spawn_import_assets_to_project(files.to_vec());
            }
        })
        .child(assets_header);

    if !s.assets_collapsed {
        let asset_danger = tok::accent(2, s.config.dark_mode);
        if !assets_has_any {
            assets_section = assets_section.child(
                el().key("assets-empty-hint")
                    .w_full()
                    .on_secondary_press(|s: &mut State, pos: PointerPress, _tx: &mut Tx| {
                        s.cancel_active_rename();
                        s.open_dropdown = None;
                        s.context_menu = Some(ContextMenuState {
                            target: ContextMenuTarget::SectionHeader {
                                section: TreeSectionKind::Assets,
                            },
                            x: pos.x,
                            y: pos.y,
                        });
                    })
                    .child(
                        text("External reference images/videos copied into assets/ live here. Click + Add Reference, + Folder, or drop files to import.")
                            .font(type_::MONO_CAPTION)
                            .color(t.text_secondary)
                            .wrap(),
                    ),
            );
        } else {
            assets_section = render_assets_tree_nodes(
                assets_section,
                s,
                &handle.project,
                &eff_assets,
                SECTION_ROOT_KEY,
                0,
                tips,
                t,
                accent,
                asset_danger,
            );
        }
    }
    tree = tree.child(assets_section);

    let (output_keys, output_map) = s.output_catalog();
    let eff_outputs = handle
        .project
        .outputs_tree
        .effective_children(&output_keys, true);
    let outputs_has_any =
        !output_keys.is_empty() || !handle.project.outputs_tree.folders.is_empty();
    let outputs_drop_hovered = s.drag_hover_target == Some(DragHoverTarget::OutputsSectionRoot);

    let danger = tok::accent(2, s.config.dark_mode);
    let outputs_chevron = if s.outputs_collapsed { "▸" } else { "▾" };
    let outputs_sec_focused = s.is_tree_nav_focused(&TreeNavNode::OutputsSection);
    let mut outputs_right = row().items_center().gap(4.0);
    if s.project_files.outputs_bytes > 0 {
        outputs_right = outputs_right.child(
            text(cache::format_bytes(s.project_files.outputs_bytes))
                .key("tree-outputs-size")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary),
        );
    }
    outputs_right = outputs_right.child(tip(
        el().key("outputs-new-folder-btn")
            .role("button")
            .label("New Outputs folder")
            .focusable(true)
            .cursor(Cursor::Pointer)
            .px(6.0)
            .py(2.0)
            .radius(4.0)
            .fill(t.control_track)
            .hover_fill(t.hover)
            .on_press(|s: &mut State, tx: &mut Tx| {
                s.create_folder_and_rename_tx(TreeSectionKind::Outputs, None, tx);
            })
            .child(
                text("+ Folder")
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary),
            ),
        tips,
        "Create a new virtual folder in Outputs (supports nested folders and drag-and-drop)",
    ));
    if !output_keys.is_empty() {
        outputs_right = outputs_right.child(tip(
            el().key("outputs-clear-btn")
                .role("button")
                .label("Clear all outputs")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(6.0)
                .py(2.0)
                .radius(4.0)
                .fill(danger.alpha(0.16))
                .hover_fill(danger.alpha(0.30))
                .on_press(|s: &mut State| {
                    s.clear_outputs_modal_open = true;
                })
                .child(text("Clear").font(type_::MONO_CAPTION).color(danger)),
            tips,
            "Delete all generated output files and clear output history (asks for confirmation first)",
        ));
    }

    let outputs_header = row()
        .key("tree-outputs-header")
        .w_full()
        .flex_wrap()
        .justify_between()
        .items_center()
        .gap(6.0)
        .radius(4.0)
        .fill(if outputs_drop_hovered {
            accent.alpha(0.18)
        } else {
            t.bg.alpha(0.0)
        })
        .accepts_payload(|s: &State, payload| {
            payload.downcast_ref::<LigmaDragItem>().is_some_and(|d| {
                s.can_drop_in_section_folder(TreeSectionKind::Outputs, d, None)
            })
        })
        .on_payload_hover(|s: &mut State, hover, _tx: &mut Tx| {
            if hover.phase() == PayloadHoverPhase::Leave {
                if s.drag_hover_target == Some(DragHoverTarget::OutputsSectionRoot) {
                    s.drag_hover_target = None;
                }
            } else {
                s.drag_hover_target = Some(DragHoverTarget::OutputsSectionRoot);
            }
        })
        .on_payload_drop_as(|s: &mut State, dragged: &LigmaDragItem, _pt, _tx: &mut Tx| {
            s.move_dragged_entry_into_folder(TreeSectionKind::Outputs, dragged, None);
        })
        .on_secondary_press(|s: &mut State, pos: PointerPress, _tx: &mut Tx| {
            s.cancel_active_rename();
            s.open_dropdown = None;
            s.context_menu = Some(ContextMenuState {
                target: ContextMenuTarget::SectionHeader {
                    section: TreeSectionKind::Outputs,
                },
                x: pos.x,
                y: pos.y,
            });
        })
        .child(tip(
            el().key("toggle-outputs-section")
                .role("button")
                .label("Toggle Outputs section")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(4.0)
                .py(2.0)
                .radius(4.0)
                .fill(if outputs_sec_focused {
                    t.hover
                } else {
                    t.bg.alpha(0.0)
                })
                .border(
                    1.0,
                    if outputs_sec_focused {
                        accent
                    } else {
                        t.bg.alpha(0.0)
                    },
                )
                .hover_fill(t.hover)
                .on_press(|s: &mut State| {
                    s.outputs_collapsed = !s.outputs_collapsed;
                    s.tree_nav_focus = Some(TreeNavNode::OutputsSection);
                })
                .child(
                    text(format!("{outputs_chevron} OUTPUTS ({})", output_keys.len()))
                        .font(type_::SECTION)
                        .color(if outputs_sec_focused {
                            t.text
                        } else {
                            t.text_secondary
                        }),
                ),
            tips,
            "Expand or collapse Outputs. Drop nested items here to move to root; right-click for New Folder.",
        ))
        .child(outputs_right);

    let mut outputs_section = col()
        .key("section-outputs")
        .w_full()
        .padding(8.0)
        .gap(4.0)
        .radius(radius::MD)
        .fill(if outputs_drop_hovered {
            accent.alpha(0.14)
        } else {
            t.card.alpha(0.45)
        })
        .border(
            1.0,
            if outputs_drop_hovered {
                accent
            } else {
                t.card_border
            },
        )
        .child(outputs_header);

    if !s.outputs_collapsed {
        if !outputs_has_any {
            outputs_section = outputs_section.child(
                el().key("outputs-empty-hint")
                    .w_full()
                    .on_secondary_press(|s: &mut State, pos: PointerPress, _tx: &mut Tx| {
                        s.cancel_active_rename();
                        s.open_dropdown = None;
                        s.context_menu = Some(ContextMenuState {
                            target: ContextMenuTarget::SectionHeader {
                                section: TreeSectionKind::Outputs,
                            },
                            x: pos.x,
                            y: pos.y,
                        });
                    })
                    .child(
                        text("Prior outputs are retained automatically here along with their work item snapshots.")
                            .font(type_::MONO_CAPTION)
                            .color(t.text_secondary)
                            .wrap(),
                    ),
            );
        } else {
            outputs_section = render_outputs_tree_nodes(
                outputs_section,
                s,
                &handle.project,
                &eff_outputs,
                &output_map,
                SECTION_ROOT_KEY,
                0,
                tips,
                t,
                accent,
                danger,
            );
        }
    }
    tree = tree.child(outputs_section);

    tree
}

fn with_drop_indicator(
    row_key: String,
    row_el: El,
    pos: Option<DropPosition>,
    accent: Color,
) -> El {
    match pos {
        Some(DropPosition::Before) => col()
            .key(row_key)
            .w_full()
            .child(
                el().w_full().h(0.0).child(
                    el().w_full()
                        .h(2.0)
                        .radius(1.0)
                        .fill(accent)
                        .absolute(0.0, -1.0),
                ),
            )
            .child(row_el),
        Some(DropPosition::After) => col().key(row_key).w_full().child(row_el).child(
            el().w_full().h(0.0).child(
                el().w_full()
                    .h(2.0)
                    .radius(1.0)
                    .fill(accent)
                    .absolute(0.0, -1.0),
            ),
        ),
        _ => row_el.key(row_key),
    }
}

fn folder_drop_position(pt: Option<rune::PointerEvent>) -> DropPosition {
    if let Some(p) = pt
        && p.h > 1.0
    {
        let frac = p.y / p.h;
        if frac < 0.25 {
            DropPosition::Before
        } else if frac > 0.75 {
            DropPosition::After
        } else {
            DropPosition::Into
        }
    } else {
        DropPosition::Into
    }
}

fn item_drop_position(pt: Option<rune::PointerEvent>) -> DropPosition {
    if let Some(p) = pt
        && p.h > 1.0
        && p.y >= p.h * 0.5
    {
        DropPosition::After
    } else {
        DropPosition::Before
    }
}

fn folder_recursive_stats(
    eff: &BTreeMap<String, Vec<OrganizedEntry>>,
    folder_id: &str,
    size_lookup: &impl Fn(&str) -> u64,
) -> (usize, u64) {
    let mut count = 0usize;
    let mut bytes = 0u64;
    let mut stack = vec![folder_id.to_owned()];
    let mut visited = std::collections::HashSet::new();
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur.clone()) {
            continue;
        }
        if let Some(entries) = eff.get(&cur) {
            for e in entries {
                match e {
                    OrganizedEntry::Item { key } => {
                        count += 1;
                        bytes = bytes.saturating_add(size_lookup(key));
                    }
                    OrganizedEntry::Folder { id } => stack.push(id.clone()),
                }
            }
        }
    }
    (count, bytes)
}

#[allow(clippy::too_many_arguments)]
fn build_folder_row(
    s: &State,
    section: TreeSectionKind,
    folder: &project::VirtualFolder,
    depth: usize,
    item_count: usize,
    total_bytes: u64,
    tips: bool,
    t: Theme,
    accent: Color,
    danger: Color,
) -> El {
    let indent = 8.0 + (depth.min(6) as f32) * 14.0;
    let fid = folder.id.clone();
    let is_assets = section == TreeSectionKind::Assets;
    let key_prefix = if is_assets {
        "tree-asset-folder"
    } else {
        "tree-output-folder"
    };
    let is_renaming = matches!(
        &s.active_rename,
        Some(ActiveRenameTarget::Folder {
            section: rsec,
            folder_id: rfid,
        }) if *rsec == section && rfid == &fid
    );
    let nav_node = if is_assets {
        TreeNavNode::AssetFolder(fid.clone())
    } else {
        TreeNavNode::OutputFolder(fid.clone())
    };
    let is_focused = s.is_tree_nav_focused(&nav_node);
    let hover_pos = match &s.drag_hover_target {
        Some(DragHoverTarget::AssetFolder { folder_id, pos }) if is_assets && folder_id == &fid => {
            Some(*pos)
        }
        Some(DragHoverTarget::OutputFolder { folder_id, pos })
            if !is_assets && folder_id == &fid =>
        {
            Some(*pos)
        }
        _ => None,
    };
    let is_drop_into = hover_pos == Some(DropPosition::Into);

    if is_renaming {
        let fid_blur = fid.clone();
        return row()
            .key(format!("{key_prefix}-rename-{fid}"))
            .w_full()
            .items_center()
            .gap(4.0)
            .pl(indent)
            .pr(4.0)
            .py(3.0)
            .radius(radius::SM)
            .fill(t.card)
            .border(1.0, accent)
            .preserve_focus_on_press(true)
            .on_focus_within_change(move |s: &mut State, within: bool, _tx: &mut Tx| {
                if !within
                    && matches!(
                        &s.active_rename,
                        Some(ActiveRenameTarget::Folder {
                            section: rsec,
                            folder_id: rfid,
                        }) if *rsec == section && rfid == &fid_blur
                    )
                {
                    s.cancel_active_rename();
                }
            })
            .child(icon(&ICON_FOLDER, 13.0).color(accent))
            .child(
                text_input(&s.rename_edit, type_::LABEL)
                    .key(format!("{key_prefix}-rename-input-{fid}"))
                    .label("Rename folder")
                    .single_line()
                    .autofocus()
                    .grow(1.0)
                    .min_w(60.0)
                    .px(6.0)
                    .py(2.0)
                    .radius(4.0)
                    .fill(t.bg)
                    .border(1.0, t.card_border)
                    .color(t.text)
                    .on_edit(|s: &mut State| &mut s.rename_edit)
                    .on_input_key(|s: &mut State, ev: &KeyEvent, tx: &mut Tx| {
                        s.handle_rename_input_key(ev, tx)
                    })
                    .on_submit(|s: &mut State, _tx: &mut Tx| s.commit_active_rename()),
            )
            .child(
                el().key(format!("{key_prefix}-rename-ok-{fid}"))
                    .role("button")
                    .label("Save folder name")
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .px(5.0)
                    .py(2.0)
                    .radius(4.0)
                    .fill(accent)
                    .on_press(|s: &mut State| s.commit_active_rename())
                    .child(text("OK").font(type_::MONO_CAPTION).color(t.knob)),
            )
            .child(
                el().key(format!("{key_prefix}-rename-cancel-{fid}"))
                    .role("button")
                    .label("Cancel rename")
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .px(5.0)
                    .py(2.0)
                    .radius(4.0)
                    .fill(t.control_track)
                    .on_press(|s: &mut State| s.cancel_active_rename())
                    .child(text("x").font(type_::MONO_CAPTION).color(t.text_secondary)),
            );
    }

    let meta_text = if item_count == 0 {
        "empty".to_owned()
    } else if total_bytes > 0 {
        format!("{item_count} · {}", cache::format_bytes(total_bytes))
    } else {
        format!("{item_count}")
    };
    let chevron = if folder.collapsed { "▸" } else { "▾" };
    let fid_toggle = fid.clone();
    let fid_sel = fid.clone();
    let fid_dbl = fid.clone();
    let fid_ctx = fid.clone();
    let fid_del = fid.clone();
    let fid_acc = fid.clone();
    let fid_hov = fid.clone();
    let fid_drop = fid.clone();
    let fid_os_hov = fid.clone();
    let fid_os_drop = fid.clone();
    let folder_name = folder.name.clone();

    let mut folder_btn = row()
        .key(format!("{key_prefix}-{fid}"))
        .role("button")
        .label(format!("Folder {folder_name}"))
        .focusable(true)
        .cursor(Cursor::Pointer)
        .grow(1.0)
        .min_w(0.0)
        .pl(indent)
        .pr(6.0)
        .py(4.0)
        .radius(radius::SM)
        .items_center()
        .justify_between()
        .gap(6.0)
        .fill(if is_drop_into {
            accent.alpha(0.22)
        } else if is_focused {
            t.hover
        } else {
            t.card.alpha(0.35)
        })
        .hover_fill(if is_drop_into {
            accent.alpha(0.26)
        } else {
            t.hover
        })
        .border(
            1.0,
            if is_drop_into || is_focused {
                accent
            } else {
                t.card_border
            },
        )
        .drag_payload(LigmaDragItem::Folder {
            section,
            folder_id: fid.clone(),
        })
        .drag_preview_label(format!("Folder: {folder_name}"))
        .on_payload_drag_end(|s: &mut State, _outcome, _tx: &mut Tx| {
            s.drag_hover_target = None;
        })
        .accepts_payload(move |s: &State, payload| {
            payload
                .downcast_ref::<LigmaDragItem>()
                .is_some_and(|d| s.can_drop_in_section_folder(section, d, Some(fid_acc.as_str())))
        })
        .on_payload_hover(move |s: &mut State, hover, _tx: &mut Tx| {
            if hover.phase() == PayloadHoverPhase::Leave {
                let matches_cur = match &s.drag_hover_target {
                    Some(DragHoverTarget::AssetFolder { folder_id, .. }) => {
                        is_assets && folder_id == &fid_hov
                    }
                    Some(DragHoverTarget::OutputFolder { folder_id, .. }) => {
                        !is_assets && folder_id == &fid_hov
                    }
                    _ => false,
                };
                if matches_cur {
                    s.drag_hover_target = None;
                }
            } else {
                let pos = folder_drop_position(hover.point());
                s.drag_hover_target = Some(if is_assets {
                    DragHoverTarget::AssetFolder {
                        folder_id: fid_hov.clone(),
                        pos,
                    }
                } else {
                    DragHoverTarget::OutputFolder {
                        folder_id: fid_hov.clone(),
                        pos,
                    }
                });
            }
        })
        .on_payload_drop_as(
            move |s: &mut State, dragged: &LigmaDragItem, pt, _tx: &mut Tx| {
                let pos = folder_drop_position(Some(pt));
                match pos {
                    DropPosition::Into => {
                        s.move_dragged_entry_into_folder(section, dragged, Some(fid_drop.as_str()));
                    }
                    DropPosition::Before => {
                        s.move_dragged_entry_relative(
                            section,
                            dragged,
                            OrganizedEntry::Folder {
                                id: fid_drop.clone(),
                            },
                            false,
                        );
                    }
                    DropPosition::After => {
                        s.move_dragged_entry_relative(
                            section,
                            dragged,
                            OrganizedEntry::Folder {
                                id: fid_drop.clone(),
                            },
                            true,
                        );
                    }
                }
            },
        )
        .on_press(move |s: &mut State| {
            s.context_menu = None;
            s.open_dropdown = None;
            s.cancel_active_rename();
            s.tree_nav_focus = Some(if is_assets {
                TreeNavNode::AssetFolder(fid_sel.clone())
            } else {
                TreeNavNode::OutputFolder(fid_sel.clone())
            });
        })
        .on_double_press(move |s: &mut State, tx: &mut Tx| {
            s.begin_rename_folder_tx(section, fid_dbl.clone(), tx);
        })
        .on_secondary_press(move |s: &mut State, pos: PointerPress, _tx: &mut Tx| {
            s.cancel_active_rename();
            s.open_dropdown = None;
            s.context_menu = Some(ContextMenuState {
                target: ContextMenuTarget::Folder {
                    section,
                    folder_id: fid_ctx.clone(),
                },
                x: pos.x,
                y: pos.y,
            });
        })
        .child(
            row()
                .grow(1.0)
                .min_w(0.0)
                .items_center()
                .gap(5.0)
                .child(
                    el().key(format!("{key_prefix}-toggle-{fid}"))
                        .role("button")
                        .label(format!("Toggle folder {folder_name}"))
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .size(16.0, 16.0)
                        .radius(3.0)
                        .center()
                        .hover_fill(t.control_track)
                        .on_press(move |s: &mut State| {
                            s.toggle_folder_collapsed(section, &fid_toggle);
                        })
                        .child(
                            text(chevron)
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary),
                        ),
                )
                .child(
                    icon(&ICON_FOLDER, 13.0).color(if is_drop_into || is_focused {
                        accent
                    } else {
                        t.text_secondary
                    }),
                )
                .child(
                    text(folder_name.clone())
                        .shrink()
                        .min_w(0.0)
                        .font(type_::LABEL)
                        .color(t.text)
                        .truncate(),
                ),
        )
        .child(
            text(meta_text)
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary),
        );

    if is_assets {
        folder_btn = folder_btn
            .on_drop_hover(move |s: &mut State, hovered: bool, _tx: &mut Tx| {
                let target = DragHoverTarget::AssetFolder {
                    folder_id: fid_os_hov.clone(),
                    pos: DropPosition::Into,
                };
                if hovered {
                    s.drag_hover_target = Some(target);
                } else if s.drag_hover_target.as_ref() == Some(&target) {
                    s.drag_hover_target = None;
                }
            })
            .on_drop_files(move |s: &mut State, files: &[PathBuf], _tx: &mut Tx| {
                s.drag_hover_target = None;
                if !files.is_empty() {
                    s.spawn_import_assets_to_folder(Some(fid_os_drop.clone()), files.to_vec());
                }
            });
    }

    let folder_tip = if is_assets {
        "Click chevron to collapse/expand · Double-click to rename · Drag items or OS files onto folder to organize · Shift+Up/Down to reorder · Right-click for subfolder/actions"
    } else {
        "Click chevron to collapse/expand · Double-click to rename · Drag outputs or folders onto folder to organize · Shift+Up/Down to reorder · Right-click for subfolder/actions"
    };

    let full_row = row()
        .w_full()
        .items_center()
        .gap(4.0)
        .child(tip(folder_btn, tips, folder_tip).grow(1.0).min_w(0.0))
        .child(tip(
            el().key(format!("{key_prefix}-del-{fid}"))
                .role("button")
                .label(format!("Delete folder {folder_name}"))
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(5.0)
                .py(2.0)
                .radius(4.0)
                .fill(t.control_track)
                .hover_fill(danger.alpha(0.24))
                .on_press(move |s: &mut State| {
                    s.request_delete_folder(section, fid_del.clone());
                })
                .child(text("x").font(type_::MONO_CAPTION).color(t.text_secondary)),
            tips,
            "Delete this folder (non-empty folders ask whether to keep items or delete contents)",
        ));

    with_drop_indicator(
        format!("{key_prefix}-row-{fid}"),
        full_row,
        hover_pos,
        accent,
    )
}

#[allow(clippy::too_many_arguments)]
fn render_assets_tree_nodes(
    mut container: El,
    s: &State,
    proj: &project::Project,
    eff: &BTreeMap<String, Vec<OrganizedEntry>>,
    container_key: &str,
    depth: usize,
    tips: bool,
    t: Theme,
    accent: Color,
    danger: Color,
) -> El {
    let Some(entries) = eff.get(container_key) else {
        return container;
    };
    let item_indent = 8.0 + (depth.min(6) as f32) * 14.0;
    for entry in entries {
        match entry {
            OrganizedEntry::Folder { id } => {
                let Some(folder) = proj.assets_tree.folder(id) else {
                    continue;
                };
                let (cnt, bytes) = folder_recursive_stats(eff, id, &|k| {
                    s.project_files.file_sizes.get(k).copied().unwrap_or(0)
                });
                container = container.child(build_folder_row(
                    s,
                    TreeSectionKind::Assets,
                    folder,
                    depth,
                    cnt,
                    bytes,
                    tips,
                    t,
                    accent,
                    danger,
                ));
                if !folder.collapsed {
                    container = render_assets_tree_nodes(
                        container,
                        s,
                        proj,
                        eff,
                        id,
                        depth + 1,
                        tips,
                        t,
                        accent,
                        danger,
                    );
                }
            }
            OrganizedEntry::Item { key: rel } => {
                let is_renaming = matches!(
                    &s.active_rename,
                    Some(ActiveRenameTarget::Asset {
                        rel_path,
                        from_preview: false,
                    }) if rel_path == rel
                );
                if is_renaming {
                    let rel_blur = rel.clone();
                    container = container.child(
                        row()
                            .key(format!("tree-asset-rename-{rel}"))
                            .w_full()
                            .items_center()
                            .gap(4.0)
                            .pl(item_indent)
                            .pr(4.0)
                            .py(3.0)
                            .radius(radius::SM)
                            .fill(t.card)
                            .border(1.0, accent)
                            .preserve_focus_on_press(true)
                            .on_focus_within_change(
                                move |s: &mut State, within: bool, _tx: &mut Tx| {
                                    if !within
                                        && matches!(
                                            &s.active_rename,
                                            Some(ActiveRenameTarget::Asset {
                                                rel_path,
                                                from_preview: false,
                                            }) if rel_path == &rel_blur
                                        )
                                    {
                                        s.cancel_active_rename();
                                    }
                                },
                            )
                            .child(
                                text_input(&s.rename_edit, type_::MONO_CAPTION)
                                    .key(format!("tree-asset-rename-input-{rel}"))
                                    .label("Rename asset")
                                    .single_line()
                                    .autofocus()
                                    .grow(1.0)
                                    .min_w(60.0)
                                    .px(6.0)
                                    .py(2.0)
                                    .radius(4.0)
                                    .fill(t.bg)
                                    .border(1.0, t.card_border)
                                    .color(t.text)
                                    .on_edit(|s: &mut State| &mut s.rename_edit)
                                    .on_input_key(|s: &mut State, ev: &KeyEvent, tx: &mut Tx| {
                                        s.handle_rename_input_key(ev, tx)
                                    })
                                    .on_submit(|s: &mut State, _tx: &mut Tx| {
                                        s.commit_active_rename()
                                    }),
                            )
                            .child(
                                el().key(format!("tree-asset-rename-ok-{rel}"))
                                    .role("button")
                                    .label("Save asset name")
                                    .focusable(true)
                                    .cursor(Cursor::Pointer)
                                    .px(5.0)
                                    .py(2.0)
                                    .radius(4.0)
                                    .fill(accent)
                                    .on_press(|s: &mut State| s.commit_active_rename())
                                    .child(text("OK").font(type_::MONO_CAPTION).color(t.knob)),
                            )
                            .child(
                                el().key(format!("tree-asset-rename-cancel-{rel}"))
                                    .role("button")
                                    .label("Cancel rename")
                                    .focusable(true)
                                    .cursor(Cursor::Pointer)
                                    .px(5.0)
                                    .py(2.0)
                                    .radius(4.0)
                                    .fill(t.control_track)
                                    .on_press(|s: &mut State| s.cancel_active_rename())
                                    .child(
                                        text("x").font(type_::MONO_CAPTION).color(t.text_secondary),
                                    ),
                            ),
                    );
                    continue;
                }

                let rel_prev = rel.clone();
                let rel_dbl = rel.clone();
                let rel_drag = rel.clone();
                let rel_ctx = rel.clone();
                let rel_del = rel.clone();
                let rel_hov = rel.clone();
                let rel_drop = rel.clone();
                let disp_name = proj.asset_display_name(rel);
                let meta = s
                    .project_files
                    .file_sizes
                    .get(rel)
                    .map(|&b| cache::format_bytes(b));
                let hover_pos = match &s.drag_hover_target {
                    Some(DragHoverTarget::AssetRow { rel_path, pos }) if rel_path == rel => {
                        Some(*pos)
                    }
                    _ => None,
                };
                let asset_tip = format!(
                    "File: {rel} · Click to preview · Double-click to rename · Drag onto a work item to attach or within Assets to reorder/folder · Shift+Up/Down to reorder"
                );
                let row_el = row()
                    .w_full()
                    .items_center()
                    .gap(4.0)
                    .child(
                        tip(
                            tree_row_owned(
                                format!("tree-asset-{rel}"),
                                disp_name.clone(),
                                meta,
                                s.is_tree_leaf_selected(
                                    &TreeNavNode::AssetFile(rel.clone()),
                                    &TreeSelection::AssetFile(rel.clone()),
                                ),
                                item_indent,
                                t,
                                accent,
                                move |s: &mut State| {
                                    s.select_tree_node_with_nav(
                                        TreeSelection::AssetFile(rel_prev.clone()),
                                        TreeNavNode::AssetFile(rel_prev.clone()),
                                    );
                                },
                            )
                            .grow(1.0)
                            .min_w(0.0)
                            .on_double_press(move |s: &mut State, tx: &mut Tx| {
                                s.begin_rename_asset_tx(rel_dbl.clone(), false, tx);
                            })
                            .drag_payload(LigmaDragItem::Asset { rel_path: rel_drag })
                            .drag_preview_label(format!("Asset: {disp_name}"))
                            .on_payload_drag_end(|s: &mut State, _outcome, _tx: &mut Tx| {
                                s.drag_hover_target = None;
                            })
                            .accepts_payload(|s: &State, payload| {
                                payload.downcast_ref::<LigmaDragItem>().is_some_and(|d| {
                                    s.dragged_entry_for_section(TreeSectionKind::Assets, d)
                                        .is_some()
                                })
                            })
                            .on_payload_hover(move |s: &mut State, hover, _tx: &mut Tx| {
                                if hover.phase() == PayloadHoverPhase::Leave {
                                    if matches!(
                                        &s.drag_hover_target,
                                        Some(DragHoverTarget::AssetRow { rel_path, .. })
                                            if rel_path == &rel_hov
                                    ) {
                                        s.drag_hover_target = None;
                                    }
                                } else {
                                    s.drag_hover_target = Some(DragHoverTarget::AssetRow {
                                        rel_path: rel_hov.clone(),
                                        pos: item_drop_position(hover.point()),
                                    });
                                }
                            })
                            .on_payload_drop_as(
                                move |s: &mut State, dragged: &LigmaDragItem, pt, _tx: &mut Tx| {
                                    let after =
                                        item_drop_position(Some(pt)) == DropPosition::After;
                                    s.move_dragged_entry_relative(
                                        TreeSectionKind::Assets,
                                        dragged,
                                        OrganizedEntry::Item {
                                            key: rel_drop.clone(),
                                        },
                                        after,
                                    );
                                },
                            )
                            .on_secondary_press(
                                move |s: &mut State, pos: PointerPress, _tx: &mut Tx| {
                                    s.cancel_active_rename();
                                    s.open_dropdown = None;
                                    s.context_menu = Some(ContextMenuState {
                                        target: ContextMenuTarget::Asset {
                                            rel_path: rel_ctx.clone(),
                                            from_preview: false,
                                        },
                                        x: pos.x,
                                        y: pos.y,
                                    });
                                },
                            ),
                            tips,
                            asset_tip,
                        )
                        .grow(1.0)
                        .min_w(0.0),
                    )
                    .child(tip(
                        el().key(format!("tree-asset-del-{rel}"))
                            .role("button")
                            .label(format!("Delete asset copy {disp_name}"))
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .px(5.0)
                            .py(2.0)
                            .radius(4.0)
                            .fill(t.control_track)
                            .hover_fill(danger.alpha(0.24))
                            .on_press(move |s: &mut State| {
                                s.request_delete_asset(rel_del.clone());
                            })
                            .child(text("x").font(type_::MONO_CAPTION).color(t.text_secondary)),
                        tips,
                        "Remove this imported asset copy from the project and delete it from assets/ (does not delete your original source file)",
                    ));
                container = container.child(with_drop_indicator(
                    format!("tree-asset-row-{rel}"),
                    row_el,
                    hover_pos,
                    accent,
                ));
            }
        }
    }
    container
}

#[allow(clippy::too_many_arguments)]
fn render_outputs_tree_nodes(
    mut container: El,
    s: &State,
    proj: &project::Project,
    eff: &BTreeMap<String, Vec<OrganizedEntry>>,
    output_map: &crate::app::OutputCatalogMap,
    container_key: &str,
    depth: usize,
    tips: bool,
    t: Theme,
    accent: Color,
    danger: Color,
) -> El {
    let Some(entries) = eff.get(container_key) else {
        return container;
    };
    let item_indent = 8.0 + (depth.min(6) as f32) * 14.0;
    for entry in entries {
        match entry {
            OrganizedEntry::Folder { id } => {
                let Some(folder) = proj.outputs_tree.folder(id) else {
                    continue;
                };
                let (cnt, bytes) = folder_recursive_stats(eff, id, &|k| {
                    output_map.get(k).and_then(|(_, _, _, sz)| *sz).unwrap_or(0)
                });
                container = container.child(build_folder_row(
                    s,
                    TreeSectionKind::Outputs,
                    folder,
                    depth,
                    cnt,
                    bytes,
                    tips,
                    t,
                    accent,
                    danger,
                ));
                if !folder.collapsed {
                    container = render_outputs_tree_nodes(
                        container,
                        s,
                        proj,
                        eff,
                        output_map,
                        id,
                        depth + 1,
                        tips,
                        t,
                        accent,
                        danger,
                    );
                }
            }
            OrganizedEntry::Item { key: out_key } => {
                let Some((rel, disp_label, rec_id, sz)) = output_map.get(out_key) else {
                    continue;
                };
                let is_renaming_out = matches!(
                    &s.active_rename,
                    Some(ActiveRenameTarget::Output {
                        rel_path,
                        source: RenameOutputSource::OutputsList,
                        ..
                    }) if rel_path == rel
                );
                if is_renaming_out {
                    let rel_blur = rel.clone();
                    container = container.child(
                        row()
                            .key(format!("tree-output-rename-{out_key}"))
                            .w_full()
                            .items_center()
                            .gap(4.0)
                            .pl(item_indent)
                            .pr(4.0)
                            .py(3.0)
                            .radius(radius::SM)
                            .fill(t.card)
                            .border(1.0, accent)
                            .preserve_focus_on_press(true)
                            .on_focus_within_change(
                                move |s: &mut State, within: bool, _tx: &mut Tx| {
                                    if !within
                                        && matches!(
                                            &s.active_rename,
                                            Some(ActiveRenameTarget::Output {
                                                rel_path,
                                                source: RenameOutputSource::OutputsList,
                                                ..
                                            }) if rel_path == &rel_blur
                                        )
                                    {
                                        s.cancel_active_rename();
                                    }
                                },
                            )
                            .child(
                                text_input(&s.rename_edit, type_::MONO_CAPTION)
                                    .key(format!("tree-output-rename-input-{out_key}"))
                                    .label("Rename output")
                                    .single_line()
                                    .autofocus()
                                    .grow(1.0)
                                    .min_w(60.0)
                                    .px(6.0)
                                    .py(2.0)
                                    .radius(4.0)
                                    .fill(t.bg)
                                    .border(1.0, t.card_border)
                                    .color(t.text)
                                    .on_edit(|s: &mut State| &mut s.rename_edit)
                                    .on_input_key(|s: &mut State, ev: &KeyEvent, tx: &mut Tx| {
                                        s.handle_rename_input_key(ev, tx)
                                    })
                                    .on_submit(|s: &mut State, _tx: &mut Tx| {
                                        s.commit_active_rename()
                                    }),
                            )
                            .child(
                                el().key(format!("tree-output-rename-ok-{out_key}"))
                                    .role("button")
                                    .label("Save output name")
                                    .focusable(true)
                                    .cursor(Cursor::Pointer)
                                    .px(5.0)
                                    .py(2.0)
                                    .radius(4.0)
                                    .fill(accent)
                                    .on_press(|s: &mut State| s.commit_active_rename())
                                    .child(text("OK").font(type_::MONO_CAPTION).color(t.knob)),
                            )
                            .child(
                                el().key(format!("tree-output-rename-cancel-{out_key}"))
                                    .role("button")
                                    .label("Cancel rename")
                                    .focusable(true)
                                    .cursor(Cursor::Pointer)
                                    .px(5.0)
                                    .py(2.0)
                                    .radius(4.0)
                                    .fill(t.control_track)
                                    .on_press(|s: &mut State| s.cancel_active_rename())
                                    .child(
                                        text("x").font(type_::MONO_CAPTION).color(t.text_secondary),
                                    ),
                            ),
                    );
                    continue;
                }

                let rel_sel = rel.clone();
                let rel_ctx = rel.clone();
                let rel_dbl = rel.clone();
                let rec_ctx = rec_id.clone();
                let key_hov = out_key.clone();
                let key_drop = out_key.clone();
                let meta = sz.filter(|&b| b > 0).map(cache::format_bytes);
                let tip_str = if let Some(oid) = rec_id.as_deref()
                    && let Some(rec) = proj.output_record_by_id(oid)
                {
                    format!(
                        "Generated by: {} · Seed: {} · File: {rel}\nClick to preview · Double-click to rename · Drag onto a work item to attach or within Outputs to reorder/folder · Shift+Up/Down to reorder",
                        rec.work_item_name, rec.work_item_snapshot.tuning.seed
                    )
                } else {
                    format!(
                        "File: {rel}\nClick to preview · Double-click to rename · Drag onto a work item to attach or within Outputs to reorder/folder · Shift+Up/Down to reorder"
                    )
                };
                let hover_pos = match &s.drag_hover_target {
                    Some(DragHoverTarget::OutputRow { key, pos }) if key == out_key => Some(*pos),
                    _ => None,
                };
                let rel_del = rel.clone();
                let rec_del = rec_id.clone();
                let rec_restore = rec_id.clone();
                let mut out_row = row().w_full().items_center().gap(4.0).child(
                    tip(
                        tree_row_owned(
                            format!("tree-output-{out_key}"),
                            disp_label.clone(),
                            meta,
                            s.is_tree_leaf_selected(
                                &TreeNavNode::OutputFile(rel.clone()),
                                &TreeSelection::OutputFile(rel.clone()),
                            ),
                            item_indent,
                            t,
                            accent,
                            move |s: &mut State| {
                                s.select_tree_node_with_nav(
                                    TreeSelection::OutputFile(rel_sel.clone()),
                                    TreeNavNode::OutputFile(rel_sel.clone()),
                                );
                            },
                        )
                        .grow(1.0)
                        .min_w(0.0)
                        .on_double_press(move |s: &mut State, tx: &mut Tx| {
                            s.begin_rename_output_from_tx(
                                rel_dbl.clone(),
                                RenameOutputSource::OutputsList,
                                tx,
                            );
                        })
                        .drag_payload(LigmaDragItem::Output {
                            output_id: rec_id.clone(),
                            rel_path: rel_ctx.clone(),
                        })
                        .drag_preview_label(format!("Output: {disp_label}"))
                        .on_payload_drag_end(|s: &mut State, _outcome, _tx: &mut Tx| {
                            s.drag_hover_target = None;
                        })
                        .accepts_payload(|s: &State, payload| {
                            payload.downcast_ref::<LigmaDragItem>().is_some_and(|d| {
                                s.dragged_entry_for_section(TreeSectionKind::Outputs, d)
                                    .is_some()
                            })
                        })
                        .on_payload_hover(move |s: &mut State, hover, _tx: &mut Tx| {
                            if hover.phase() == PayloadHoverPhase::Leave {
                                if matches!(
                                    &s.drag_hover_target,
                                    Some(DragHoverTarget::OutputRow { key, .. })
                                        if key == &key_hov
                                ) {
                                    s.drag_hover_target = None;
                                }
                            } else {
                                s.drag_hover_target = Some(DragHoverTarget::OutputRow {
                                    key: key_hov.clone(),
                                    pos: item_drop_position(hover.point()),
                                });
                            }
                        })
                        .on_payload_drop_as(
                            move |s: &mut State, dragged: &LigmaDragItem, pt, _tx: &mut Tx| {
                                let after = item_drop_position(Some(pt)) == DropPosition::After;
                                s.move_dragged_entry_relative(
                                    TreeSectionKind::Outputs,
                                    dragged,
                                    OrganizedEntry::Item {
                                        key: key_drop.clone(),
                                    },
                                    after,
                                );
                            },
                        )
                        .on_secondary_press(
                            move |s: &mut State, pos: PointerPress, _tx: &mut Tx| {
                                s.cancel_active_rename();
                                s.open_dropdown = None;
                                s.context_menu = Some(ContextMenuState {
                                    target: ContextMenuTarget::Output {
                                        rel_path: rel_ctx.clone(),
                                        output_record_id: rec_ctx.clone(),
                                        source: RenameOutputSource::OutputsList,
                                    },
                                    x: pos.x,
                                    y: pos.y,
                                });
                            },
                        ),
                        tips,
                        tip_str,
                    )
                    .grow(1.0)
                    .min_w(0.0),
                );
                if let Some(rec_id_restore) = rec_restore {
                    out_row = out_row.child(tip(
                        el().key(format!("tree-output-restore-{out_key}"))
                            .role("button")
                            .label(format!("Restore work item from {disp_label}"))
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .px(5.0)
                            .py(2.0)
                            .radius(4.0)
                            .fill(t.control_track)
                            .hover_fill(accent.alpha(0.22))
                            .on_press(move |s: &mut State| {
                                s.restore_work_item_from_output(rec_id_restore.clone());
                            })
                            .child(text("Restore").font(type_::MONO_CAPTION).color(accent)),
                        tips,
                        "Restore the work item (or full upstream chain) snapshot that generated this output",
                    ));
                }
                out_row = out_row.child(tip(
                    el().key(format!("tree-output-del-{out_key}"))
                        .role("button")
                        .label(format!("Delete output {disp_label}"))
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(5.0)
                        .py(2.0)
                        .radius(4.0)
                        .fill(t.control_track)
                        .hover_fill(danger.alpha(0.24))
                        .on_press(move |s: &mut State| {
                            s.request_delete_output(rel_del.clone(), rec_del.clone());
                        })
                        .child(text("x").font(type_::MONO_CAPTION).color(t.text_secondary)),
                    tips,
                    "Permanently delete this generated output from disk and Outputs history",
                ));
                container = container.child(with_drop_indicator(
                    format!("tree-output-row-{out_key}"),
                    out_row,
                    hover_pos,
                    accent,
                ));
            }
        }
    }
    container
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
    let current_display = if has_selection {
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
