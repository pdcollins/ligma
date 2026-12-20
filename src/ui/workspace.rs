//! Workspace panel: toolbar, unified Working Queue bar, split project tree,
//! Simple/Advanced System Config & Tuning forms, and multi-line text editor.

use std::path::{Path, PathBuf};

use rune::tok::{self, Theme, motion, radius, type_};
use rune::{
    Color, Cursor, Drag, El, PayloadHoverPhase, Phase, PointerPress, ScrollSpec, TextEdit, Tx, col,
    el, hairline, icon, row, text, text_input,
};

use crate::hf::cache::{self, ModelCategory};
use crate::icons::{ICON_LANDSCAPE, ICON_PORTRAIT, ICON_REFRESH, ICON_SQUARE};
use crate::project::{
    self, AudioMixMode, DTypeMode, DeviceMode, ModelAdapter, OffloadMode, PromptFormat,
    QuantizationMode, WorkInput, WorkItem, WorkItemKind,
};
use crate::queue::WorkItemRunState;
use crate::ui::widgets::{
    compact_button, mode_segmented_toggle, panel_header_with_meta, primary_button,
    secondary_button_tx, section_header_with_help, simple_dropdown, simple_field_row,
    simple_slider_row, simple_toggle_row, tip, tree_row, tree_row_owned,
};
use crate::workspace::{self, AspectPreset, ConfigEditMode, SizePreset, TreeSelection};
use crate::{
    ContextMenuState, ContextMenuTarget, LigmaDragItem, MAX_SPLIT_FRAC, MIN_SPLIT_FRAC,
    RemoteServerState, RenameOutputSource, State,
};

pub(crate) fn workspace_panel_view(s: &State, t: Theme, accent: Color) -> El {
    let tree_pane = workspace_tree_view(s, t, accent);
    let editor_pane = workspace_editor_view(s, t, accent);

    let workspace_size_label = s
        .active_project
        .as_ref()
        .map(|_| cache::format_bytes(s.project_files.project_total_bytes));

    col()
        .key("workspace-panel")
        .grow(s.workspace_split_frac)
        .h_full()
        .min_w(160.0)
        .min_h(0.0)
        .fill(t.bg)
        .on_layout_tx(|s: &mut State, rect: [f32; 4], tx: &mut Tx| {
            tx.live_only();
            if rect[3] > 1.0 {
                s.workspace_panel_h = rect[3];
            }
        })
        .child(panel_header_with_meta("Workspace", workspace_size_label, t))
        .child(hairline(t.separator))
        .child(
            col()
                .key("workspace-vertical-split")
                .grow(1.0)
                .w_full()
                .min_h(0.0)
                .child(tree_pane)
                .child(workspace_horizontal_handle(t, accent))
                .child(editor_pane),
        )
}

fn workspace_horizontal_handle(t: Theme, accent: Color) -> El {
    el().key("workspace-horizontal-handle")
        .label("Resize project tree and text editor")
        .w_full()
        .h(5.0)
        .center()
        .cursor(Cursor::ResizeRow)
        .fill(t.bg.alpha(0.0))
        .hover_fill(accent.alpha(0.28))
        .press_fill(accent.alpha(0.45))
        .on_drag(
            |s: &mut State, drag: &mut Drag, _tx: &mut Tx| match drag.phase {
                Phase::Down => drag.data = s.workspace_editor_split_frac,
                Phase::Move | Phase::Up => {
                    let denom = (s.workspace_panel_h - 68.0).max(200.0);
                    s.workspace_editor_split_frac =
                        (drag.data + drag.dy / denom).clamp(MIN_SPLIT_FRAC, MAX_SPLIT_FRAC);
                }
            },
        )
        .child(hairline(t.separator))
}

fn workspace_tree_view(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let mut tree = col()
        .key("workspace-tree")
        .grow(s.workspace_editor_split_frac)
        .w_full()
        .min_h(110.0)
        .scroll(ScrollSpec::default())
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

    let sys_selected = s.tree_selection == TreeSelection::SystemConfig;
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
                Some("project.json"),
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
                        .hover_fill(t.hover)
                        .on_press(|s: &mut State| s.work_items_collapsed = !s.work_items_collapsed)
                        .child(
                            text(format!(
                                "{wi_chevron} WORK ITEMS ({})",
                                handle.project.work_items.len()
                            ))
                            .font(type_::SECTION)
                            .color(t.text_secondary),
                        ),
                    tips,
                    "Expand or collapse the Work Items section",
                ))
                .child(
                    text(cache::format_bytes(work_items_bytes))
                        .key("tree-work-items-size")
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary),
                ),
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
                        item.output_path = out_path;
                        s.work_items_collapsed = false;
                        s.add_work_item(item);
                    }),
                    tips,
                    "Add a new video generation work item (Wan 2.2/2.1, LTX-2/LTX-Video, HunyuanVideo, CogVideoX)",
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
                text("Use + Image, + Video, or + Concat above to add a work item.")
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary)
                    .wrap(),
            );
        } else {
            let danger = tok::accent(2, s.config.dark_mode);
            let ok_color = tok::accent(4, s.config.dark_mode);

            for (idx, item) in handle.project.work_items.iter().enumerate() {
                let expanded = s.expanded_items.contains(&item.id);
                let is_renaming = s.renaming_work_item_id.as_deref() == Some(item.id.as_str());
                let run_state = s.work_item_states.get(&item.id);
                let has_report = s.work_item_reports.contains_key(&item.id);
                let status_tag = run_state
                    .map(WorkItemRunState::short_label)
                    .unwrap_or_default();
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
                let item_id_report = item.id.clone();
                let item_id_drop_in = item.id.clone();
                let item_id_drop_os = item.id.clone();
                let drop_key = format!("wi-drop-{}", item.id);
                let drop_key_p = drop_key.clone();
                let drop_key_f = drop_key.clone();
                let is_drop_hovered = s.drag_hover_target.as_deref() == Some(drop_key.as_str());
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
                    } else if s.tree_selection.work_item_id() == Some(item.id.as_str()) {
                        t.hover
                    } else {
                        t.card
                    })
                    .border(
                        1.0,
                        if is_drop_hovered {
                            accent
                        } else {
                            t.card_border
                        },
                    )
                    .drag_payload(LigmaDragItem::WorkItem {
                        work_item_id: item.id.clone(),
                    })
                    .drag_preview_label(format!("Chain: {}", item.name))
                    .on_payload_hover(move |s: &mut State, hover, _tx: &mut Tx| {
                        if hover.phase() == PayloadHoverPhase::Leave {
                            if s.drag_hover_target.as_deref() == Some(drop_key_p.as_str()) {
                                s.drag_hover_target = None;
                            }
                        } else {
                            s.drag_hover_target = Some(drop_key_p.clone());
                        }
                    })
                    .on_payload_drop_as(
                        move |s: &mut State, dragged: &LigmaDragItem, _pt, _tx: &mut Tx| {
                            s.attach_dropped_item_to_work_item(&item_id_drop_in, dragged);
                        },
                    )
                    .on_drop_hover(move |s: &mut State, hovered: bool, _tx: &mut Tx| {
                        if hovered {
                            s.drag_hover_target = Some(drop_key_f.clone());
                        } else if s.drag_hover_target.as_deref() == Some(drop_key_f.as_str()) {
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
                    row()
                        .grow(1.0)
                        .min_w(0.0)
                        .items_center()
                        .gap(4.0)
                        .child(
                            text_input(&s.rename_edit, type_::LABEL)
                                .key(format!("tree-wi-rename-input-{idx}"))
                                .label("Rename work item")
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
                            .on_double_press(move |s: &mut State| {
                                s.begin_rename_work_item(item_id_rename.clone());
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

                actions = actions.child(tip(
                    el().key(format!("wi-toggle-queue-{idx}"))
                        .role("button")
                        .label(format!("Toggle queue for {}", item.name))
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(6.0)
                        .py(2.0)
                        .radius(4.0)
                        .fill(if item.queued { accent } else { t.control_track })
                        .hover_fill(if item.queued {
                            accent.mix(Color::WHITE, 0.14)
                        } else {
                            t.hover
                        })
                        .on_press(move |s: &mut State| s.toggle_work_item_queued(idx))
                        .child(text("Q").font(type_::MONO_CAPTION).color(if item.queued {
                            t.knob
                        } else {
                            t.text_secondary
                        })),
                    tips,
                    if item.queued {
                        "Queued for batch run — click to exclude"
                    } else {
                        "Not queued — click to include in batch run"
                    },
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
                    let inputs_meta =
                        format!("{} in · {}", item.inputs.len(), item.adapter.label());

                    if caps.uses_prompt {
                        let id_exp_neg = item.id.clone();
                        // 1. User-authored Prompt first (#26)
                        wi_section = wi_section.child(tip(
                        tree_row_owned(
                            format!("tree-wi-{idx}-prompt"),
                            "Prompt".to_owned(),
                            None,
                            s.tree_selection == TreeSelection::WorkItemPrompt(item.id.clone()),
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

                        // 2. User-authored Negative Prompt (when model supports negative prompts) (#5)
                        if caps.uses_negative_prompt {
                            wi_section = wi_section.child(tip(
                                tree_row_owned(
                                    format!("tree-wi-{idx}-neg"),
                                    "Negative Prompt".to_owned(),
                                    None,
                                    s.tree_selection
                                        == TreeSelection::WorkItemNegative(item.id.clone()),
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

                        // 2b. Per-work-item Expand & Autotune toggle directly beneath Prompt / Negative Prompt (#1, #5)
                        let id_exp_toggle = item.id.clone();
                        let adapter_label = item.adapter.label();
                        let toggle_on = llm_on && item.expand_prompt;
                        let exp_toggle_tip = if llm_on {
                            format!(
                                "Expand & autotune this work item's prompt (including reference descriptions) specifically for {adapter_label} using Local LLM before generation."
                            )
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
                            exp_switch = exp_switch.on_press(move |s: &mut State| {
                                s.mutate_work_item_autosave(&id_exp_toggle, |wi| {
                                    wi.expand_prompt = !wi.expand_prompt;
                                });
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
                                .opacity(if llm_on { 1.0 } else { 0.48 })
                                .aria_disabled(!llm_on)
                                .child(
                                    text(format!("Prompt Expansion ({adapter_label})"))
                                        .font(type_::MONO_CAPTION)
                                        .color(if toggle_on { t.text } else { t.text_secondary }),
                                )
                                .child(exp_switch),
                            tips,
                            exp_toggle_tip,
                        ));

                        // 3. Expanded Prompt (always shown; disabled/greyed when Local LLM is off or expansion disabled) (#26)
                        let exp_active = llm_on && item.expand_prompt;
                        let exp_meta = if item.expanded_prompt.is_some() {
                            Some("LLM".to_owned())
                        } else if exp_active {
                            Some("pending".to_owned())
                        } else {
                            Some("disabled".to_owned())
                        };
                        let exp_tip = if !llm_on {
                            "Expanded Prompt (disabled): Enable Local LLM above or in System Config to autotune prompts for this model."
                        } else if !item.expand_prompt {
                            "Expanded Prompt (disabled): Enable 'Expand / Autotune Prompt' in this work item's Tuning panel to generate an expanded prompt."
                        } else {
                            "Prompt autotuned by the local LLM for this model at run time; saved separately so your original prompt is never overwritten."
                        };
                        let exp_row = if exp_active || item.expanded_prompt.is_some() {
                            tree_row_owned(
                                format!("tree-wi-{idx}-expanded"),
                                "Expanded Prompt".to_owned(),
                                exp_meta,
                                s.tree_selection
                                    == TreeSelection::WorkItemExpandedPrompt(item.id.clone()),
                                18.0,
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
                                18.0,
                                t,
                                t.text_secondary,
                                |_| {},
                            )
                            .opacity(0.48)
                            .aria_disabled(true)
                        };
                        wi_section = wi_section.child(tip(exp_row, tips, exp_tip));

                        // 4. Expanded Negative Prompt (always shown; disabled if model lacks negative prompt support or Local LLM/expansion off) (#26)
                        let exp_neg_active = caps.uses_negative_prompt
                            && llm_on
                            && item.expand_prompt
                            && item.expand_negative_prompt;
                        let exp_neg_meta = if !caps.uses_negative_prompt {
                            Some("n/a".to_owned())
                        } else if item.expanded_negative_prompt.is_some() {
                            Some("LLM".to_owned())
                        } else if exp_neg_active {
                            Some("pending".to_owned())
                        } else {
                            Some("disabled".to_owned())
                        };
                        let exp_neg_tip = if !caps.uses_negative_prompt {
                            "Expanded Negative Prompt (not supported): The selected model does not use negative prompts."
                        } else if !llm_on {
                            "Expanded Negative Prompt (disabled): Enable Local LLM to auto-generate negative prompts."
                        } else if !item.expand_prompt || !item.expand_negative_prompt {
                            "Expanded Negative Prompt (disabled): Enable 'Expand / Autotune Prompt' and 'Auto-generate Negative Prompt' in Tuning."
                        } else {
                            "Negative prompt auto-generated by the local LLM tailored to your positive prompt."
                        };
                        let exp_neg_row = if exp_neg_active
                            || (caps.uses_negative_prompt
                                && item.expanded_negative_prompt.is_some())
                        {
                            tree_row_owned(
                                format!("tree-wi-{idx}-expanded-neg"),
                                "Expanded Negative Prompt".to_owned(),
                                exp_neg_meta,
                                s.tree_selection
                                    == TreeSelection::WorkItemExpandedNegativePrompt(
                                        item.id.clone(),
                                    ),
                                18.0,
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
                                18.0,
                                t,
                                t.text_secondary,
                                |_| {},
                            )
                            .opacity(0.45)
                            .aria_disabled(true)
                        };
                        wi_section = wi_section.child(tip(exp_neg_row, tips, exp_neg_tip));
                    }

                    wi_section = wi_section.child(tip(
                    tree_row_owned(
                        format!("tree-wi-{idx}-config"),
                        "Tuning".to_owned(),
                        Some(inputs_meta),
                        s.tree_selection == TreeSelection::WorkItemConfig(item.id.clone()),
                        18.0,
                        t,
                        accent,
                        move |s: &mut State| {
                            s.select_tree_node(TreeSelection::WorkItemConfig(id_c.clone()));
                        },
                    ),
                    tips,
                    "Model selection, chained inputs, resolution, seed, steps, and model-specific tuning parameters",
                ));

                    // Reference images / inputs directly inside the work item dropdown (also a drop target).
                    let ref_drop_key = format!("wi-refs-drop-{}", item.id);
                    let ref_drop_key_p = ref_drop_key.clone();
                    let ref_drop_key_f = ref_drop_key.clone();
                    let ref_drop_id_p = item.id.clone();
                    let ref_drop_id_f = item.id.clone();
                    let ref_drop_hovered =
                        s.drag_hover_target.as_deref() == Some(ref_drop_key.as_str());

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
                        .on_payload_hover(move |s: &mut State, hover, _tx: &mut Tx| {
                            if hover.phase() == PayloadHoverPhase::Leave {
                                if s.drag_hover_target.as_deref() == Some(ref_drop_key_p.as_str()) {
                                    s.drag_hover_target = None;
                                }
                            } else {
                                s.drag_hover_target = Some(ref_drop_key_p.clone());
                            }
                        })
                        .on_payload_drop_as(
                            move |s: &mut State, dragged: &LigmaDragItem, _pt, _tx: &mut Tx| {
                                s.attach_dropped_item_to_work_item(&ref_drop_id_p, dragged);
                            },
                        )
                        .on_drop_hover(move |s: &mut State, hovered: bool, _tx: &mut Tx| {
                            if hovered {
                                s.drag_hover_target = Some(ref_drop_key_f.clone());
                            } else if s.drag_hover_target.as_deref() == Some(ref_drop_key_f.as_str()) {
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
                                let fname = Path::new(path)
                                    .file_name()
                                    .and_then(|n| n.to_str())
                                    .unwrap_or(path);
                                let sz = s
                                    .project_files
                                    .file_sizes
                                    .get(path)
                                    .map(|&b| {
                                        format!("{} · {}", role.label(), cache::format_bytes(b))
                                    })
                                    .unwrap_or_else(|| role.label().to_owned());
                                (
                                    fname.to_owned(),
                                    Some(sz),
                                    Some(path.clone()),
                                    "Click to preview reference image · Right-click to show in file browser or remove",
                                )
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
                        let selected_ref = s.tree_selection
                            == TreeSelection::WorkItemInput {
                                work_item_id: item.id.clone(),
                                input_idx: inp_idx,
                            };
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
                        let audio_eff_adapter = item.audio.effective_adapter();
                        let audio_caps = item.audio.capabilities();
                        let audio_on = item.audio.enabled;
                        let audio_chevron = if audio_expanded { "▾" } else { "▸" };
                        let audio_meta_text = if audio_on {
                            format!("on · {}", audio_eff_adapter.label())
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
                                "Using LTX-2 built-in synchronized audio — toggle on to replace or mix with a dedicated audio model"
                            } else {
                                "Enable post-video audio generation (Foley, SFX, ambience, music, or speech) and merge into final MP4"
                            },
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
                                .fill(if audio_expanded {
                                    t.card.alpha(0.75)
                                } else {
                                    t.bg.alpha(0.0)
                                })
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

                            // 1. Audio Prompt
                            wi_section = wi_section.child(tip(
                                tree_row_owned(
                                    format!("tree-wi-{idx}-audio-prompt"),
                                    "Prompt".to_owned(),
                                    None,
                                    s.tree_selection
                                        == TreeSelection::WorkItemAudioPrompt(item.id.clone()),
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
                            if audio_caps.uses_negative_prompt {
                                wi_section = wi_section.child(tip(
                                    tree_row_owned(
                                        format!("tree-wi-{idx}-audio-neg"),
                                        "Negative Prompt".to_owned(),
                                        None,
                                        s.tree_selection
                                            == TreeSelection::WorkItemAudioNegative(
                                                item.id.clone(),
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

                            // 2b. Audio Prompt Expansion toggle
                            let a_adapter_label = audio_eff_adapter.label();
                            let a_toggle_on = llm_on && item.audio.expand_prompt;
                            let a_exp_tip = if llm_on {
                                format!(
                                    "Expand & autotune this video's audio prompt for {a_adapter_label} using Local LLM (with parent video visual context)."
                                )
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
                                a_exp_switch = a_exp_switch.on_press(move |s: &mut State| {
                                    s.mutate_work_item_autosave(&id_a_exp_toggle, |wi| {
                                        wi.audio.expand_prompt = !wi.audio.expand_prompt;
                                    });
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
                                    .opacity(if llm_on { 1.0 } else { 0.48 })
                                    .aria_disabled(!llm_on)
                                    .child(
                                        text(format!("Prompt Expansion ({a_adapter_label})"))
                                            .font(type_::MONO_CAPTION)
                                            .color(if a_toggle_on {
                                                t.text
                                            } else {
                                                t.text_secondary
                                            }),
                                    )
                                    .child(a_exp_switch),
                                tips,
                                a_exp_tip,
                            ));

                            // 3. Audio Expanded Prompt
                            let a_exp_active = llm_on && item.audio.expand_prompt;
                            let a_exp_meta = if item.audio.expanded_prompt.is_some() {
                                Some("LLM".to_owned())
                            } else if a_exp_active {
                                Some("pending".to_owned())
                            } else {
                                Some("disabled".to_owned())
                            };
                            let a_exp_row = if a_exp_active || item.audio.expanded_prompt.is_some()
                            {
                                tree_row_owned(
                                    format!("tree-wi-{idx}-audio-expanded"),
                                    "Expanded Prompt".to_owned(),
                                    a_exp_meta,
                                    s.tree_selection
                                        == TreeSelection::WorkItemAudioExpandedPrompt(
                                            item.id.clone(),
                                        ),
                                    32.0,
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
                                    32.0,
                                    t,
                                    t.text_secondary,
                                    |_| {},
                                )
                                .opacity(0.48)
                                .aria_disabled(true)
                            };
                            wi_section = wi_section.child(tip(
                                a_exp_row,
                                tips,
                                "Audio prompt autotuned by the local LLM using the packaged audio guide and parent video context",
                            ));

                            // 4. Audio Expanded Negative Prompt
                            let a_exp_neg_active = audio_caps.uses_negative_prompt
                                && llm_on
                                && item.audio.expand_prompt
                                && item.audio.expand_negative_prompt;
                            let a_exp_neg_meta = if !audio_caps.uses_negative_prompt {
                                Some("n/a".to_owned())
                            } else if item.audio.expanded_negative_prompt.is_some() {
                                Some("LLM".to_owned())
                            } else if a_exp_neg_active {
                                Some("pending".to_owned())
                            } else {
                                Some("disabled".to_owned())
                            };
                            let a_exp_neg_row = if a_exp_neg_active
                                || (audio_caps.uses_negative_prompt
                                    && item.audio.expanded_negative_prompt.is_some())
                            {
                                tree_row_owned(
                                    format!("tree-wi-{idx}-audio-expanded-neg"),
                                    "Expanded Negative Prompt".to_owned(),
                                    a_exp_neg_meta,
                                    s.tree_selection
                                        == TreeSelection::WorkItemAudioExpandedNegativePrompt(
                                            item.id.clone(),
                                        ),
                                    32.0,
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
                                    32.0,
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

                            // 5. Audio Tuning
                            let audio_inputs_meta = format!(
                                "{} in · {}",
                                item.audio.inputs.len(),
                                audio_eff_adapter.label()
                            );
                            wi_section = wi_section.child(tip(
                                tree_row_owned(
                                    format!("tree-wi-{idx}-audio-config"),
                                    "Tuning".to_owned(),
                                    Some(audio_inputs_meta),
                                    s.tree_selection
                                        == TreeSelection::WorkItemAudioConfig(item.id.clone()),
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
                                "Audio model selection, seed, steps, guidance, mix mode, and model-specific audio parameters (video duration & fps are inferred automatically)",
                            ));

                            // 6. Audio References header & dropzone
                            let a_ref_drop_key = format!("wi-audio-refs-drop-{}", item.id);
                            let a_ref_drop_key_p = a_ref_drop_key.clone();
                            let a_ref_drop_key_f = a_ref_drop_key.clone();
                            let a_ref_drop_id_p = item.id.clone();
                            let a_ref_drop_id_f = item.id.clone();
                            let a_ref_drop_hovered =
                                s.drag_hover_target.as_deref() == Some(a_ref_drop_key.as_str());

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
                                    .on_payload_hover(move |s: &mut State, hover, _tx: &mut Tx| {
                                        if hover.phase() == PayloadHoverPhase::Leave {
                                            if s.drag_hover_target.as_deref()
                                                == Some(a_ref_drop_key_p.as_str())
                                            {
                                                s.drag_hover_target = None;
                                            }
                                        } else {
                                            s.drag_hover_target = Some(a_ref_drop_key_p.clone());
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
                                            s.drag_hover_target = Some(a_ref_drop_key_f.clone());
                                        } else if s.drag_hover_target.as_deref()
                                            == Some(a_ref_drop_key_f.as_str())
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
                                        let fname = Path::new(path)
                                            .file_name()
                                            .and_then(|n| n.to_str())
                                            .unwrap_or(path);
                                        let sz = s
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
                                let sel_aref = s.tree_selection
                                    == TreeSelection::WorkItemAudioInput {
                                        work_item_id: item.id.clone(),
                                        input_idx: a_idx,
                                    };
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

                    let out_drag_name = Path::new(&out_rel)
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or(&out_rel)
                        .to_owned();
                    let out_exists = s.project_files.file_sizes.contains_key(&out_rel)
                        || handle.root.join(&out_rel).is_file()
                        || out_rec_id.is_some();
                    let is_renaming_wi_out = out_exists
                        && s.renaming_output_rel_path.as_deref() == Some(out_rel.as_str())
                        && s.renaming_output_source
                            == Some(RenameOutputSource::WorkItemRow(item.id.clone()));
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
                                .child(
                                    text_input(&s.rename_output_edit, type_::MONO_CAPTION)
                                        .key(format!("tree-wi-{idx}-output-rename-input"))
                                        .label("Rename output file")
                                        .autofocus()
                                        .grow(1.0)
                                        .min_w(60.0)
                                        .px(6.0)
                                        .py(2.0)
                                        .radius(4.0)
                                        .fill(t.bg)
                                        .border(1.0, t.card_border)
                                        .color(t.text)
                                        .on_edit(|s: &mut State| &mut s.rename_output_edit)
                                        .on_submit(|s: &mut State, _tx: &mut Tx| {
                                            s.commit_rename_output()
                                        }),
                                )
                                .child(tip(
                                    el().key(format!("tree-wi-{idx}-output-rename-ok"))
                                        .role("button")
                                        .label("Save output filename")
                                        .focusable(true)
                                        .cursor(Cursor::Pointer)
                                        .px(5.0)
                                        .py(2.0)
                                        .radius(4.0)
                                        .fill(accent)
                                        .on_press(|s: &mut State| s.commit_rename_output())
                                        .child(text("OK").font(type_::MONO_CAPTION).color(t.knob)),
                                    tips,
                                    "Confirm output filename (Enter)",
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
                                        .on_press(|s: &mut State| s.cancel_rename_output())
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
                        wi_section = wi_section.child(tip(
                        tree_row_owned(
                            format!("tree-wi-{idx}-output"),
                            format!("Output: {out_rel}"),
                            out_size_meta,
                            s.tree_selection == TreeSelection::OutputFile(out_rel.clone()),
                            18.0,
                            t,
                            accent,
                            move |s: &mut State| {
                                s.select_tree_node(TreeSelection::OutputFile(out_rel.clone()));
                            },
                        )
                        .on_double_press(move |s: &mut State| {
                            s.begin_rename_output_from(
                                out_rel_dbl.clone(),
                                RenameOutputSource::WorkItemRow(wi_id_dbl.clone()),
                            );
                        })
                        .drag_payload(LigmaDragItem::Output {
                            output_id: out_rec_id.clone(),
                            rel_path: out_rel_ctx.clone(),
                        })
                        .drag_preview_label(format!("Output: {out_drag_name}"))
                        .on_secondary_press(
                            move |s: &mut State, pos: PointerPress, _tx: &mut Tx| {
                                s.open_dropdown = None;
                                s.context_menu = Some(ContextMenuState {
                                    target: ContextMenuTarget::Output {
                                        rel_path: out_rel_ctx.clone(),
                                        output_record_id: out_rec_id.clone(),
                                        from_preview: false,
                                    },
                                    x: pos.x,
                                    y: pos.y,
                                });
                            },
                        ),
                        tips,
                        "Click to preview · Double-click to rename · Drag onto any work item to use as input · Right-click to rename, show in file browser, export, or restore",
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
                    s.tree_selection == TreeSelection::PromptFile(rel.clone()),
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

    let assets_drop_hovered = s.drag_hover_target.as_deref() == Some("assets-section");
    let assets_chevron = if s.assets_collapsed { "▸" } else { "▾" };
    let mut assets_section = col()
        .key("section-assets")
        .w_full()
        .padding(8.0)
        .gap(6.0)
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
                s.drag_hover_target = Some("assets-section".to_owned());
            } else if s.drag_hover_target.as_deref() == Some("assets-section") {
                s.drag_hover_target = None;
            }
        })
        .on_drop_files(|s: &mut State, files: &[PathBuf], _tx: &mut Tx| {
            s.drag_hover_target = None;
            if !files.is_empty() {
                s.spawn_import_assets_to_project(files.to_vec());
            }
        })
        .child(
            row()
                .key("tree-assets-header")
                .w_full()
                .justify_between()
                .items_center()
                .gap(6.0)
                .child(tip(
                    el().key("toggle-assets-section")
                        .role("button")
                        .label("Toggle Assets section")
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(4.0)
                        .py(2.0)
                        .radius(4.0)
                        .hover_fill(t.hover)
                        .on_press(|s: &mut State| s.assets_collapsed = !s.assets_collapsed)
                        .child(
                            text(format!(
                                "{assets_chevron} ASSETS ({})",
                                s.project_files.assets.len()
                            ))
                            .font(type_::SECTION)
                            .color(t.text_secondary),
                        ),
                    tips,
                    "External reference images/videos copied into this project's assets/ folder. Click to expand or collapse.",
                ))
                .child(
                    row()
                        .items_center()
                        .gap(6.0)
                        .child(
                            text(cache::format_bytes(s.project_files.assets_bytes))
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary),
                        )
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
                                    text("+ Add Reference")
                                        .font(type_::MONO_CAPTION)
                                        .color(accent),
                                ),
                            tips,
                            "Select an external image or video file to copy into this project's assets/ folder for previewing and dragging into work items",
                        )),
                ),
        );
    if !s.assets_collapsed {
        let asset_danger = tok::accent(2, s.config.dark_mode);
        if s.project_files.assets.is_empty() {
            assets_section = assets_section.child(
                text("External reference images/videos copied into assets/ live here. Click + Add Reference or drop files to import.")
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary)
                    .wrap(),
            );
        } else {
            for (idx, rel) in s.project_files.assets.iter().enumerate() {
                let rel_prev = rel.clone();
                let rel_drag = rel.clone();
                let rel_ctx = rel.clone();
                let rel_del = rel.clone();
                let fname = Path::new(rel)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or(rel)
                    .to_owned();
                let meta = s
                    .project_files
                    .file_sizes
                    .get(rel)
                    .map(|&b| cache::format_bytes(b));
                assets_section = assets_section.child(
                    row()
                        .w_full()
                        .items_center()
                        .gap(4.0)
                        .child(
                            tip(
                                tree_row_owned(
                                    format!("tree-asset-{idx}"),
                                    fname.clone(),
                                    meta,
                                    s.tree_selection == TreeSelection::OutputFile(rel.clone()),
                                    8.0,
                                    t,
                                    accent,
                                    move |s: &mut State| {
                                        s.select_tree_node(TreeSelection::OutputFile(
                                            rel_prev.clone(),
                                        ));
                                    },
                                )
                                .grow(1.0)
                                .min_w(0.0)
                                .drag_payload(LigmaDragItem::Asset { rel_path: rel_drag })
                                .drag_preview_label(format!("Asset: {fname}"))
                                .on_secondary_press(
                                    move |s: &mut State, pos: PointerPress, _tx: &mut Tx| {
                                        s.open_dropdown = None;
                                        s.context_menu = Some(ContextMenuState {
                                            target: ContextMenuTarget::Asset {
                                                rel_path: rel_ctx.clone(),
                                            },
                                            x: pos.x,
                                            y: pos.y,
                                        });
                                    },
                                ),
                                tips,
                                "Click to preview · Drag onto any work item to use as reference · Right-click to attach, export, or delete copy",
                            )
                            .grow(1.0)
                            .min_w(0.0),
                        )
                        .child(tip(
                            el().key(format!("tree-asset-del-{idx}"))
                                .role("button")
                                .label(format!("Delete asset copy {fname}"))
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .px(5.0)
                                .py(2.0)
                                .radius(4.0)
                                .fill(t.control_track)
                                .hover_fill(asset_danger.alpha(0.24))
                                .on_press(move |s: &mut State| {
                                    s.request_delete_asset(rel_del.clone());
                                })
                                .child(
                                    text("x")
                                        .font(type_::MONO_CAPTION)
                                        .color(t.text_secondary),
                                ),
                            tips,
                            "Remove this imported asset copy from the project and delete it from assets/ (does not delete your original source file)",
                        )),
                );
            }
        }
    }
    tree = tree.child(assets_section);

    // Build combined retained outputs list: recorded OutputRecords (newest first) + any other files in outputs/.
    let mut output_entries: Vec<(String, String, Option<String>, Option<u64>)> = Vec::new();
    let mut seen_out_paths = std::collections::BTreeSet::new();
    for rec in &handle.project.output_history {
        if seen_out_paths.insert(rec.path.clone()) {
            let sz = s
                .project_files
                .file_sizes
                .get(&rec.path)
                .copied()
                .or(Some(rec.size_bytes));
            let fname = Path::new(&rec.path)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(&rec.path);
            let label = format!("{} — {fname}", rec.work_item_name);
            output_entries.push((rec.path.clone(), label, Some(rec.id.clone()), sz));
        }
    }
    for rel in &s.project_files.outputs {
        if seen_out_paths.insert(rel.clone()) {
            let sz = s.project_files.file_sizes.get(rel).copied();
            output_entries.push((rel.clone(), rel.clone(), None, sz));
        }
    }

    let danger = tok::accent(2, s.config.dark_mode);
    let outputs_chevron = if s.outputs_collapsed { "▸" } else { "▾" };
    let mut outputs_header = row()
        .w_full()
        .justify_between()
        .items_center()
        .gap(6.0)
        .child(tip(
            el().key("toggle-outputs-section")
                .role("button")
                .label("Toggle Outputs section")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(4.0)
                .py(2.0)
                .radius(4.0)
                .hover_fill(t.hover)
                .on_press(|s: &mut State| s.outputs_collapsed = !s.outputs_collapsed)
                .child(
                    text(format!(
                        "{outputs_chevron} OUTPUTS ({})",
                        output_entries.len()
                    ))
                    .font(type_::SECTION)
                    .color(t.text_secondary),
                ),
            tips,
            "Expand or collapse the retained Outputs history section",
        ));
    let mut outputs_right = row().items_center().gap(6.0).child(
        text(cache::format_bytes(s.project_files.outputs_bytes))
            .key("tree-outputs-size")
            .font(type_::MONO_CAPTION)
            .color(t.text_secondary),
    );
    if !output_entries.is_empty() {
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
    outputs_header = outputs_header.child(outputs_right);

    let mut outputs_section = col()
        .key("section-outputs")
        .w_full()
        .padding(8.0)
        .gap(6.0)
        .radius(radius::MD)
        .fill(t.card.alpha(0.45))
        .border(1.0, t.card_border)
        .child(outputs_header);

    if !s.outputs_collapsed {
        if output_entries.is_empty() {
            outputs_section = outputs_section.child(
                text("Prior outputs are retained automatically here along with their work item snapshots.")
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary)
                    .wrap(),
            );
        } else {
            for (idx, (rel, label, rec_id, sz)) in output_entries.into_iter().enumerate() {
                let is_renaming_out = s.renaming_output_rel_path.as_deref() == Some(rel.as_str())
                    && s.renaming_output_source == Some(RenameOutputSource::OutputsList);
                if is_renaming_out {
                    outputs_section = outputs_section.child(
                        row()
                            .key(format!("tree-output-rename-{idx}"))
                            .w_full()
                            .items_center()
                            .gap(4.0)
                            .pl(12.0)
                            .pr(4.0)
                            .py(3.0)
                            .radius(radius::SM)
                            .fill(t.card)
                            .border(1.0, accent)
                            .child(
                                text_input(&s.rename_output_edit, type_::MONO_CAPTION)
                                    .key(format!("tree-output-rename-input-{idx}"))
                                    .label("Rename output file")
                                    .autofocus()
                                    .grow(1.0)
                                    .min_w(60.0)
                                    .px(6.0)
                                    .py(2.0)
                                    .radius(4.0)
                                    .fill(t.bg)
                                    .border(1.0, t.card_border)
                                    .color(t.text)
                                    .on_edit(|s: &mut State| &mut s.rename_output_edit)
                                    .on_submit(|s: &mut State, _tx: &mut Tx| {
                                        s.commit_rename_output()
                                    }),
                            )
                            .child(
                                el().key(format!("tree-output-rename-ok-{idx}"))
                                    .role("button")
                                    .label("Save output filename")
                                    .focusable(true)
                                    .cursor(Cursor::Pointer)
                                    .px(5.0)
                                    .py(2.0)
                                    .radius(4.0)
                                    .fill(accent)
                                    .on_press(|s: &mut State| s.commit_rename_output())
                                    .child(text("OK").font(type_::MONO_CAPTION).color(t.knob)),
                            )
                            .child(
                                el().key(format!("tree-output-rename-cancel-{idx}"))
                                    .role("button")
                                    .label("Cancel rename")
                                    .focusable(true)
                                    .cursor(Cursor::Pointer)
                                    .px(5.0)
                                    .py(2.0)
                                    .radius(4.0)
                                    .fill(t.control_track)
                                    .on_press(|s: &mut State| s.cancel_rename_output())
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
                let fname = Path::new(&rel)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or(&rel)
                    .to_owned();
                let meta = match (rec_id.is_some(), sz) {
                    (true, Some(b)) if b > 0 => Some(cache::format_bytes(b)),
                    (false, Some(b)) if b > 0 => Some(cache::format_bytes(b)),
                    _ => None,
                };
                let tip_str = if rec_id.is_some() {
                    "Click to preview · Double-click to rename · Drag onto any work item as input · Right-click to export or restore work item(s)"
                } else {
                    "Click to preview · Double-click to rename · Drag onto any work item as input · Right-click to export"
                };
                let rel_del = rel.clone();
                let rec_del = rec_id.clone();
                outputs_section = outputs_section.child(
                    row()
                        .w_full()
                        .items_center()
                        .gap(4.0)
                        .child(
                            tip(
                                tree_row_owned(
                                    format!("tree-output-{idx}"),
                                    label,
                                    meta,
                                    s.tree_selection == TreeSelection::OutputFile(rel),
                                    8.0,
                                    t,
                                    accent,
                                    move |s: &mut State| {
                                        s.select_tree_node(TreeSelection::OutputFile(
                                            rel_sel.clone(),
                                        ))
                                    },
                                )
                                .grow(1.0)
                                .min_w(0.0)
                                .on_double_press(move |s: &mut State| {
                                    s.begin_rename_output_from(
                                        rel_dbl.clone(),
                                        RenameOutputSource::OutputsList,
                                    );
                                })
                                .drag_payload(LigmaDragItem::Output {
                                    output_id: rec_id,
                                    rel_path: rel_ctx.clone(),
                                })
                                .drag_preview_label(format!("Output: {fname}"))
                                .on_secondary_press(
                                    move |s: &mut State, pos: PointerPress, _tx: &mut Tx| {
                                        s.open_dropdown = None;
                                        s.context_menu = Some(ContextMenuState {
                                            target: ContextMenuTarget::Output {
                                                rel_path: rel_ctx.clone(),
                                                output_record_id: rec_ctx.clone(),
                                                from_preview: false,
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
                        )
                        .child(tip(
                            el().key(format!("tree-output-del-{idx}"))
                                .role("button")
                                .label(format!("Delete output {fname}"))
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
                                .child(
                                    text("x")
                                        .font(type_::MONO_CAPTION)
                                        .color(t.text_secondary),
                                ),
                            tips,
                            "Permanently delete this generated output from disk and Outputs history",
                        )),
                );
            }
        }
    }
    tree = tree.child(outputs_section);

    tree
}

fn simple_system_config_view(s: &State, t: Theme, accent: Color) -> El {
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
            "Force Apple Silicon Metal Performance Shaders (M1/M2/M3/M4 Macs with unified memory).".to_owned(),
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
            "4-bit NormalFloat quantization via bitsandbytes (~4x smaller VRAM, fits Ideogram 4.6 & FLUX.2 in 12 GB VRAM with Model Offload). Skips adaln_modulation to prevent color drift.".to_owned(),
        ),
        (
            "Gguf".to_owned(),
            QuantizationMode::Gguf.label().to_owned(),
            "Loads pre-quantized .gguf transformer weights (Q4_K_M–Q8_0) for GGUF checkpoints like Qwen-Image-Edit-2511-GGUF or Wan2.2-GGUF.".to_owned(),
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
        .filter(|m| m.supports_category(ModelCategory::LocalInference) && m.supported)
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
            "unsloth/Qwen4-35B-A3B-GGUF".to_owned(),
            "unsloth/Qwen4-35B-A3B-GGUF (not cached)".to_owned(),
            "Download a Local Inference GGUF model in the Hugging Face drawer to enable offline prompt expansion.".to_owned(),
        ));
    }

    let selected_llm_ggufs: Vec<(String, String, String)> = eff_models
        .iter()
        .find(|m| m.repo_id == sys.local_llm.model_id)
        .map(|m| {
            let mut v = vec![(
                String::new(),
                "Auto-select first GGUF".to_owned(),
                "Automatically picks the first valid .gguf model shard in the cached snapshot (ignoring mmproj files).".to_owned(),
            )];
            v.extend(m.gguf_files.iter().map(|f| {
                (
                    f.clone(),
                    f.clone(),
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
            "Weight quantization mode (None, 4-bit NF4 via bitsandbytes, or GGUF)",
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
                    s.simple_sys.llm_model_id = TextEdit::new(&val);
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
                .clone()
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

        let mut ctx_pills = row().items_center().gap(4.0);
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
                            s.simple_sys.llm_ctx_size = TextEdit::new(c.to_string());
                            s.sync_json_editor_from_selection();
                            s.mark_project_dirty();
                            s.spawn_save_project();
                        }
                    })
                    .child(
                        text(if c == 8192 {
                            "8192 (Rec)".to_owned()
                        } else {
                            c.to_string()
                        })
                        .font(type_::MONO_CAPTION)
                        .color(if active { Color::WHITE } else { t.text }),
                    ),
            );
        }

        let mut tok_pills = row().items_center().gap(4.0);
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
                            s.simple_sys.llm_max_tokens = TextEdit::new(mt.to_string());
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

        let mut ngl_pills = row().items_center().gap(4.0);
        for (val, label) in [
            ("all", "All GPU"),
            ("auto", "Auto"),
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
                            s.simple_sys.llm_gpu_layers = TextEdit::new(val);
                            s.sync_json_editor_from_selection();
                            s.mark_project_dirty();
                            s.spawn_save_project();
                        }
                    })
                    .child(text(label).font(type_::MONO_CAPTION).color(if active {
                        Color::WHITE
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
                "Maximum tokens generated per expanded prompt. 2048 is recommended for thinking models (Qwen3/Qwen4) and structured video/JSON prompts.",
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
                        s.simple_sys.llm_temperature = TextEdit::new(format!("{snapped:.1}"));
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
        .filter(|m| m.supports_category(ModelCategory::LocalInference) && m.supported)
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
    let selected_vision_ggufs: Vec<(String, String, String)> = s
        .effective_cached_models()
        .iter()
        .find(|m| m.repo_id == sys.vision_llm.model_id)
        .map(|m| {
            let mut opts = vec![(
                String::new(),
                "Auto-select first GGUF".to_owned(),
                "Automatically pick the first non-mmproj GGUF file in the cached repository"
                    .to_owned(),
            )];
            for f in &m.gguf_files {
                if !f.to_ascii_lowercase().contains("mmproj") {
                    opts.push((f.clone(), f.clone(), format!("Use quantization file {f}")));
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
                .clone()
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
                        Color::WHITE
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
                        Color::WHITE
                    } else {
                        t.text
                    })),
            );
        }

        let v_ngl = sys.vision_llm.gpu_layers.trim().to_ascii_lowercase();
        let mut v_ngl_pills = row().gap(4.0).flex_wrap();
        for (val, label) in [
            ("all", "All GPU"),
            ("auto", "Auto"),
            ("24", "24 Layers"),
            ("0", "CPU Only"),
        ] {
            let active = v_ngl == val;
            v_ngl_pills = v_ngl_pills.child(
                el().key(format!("sys-vision-ngl-{val}"))
                    .role("radio")
                    .checked(active)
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
                        Color::WHITE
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

fn model_option_tooltip(repo_id: &str, size_bytes: u64) -> String {
    let lower = repo_id.to_ascii_lowercase();
    let size = if size_bytes > 0 {
        format!(" ({})", cache::format_bytes(size_bytes))
    } else {
        String::new()
    };
    if lower.contains("minimax-h3")
        || lower.contains("minimax_h3")
        || lower.contains("minimaxh3")
        || (lower.contains("minimax") && lower.contains("h3"))
    {
        return format!(
            "MiniMax-H3{size} — Omni-modal Video + 32 kHz stereo Audio (t2va / fl2va / ref2va, 17n+5 frames @ 24 fps, guidance-distilled). Usable for both Video generation and post-video Audio extraction."
        );
    }
    if lower.contains("ideogram") {
        format!(
            "Ideogram 4.6{size}: typography, structured JSON layout prompts, and surgical multi-turn edits. Auto-selects Ideogram 4.6 pipeline."
        )
    } else if lower.contains("qwen") && lower.contains("edit") {
        format!(
            "Qwen-Image-Edit{size}: instruction-driven image editing using True CFG Scale (~4.0) + Negative Prompt. Auto-selects Qwen-Image-Edit pipeline."
        )
    } else if lower.contains("qwen") && lower.contains("image") {
        format!(
            "Qwen-Image / 2.1{size}: photorealistic T2I, bilingual typography, and unified multi-reference editing (2.1). Auto-selects Qwen-Image pipeline."
        )
    } else if lower.contains("z-image") || lower.contains("z_image") || lower.contains("zimage") {
        format!(
            "Z-Image / Turbo{size}: compact 6B Apache 2.0 single-stream DiT for fast 8-step photorealism, bilingual text, and img2img. Auto-selects Z-Image pipeline."
        )
    } else if lower.contains("hidream") {
        format!(
            "HiDream-I1{size}: 17B MIT-licensed sparse DiT with Llama-3.1 + T5 + CLIP encoders (Full/Dev/Fast). Auto-selects HiDream-I1 pipeline."
        )
    } else if lower.contains("stable-diffusion-3")
        || lower.contains("sd3.5")
        || lower.contains("sd35")
    {
        format!(
            "Stable Diffusion 3.5{size}: MMDiT-X image generation (Large / Large-Turbo / Medium) with negative prompts, flow shift, LoRA, and img2img. Auto-selects SD 3.5 pipeline."
        )
    } else if lower.contains("sdxl")
        || lower.contains("realvisxl")
        || lower.contains("juggernaut-xl")
        || lower.contains("animagine-xl")
        || lower.contains("xl-base")
    {
        format!(
            "Stable Diffusion XL (SDXL){size}: fast, low-VRAM T2I/img2img with huge community checkpoint & LoRA ecosystem, negative prompts, and schedulers. Auto-selects SDXL pipeline."
        )
    } else if lower.contains("stable-diffusion-v1")
        || lower.contains("sd1.5")
        || lower.contains("sd15")
    {
        format!(
            "Stable Diffusion 1.5{size}: classic ultra-lightweight T2I/img2img (4–6 GB VRAM) with negative prompts, schedulers, and LoRAs. Auto-selects SD 1.5 pipeline."
        )
    } else if lower.contains("flux.2") || lower.contains("flux2") {
        if lower.contains("klein") {
            format!(
                "FLUX.2-klein{size}: 4–8 step distilled image generation & multi-ref editing (no negative prompt needed). Auto-selects FLUX.2-klein pipeline."
            )
        } else {
            format!(
                "FLUX.2-dev{size}: 32B flagship rectified-flow DiT + Mistral 3 text encoder (4-bit NF4 recommended on <=24 GB VRAM). Auto-selects FLUX.2-dev pipeline."
            )
        }
    } else if lower.contains("flux") {
        if lower.contains("kontext") {
            format!(
                "FLUX.1-Kontext{size}: 12B in-context surgical image editing preserving identity, pose, and lighting. Auto-selects FLUX.1 Kontext pipeline."
            )
        } else {
            format!(
                "FLUX.1 (dev / schnell){size}: 12B rectified-flow T2I & img2img with LoRA and 4-bit NF4 support. Auto-selects FLUX.1 pipeline."
            )
        }
    } else if lower.contains("ltx") {
        format!(
            "Lightricks LTX-2 / LTX-Video{size}: fast T2V/I2V generation (8n+1 frames, 32 px grid); LTX-2.x also synthesizes synchronized audio. Auto-selects LTX pipeline."
        )
    } else if lower.contains("hunyuan") {
        format!(
            "Tencent HunyuanVideo{size}: high-realism T2V/I2V video generation (4n+1 frames, 480p/720p, VAE tiling). Auto-selects HunyuanVideo pipeline."
        )
    } else if lower.contains("cogvideo") {
        format!(
            "CogVideoX / 1.5{size}: prompt-faithful 2B/5B T2V & I2V video generation (4n+1 frames, consumer-GPU friendly). Auto-selects CogVideoX pipeline."
        )
    } else if lower.contains("wan") {
        format!(
            "Wan Video{size}: high-fidelity T2V/I2V/FLF2V video generation (4n+1 frames, FP32 VAE, negative prompts). Auto-selects Wan 2.2 pipeline."
        )
    } else if lower.starts_with("mock/") {
        "Offline deterministic mock generator for testing queue execution, chaining, and error handling without a GPU.".to_owned()
    } else if lower.contains("mmaudio") {
        format!(
            "MMAudio{size}: Video-to-Audio Foley model conditioned directly on rendered video frames (44.1 kHz, requires `mmaudio` package)."
        )
    } else if lower.contains("foley") {
        format!(
            "HunyuanVideo-Foley{size}: Tencent 48 kHz Video-to-Audio Foley model conditioned on rendered video frames."
        )
    } else if lower.contains("stable-audio") || lower.contains("stable_audio") {
        format!(
            "Stable Audio Open{size}: 44.1 kHz stereo SFX, ambience & instrumentals via diffusers StableAudioPipeline (supports audio-to-audio references)."
        )
    } else if lower.contains("audioldm") || lower.contains("musicldm") {
        format!(
            "AudioLDM 2 / MusicLDM{size}: Ungated 16 kHz text-to-audio / music diffusion pipeline via diffusers."
        )
    } else if lower.contains("musicgen") {
        format!(
            "Meta MusicGen{size}: Ungated 32 kHz mono/stereo instrumental music composer via transformers (supports melody references on `-melody`)."
        )
    } else if lower.contains("tangoflux") {
        format!("TangoFlux{size}: Fast 44.1 kHz stereo rectified-flow SFX & soundscape generator.")
    } else if lower.contains("bark") {
        format!(
            "Suno Bark{size}: Ungated expressive speech, narration & vocal cues via transformers with speaker presets."
        )
    } else {
        format!(
            "Model `{repo_id}`{size}. ligma automatically selects the matching Python diffusion pipeline."
        )
    }
}

fn simple_tuning_view(s: &State, item_id: &str, t: Theme, accent: Color) -> El {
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
        WorkItemKind::VideoConcat => None,
    };

    let eff_models = s.effective_cached_models();
    let mut model_opts: Vec<(String, String, String)> = Vec::new();
    if let Some(cat) = target_cat {
        for m in eff_models
            .iter()
            .filter(|m| m.supports_category(cat) && m.supported)
        {
            model_opts.push((
                m.repo_id.clone(),
                format!("{} ({})", m.repo_id, cache::format_bytes(m.size_bytes)),
                model_option_tooltip(&m.repo_id, m.size_bytes),
            ));
        }
        if model_opts.is_empty() {
            match cat {
                ModelCategory::ImageGeneration => {
                    for repo in [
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
                    ] {
                        model_opts.push((
                            repo.to_owned(),
                            repo.to_owned(),
                            model_option_tooltip(repo, 0),
                        ));
                    }
                }
                ModelCategory::VideoGeneration => {
                    for repo in [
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
                    ] {
                        model_opts.push((
                            repo.to_owned(),
                            repo.to_owned(),
                            model_option_tooltip(repo, 0),
                        ));
                    }
                }
                _ => {}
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
        let kind_copy = item.kind;
        form = form.child(simple_dropdown(
            "wi-model",
            "Model",
            "Pick any installed model — ligma automatically chooses the matching Python diffusion pipeline and shows only parameters this model supports (hover options for details)",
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
                    wi.model_id = val.clone();
                    wi.adapter = detected
                        .unwrap_or_else(|| ModelAdapter::infer_for_model(kind_copy, &val));
                    wi.tuning.gguf_file = None;
                    s.simple_tuning.model_id = TextEdit::new(&val);
                    s.sync_json_editor_from_selection();
                    s.mark_project_dirty();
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
                    wi.prompt_format = if val == "ideogram_json" {
                        PromptFormat::IdeogramJson
                    } else {
                        PromptFormat::Plain
                    };
                    s.sync_json_editor_from_selection();
                    s.mark_project_dirty();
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
            "Expand / Autotune Prompt",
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
        "Project-relative path where this work item's output image or video will be saved",
        &s.simple_tuning.output_path,
        "outputs/shot-001.png",
        tips,
        t,
        |s| &mut s.simple_tuning.output_path,
    ));

    if caps.uses_seed_steps_size {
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
        let (g_min, g_max, g_def) = workspace::guidance_range(item.adapter);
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
        inputs_card = inputs_card.child(
            text("Drop images here from Preview, Outputs, Assets, or your file manager — or browse below.")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        );
    } else {
        let danger = tok::accent(2, s.config.dark_mode);
        for (inp_idx, inp) in item.inputs.iter().enumerate() {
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
                            .font(type_::MONO_CAPTION)
                            .color(t.text)
                            .truncate(),
                    )
                    .child(tip(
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
                                if let Some(h) = s.active_project.as_mut()
                                    && let Some(wi) =
                                        h.project.work_items.iter_mut().find(|w| w.id == id_rm)
                                    && inp_idx < wi.inputs.len()
                                {
                                    wi.remove_input(inp_idx);
                                    s.sync_json_editor_from_selection();
                                    s.mark_project_dirty();
                                }
                            })
                            .child(text("x").font(type_::MONO_CAPTION).color(t.text_secondary)),
                        tips,
                        "Detach this input from the work item",
                    )),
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

fn simple_audio_tuning_view(s: &State, item_id: &str, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let Some(handle) = &s.active_project else {
        return col();
    };
    let Some(item) = handle.project.work_items.iter().find(|w| w.id == item_id) else {
        return col();
    };
    let audio = &item.audio;
    let adapter = audio.effective_adapter();
    let caps = audio.capabilities();
    let llm_enabled = handle.project.system.local_llm.enabled;
    let id_for_cb = item.id.clone();

    let eff_models = s.effective_cached_models();
    let mut model_opts: Vec<(String, String, String)> = Vec::new();
    for m in eff_models
        .iter()
        .filter(|m| m.supports_category(ModelCategory::AudioGeneration) && m.supported)
    {
        model_opts.push((
            m.repo_id.clone(),
            format!("{} ({})", m.repo_id, cache::format_bytes(m.size_bytes)),
            model_option_tooltip(&m.repo_id, m.size_bytes),
        ));
    }
    let curated_audio = [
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
        "MiniMaxAI/MiniMax-H3",
        "Lightricks/LTX-2.5-Diffusers",
        "diffusers/LTX-2.3-Diffusers",
    ];
    for repo in curated_audio {
        if !model_opts.iter().any(|(id, _, _)| id == repo) {
            model_opts.push((
                repo.to_owned(),
                repo.to_owned(),
                model_option_tooltip(repo, 0),
            ));
        }
    }
    model_opts.push((
        "mock/test".to_owned(),
        "mock/test (Offline Mock)".to_owned(),
        model_option_tooltip("mock/test", 0),
    ));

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
    let id_model = id_for_cb.clone();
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
        .child(simple_dropdown(
            "wi-audio-model",
            "Audio Model",
            "Pick an installed or Hugging Face audio model — ligma automatically selects the matching pipeline and shows only parameters this model supports",
            audio.model_id.clone(),
            model_opts,
            s.open_dropdown.as_deref() == Some("wi-audio-model"),
            tips,
            t,
            accent,
            move |s, val| {
                let detected = s
                    .effective_cached_models()
                    .iter()
                    .find(|m| m.repo_id == val)
                    .and_then(|m| m.detected_adapter);
                s.mutate_work_item_autosave(&id_model, |wi| {
                    wi.audio.select_model(val);
                    if let Some(adapter) = detected {
                        wi.audio.adapter = adapter;
                    }
                });
            },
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
        "Enable Local LLM in System Config to autotune audio prompts at run time.".to_owned()
    };
    form = form.child(simple_toggle_row(
        "wi-audio-expand-prompt",
        "wi-audio-expand-prompt-knob",
        "Expand / Autotune Prompt",
        exp_tip,
        audio.expand_prompt,
        tips,
        t,
        accent,
        move |s| {
            s.mutate_work_item_autosave(&id_aexp, |wi| {
                wi.audio.expand_prompt = !wi.audio.expand_prompt;
            });
        },
    ));
    if caps.uses_negative_prompt && audio.expand_prompt {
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
            "models",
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

fn workspace_editor_view(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let title = s
        .tree_selection
        .title(s.active_project.as_ref().map(|h| &h.project));
    let can_edit = !matches!(
        s.tree_selection,
        TreeSelection::None | TreeSelection::OutputFile(_)
    );
    let show_mode_toggle = s.tree_selection.supports_simple_mode() && s.active_project.is_some();

    let mut header = row()
        .key("editor-header")
        .w_full()
        .px(12.0)
        .py(6.0)
        .justify_between()
        .items_center()
        .gap(8.0)
        .child(
            text(title)
                .key("editor-title")
                .grow(1.0)
                .min_w(0.0)
                .font(type_::SECTION)
                .color(t.text_secondary)
                .truncate(),
        );
    if show_mode_toggle {
        header = header.child(mode_segmented_toggle(
            "editor",
            s.editor_config_mode,
            tips,
            t,
            accent,
            |s| s.set_editor_config_mode(ConfigEditMode::Simple),
            |s| s.set_editor_config_mode(ConfigEditMode::Advanced),
        ));
    }
    let is_advanced_json = show_mode_toggle && s.editor_config_mode == ConfigEditMode::Advanced;
    let is_readonly_expanded = matches!(
        s.tree_selection,
        TreeSelection::WorkItemExpandedPrompt(_)
            | TreeSelection::WorkItemExpandedNegativePrompt(_)
            | TreeSelection::WorkItemAudioExpandedPrompt(_)
            | TreeSelection::WorkItemAudioExpandedNegativePrompt(_)
    );
    let gpu_busy = s.is_gpu_busy();
    let vision_ready = s.active_project.as_ref().is_some_and(|h| {
        h.project.system.vision_llm.enabled
            && !h.project.system.vision_llm.model_id.trim().is_empty()
    });
    let text_llm_ready = s.active_project.as_ref().is_some_and(|h| {
        h.project.system.local_llm.enabled && !h.project.system.local_llm.model_id.trim().is_empty()
    });

    if let TreeSelection::WorkItemInput {
        work_item_id,
        input_idx,
    } = &s.tree_selection
    {
        let wi_gen = work_item_id.clone();
        let idx_gen = *input_idx;
        let can_gen = vision_ready && !gpu_busy;
        let gen_tip = if gpu_busy {
            "Disabled while another GPU task is running. Wait for it to finish or cancel it first."
        } else if !vision_ready {
            "Configure and enable Vision LLM (Image-to-Text) in System Config to generate reference descriptions."
        } else {
            "Analyze this reference image with the Vision LLM and populate the reference description (replaces existing text)"
        };
        let mut gen_btn = el()
            .key("editor-vision-generate-btn")
            .role("button")
            .label("Generate reference description")
            .focusable(can_gen)
            .cursor(if can_gen {
                Cursor::Pointer
            } else {
                Cursor::Default
            })
            .px(8.0)
            .py(3.0)
            .radius(4.0)
            .fill(if can_gen { accent } else { t.control_track })
            .opacity(if can_gen { 1.0 } else { 0.45 })
            .child(
                text("Generate")
                    .font(type_::MONO_CAPTION)
                    .color(if can_gen { t.knob } else { t.text_secondary }),
            );
        if can_gen {
            gen_btn = gen_btn.hover_fill(accent.mix(Color::WHITE, 0.14)).on_press(
                move |s: &mut State| {
                    s.spawn_describe_reference(wi_gen.clone(), idx_gen);
                },
            );
        }
        header = header.child(tip(gen_btn, tips, gen_tip));
    } else if let TreeSelection::WorkItemPrompt(wi_id)
    | TreeSelection::WorkItemNegative(wi_id)
    | TreeSelection::WorkItemExpandedPrompt(wi_id)
    | TreeSelection::WorkItemExpandedNegativePrompt(wi_id) = &s.tree_selection
    {
        let wi_exp = wi_id.clone();
        let can_exp = text_llm_ready && !gpu_busy;
        let exp_tip = if gpu_busy {
            "Disabled while another GPU task is running. Wait for it to finish or cancel it first."
        } else if !text_llm_ready {
            "Configure and enable Local LLM in System Config to expand prompts on demand."
        } else {
            "Run Local LLM prompt expansion now so you can review the Expanded Prompt before queuing"
        };
        let mut exp_btn = el()
            .key("editor-llm-expand-btn")
            .role("button")
            .label("Expand prompt now")
            .focusable(can_exp)
            .cursor(if can_exp {
                Cursor::Pointer
            } else {
                Cursor::Default
            })
            .px(8.0)
            .py(3.0)
            .radius(4.0)
            .fill(if can_exp { accent } else { t.control_track })
            .opacity(if can_exp { 1.0 } else { 0.45 })
            .child(
                text("Expand Now")
                    .font(type_::MONO_CAPTION)
                    .color(if can_exp { t.knob } else { t.text_secondary }),
            );
        if can_exp {
            exp_btn = exp_btn.hover_fill(accent.mix(Color::WHITE, 0.14)).on_press(
                move |s: &mut State| {
                    s.spawn_expand_single_prompt(wi_exp.clone());
                },
            );
        }
        header = header.child(tip(exp_btn, tips, exp_tip));
    } else if let TreeSelection::WorkItemAudioPrompt(wi_id)
    | TreeSelection::WorkItemAudioNegative(wi_id)
    | TreeSelection::WorkItemAudioExpandedPrompt(wi_id)
    | TreeSelection::WorkItemAudioExpandedNegativePrompt(wi_id) = &s.tree_selection
    {
        let wi_exp = wi_id.clone();
        let can_exp = text_llm_ready && !gpu_busy;
        let exp_tip = if gpu_busy {
            "Disabled while another GPU task is running. Wait for it to finish or cancel it first."
        } else if !text_llm_ready {
            "Configure and enable Local LLM in System Config to expand audio prompts on demand."
        } else {
            "Run Local LLM audio prompt expansion now using the packaged audio guide and parent video context"
        };
        let mut exp_btn = el()
            .key("editor-llm-expand-audio-btn")
            .role("button")
            .label("Expand audio prompt now")
            .focusable(can_exp)
            .cursor(if can_exp {
                Cursor::Pointer
            } else {
                Cursor::Default
            })
            .px(8.0)
            .py(3.0)
            .radius(4.0)
            .fill(if can_exp { accent } else { t.control_track })
            .opacity(if can_exp { 1.0 } else { 0.45 })
            .child(
                text("Expand Now")
                    .font(type_::MONO_CAPTION)
                    .color(if can_exp { t.knob } else { t.text_secondary }),
            );
        if can_exp {
            exp_btn = exp_btn.hover_fill(accent.mix(Color::WHITE, 0.14)).on_press(
                move |s: &mut State| {
                    s.spawn_expand_single_audio_prompt(wi_exp.clone());
                },
            );
        }
        header = header.child(tip(exp_btn, tips, exp_tip));
    }

    if is_advanced_json {
        header = header.child(tip(
            primary_button(
                "editor-apply-btn",
                "Apply JSON",
                accent,
                t.knob,
                |s: &mut State| s.apply_workspace_editor(),
            ),
            tips,
            "Validate and apply edited JSON to project.json (Ctrl+S)",
        ));
    } else if is_readonly_expanded {
        header = header.child(tip(
            text("Read-only (LLM output)")
                .key("expanded-readonly-badge")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary),
            tips,
            "Generated by Local LLM. Select and copy freely, or edit the base Prompt to change it.",
        ));
    } else if can_edit {
        header = header.child(tip(
            text("Autosaves · Ctrl+S")
                .key("tuning-autosave-badge")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary),
            tips,
            "Changes autosave automatically when editing or switching items. Press Ctrl+S (Cmd+S) anytime to save immediately.",
        ));
    }

    let mut editor_pane = col()
        .key("workspace-editor")
        .grow(1.0 - s.workspace_editor_split_frac)
        .w_full()
        .min_h(120.0)
        .fill(t.bg)
        .child(header)
        .child(hairline(t.separator));

    if let Some(err) = &s.editor_error {
        editor_pane = editor_pane.child(
            row()
                .key("editor-error")
                .w_full()
                .px(12.0)
                .py(6.0)
                .fill(tok::accent(2, s.config.dark_mode).alpha(0.15))
                .child(
                    text(err.clone())
                        .font(type_::MONO_CAPTION)
                        .color(tok::accent(2, s.config.dark_mode))
                        .wrap(),
                ),
        );
    }

    if show_mode_toggle && s.editor_config_mode == ConfigEditMode::Simple {
        match &s.tree_selection {
            TreeSelection::SystemConfig => {
                editor_pane = editor_pane.child(simple_system_config_view(s, t, accent));
            }
            TreeSelection::WorkItemConfig(id) => {
                editor_pane = editor_pane.child(simple_tuning_view(s, id, t, accent));
            }
            TreeSelection::WorkItemAudioConfig(id) => {
                editor_pane = editor_pane.child(simple_audio_tuning_view(s, id, t, accent));
            }
            _ => {}
        }
    } else if can_edit {
        let font = if s.tree_selection.is_json() {
            type_::MONO_CAPTION
        } else {
            type_::BODY
        };
        let placeholder_text = if is_readonly_expanded {
            "No expanded prompt generated yet. Enable Expand Prompt and run the queue to populate."
        } else if matches!(
            s.tree_selection,
            TreeSelection::WorkItemInput { .. } | TreeSelection::WorkItemAudioInput { .. }
        ) {
            "Optional reference description. Prepended ahead of the main prompt for generation and LLM expansion..."
        } else if matches!(
            s.tree_selection,
            TreeSelection::WorkItemAudioPrompt(_) | TreeSelection::WorkItemAudioNegative(_)
        ) {
            "Describe Foley, ambient soundscape, music, or narration (leave blank to infer from parent video prompt)..."
        } else {
            "Edit prompt or JSON config..."
        };
        let mut editor_col = col()
            .grow(1.0)
            .w_full()
            .min_h(0.0)
            .scroll(ScrollSpec::default())
            .padding(10.0)
            .gap(8.0);
        if is_readonly_expanded {
            editor_col = editor_col.child(
                text("Read-only LLM output — select & copy freely (Ctrl+C). Update the base Prompt above to regenerate.")
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary)
                    .wrap(),
            );
        }
        let input_el = text_input(&s.editor_text, font)
            .key("workspace-text-editor")
            .label(if is_readonly_expanded {
                "Expanded prompt (read-only, selectable)"
            } else {
                "Workspace text editor"
            })
            .return_inserts_newline(true)
            .placeholder(placeholder_text, t.text_secondary)
            .w_full()
            .min_h(160.0)
            .padding(10.0)
            .radius(radius::SM)
            .fill(if is_readonly_expanded {
                t.card.alpha(0.6)
            } else {
                t.card
            })
            .border(1.0, t.card_border)
            .color(if is_readonly_expanded {
                t.text_secondary
            } else {
                t.text
            })
            .on_edit(|s: &mut State| &mut s.editor_text);

        editor_pane = editor_pane.child(editor_col.child(if is_readonly_expanded {
            tip(
                input_el,
                tips,
                "Read-only LLM output — you can select and copy text, but to make changes edit the base Prompt instead.",
            )
        } else {
            input_el
        }));
    } else {
        editor_pane = editor_pane.child(
            col()
                .grow(1.0)
                .w_full()
                .min_h(0.0)
                .padding(16.0)
                .center()
                .child(
                    text("Select a prompt, Tuning, or System Config in the tree above to edit.")
                        .font(type_::BODY)
                        .color(t.text_secondary)
                        .wrap(),
                ),
        );
    }

    editor_pane
}
