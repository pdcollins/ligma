//! Assets and Outputs sections of the workspace tree with recursive folder/item rendering.

use std::collections::BTreeMap;
use std::path::PathBuf;

use rune::tok::{self, Theme, radius, type_};
use rune::{
    Color, Cursor, El, Mods, PayloadHoverPhase, PointerPress, ScrollSpec, Tx, col, el, hairline,
    row, text,
};

use super::folders::{
    build_folder_row, folder_recursive_stats, item_drop_position, with_drop_indicator,
};
use super::{InlineRenameKeys, InlineRenameLabels, InlineRenameStyle, inline_rename_row};
use crate::hf::cache;
use crate::project::{self, OrganizedEntry, SECTION_ROOT_KEY, TreeSectionKind};
use crate::ui::widgets::{tip, tree_row_owned};
use crate::workspace::{TreeNavNode, TreeSelection};
use crate::{
    ActiveRenameTarget, ContextMenuState, ContextMenuTarget, DragHoverTarget, DropPosition,
    LigmaDragItem, RenameOutputSource, State,
};

pub(super) fn render_assets_section(
    s: &State,
    handle: &project::ProjectHandle,
    tips: bool,
    t: Theme,
    accent: Color,
) -> El {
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
        if s.selected_assets.len() >= 2 {
            assets_section = assets_section.child(multi_select_action_bar(
                s,
                &handle.project,
                TreeSectionKind::Assets,
                s.selected_assets.len(),
                tips,
                t,
                accent,
                asset_danger,
            ));
        }
        if !assets_has_any {
            assets_section = assets_section.child(
                col()
                    .key("assets-empty-hint")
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

    assets_section
}

pub(super) fn render_outputs_section(
    s: &State,
    handle: &project::ProjectHandle,
    tips: bool,
    t: Theme,
    accent: Color,
) -> El {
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
            "Expand or collapse Outputs. Drop nested items here to move to root; right-click for New Folder or Delete Unlinked Outputs.",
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
        if s.selected_outputs.len() >= 2 {
            outputs_section = outputs_section.child(multi_select_action_bar(
                s,
                &handle.project,
                TreeSectionKind::Outputs,
                s.selected_outputs.len(),
                tips,
                t,
                accent,
                danger,
            ));
        }
        if !outputs_has_any {
            outputs_section = outputs_section.child(
                col()
                    .key("outputs-empty-hint")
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

    outputs_section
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
                    container = container.child(inline_rename_row(
                        s,
                        InlineRenameKeys {
                            row_key: format!("tree-asset-rename-{rel}"),
                            input_key: format!("tree-asset-rename-input-{rel}"),
                            ok_key: format!("tree-asset-rename-ok-{rel}"),
                            cancel_key: format!("tree-asset-rename-cancel-{rel}"),
                        },
                        InlineRenameLabels {
                            input_label: "Rename asset",
                            ok_label: "Save asset name",
                            ok_tooltip: "Confirm asset name (Enter)",
                        },
                        InlineRenameStyle::CardRow {
                            indent: item_indent,
                            mono: true,
                            leading_folder_icon: false,
                        },
                        tips,
                        t,
                        accent,
                        move |s| {
                            matches!(
                                &s.active_rename,
                                Some(ActiveRenameTarget::Asset {
                                    rel_path,
                                    from_preview: false,
                                }) if rel_path == &rel_blur
                            )
                        },
                        |s| s.commit_active_rename(),
                        |s| s.cancel_active_rename(),
                    ));
                    continue;
                }

                let rel_prev = rel.clone();
                let rel_cmd = rel.clone();
                let rel_shift = rel.clone();
                let rel_dbl = rel.clone();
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
                let is_multi = s.selected_assets.contains(rel);
                let is_single = s.is_tree_leaf_selected(
                    &TreeNavNode::AssetFile(rel.clone()),
                    &TreeSelection::AssetFile(rel.clone()),
                );
                let drag_item = s.drag_item_for_asset(rel);
                let drag_label = match &drag_item {
                    LigmaDragItem::MultiAssets { rel_paths } => {
                        format!("{} Assets", rel_paths.len())
                    }
                    _ => format!("Asset: {disp_name}"),
                };
                let hover_pos = match &s.drag_hover_target {
                    Some(DragHoverTarget::AssetRow { rel_path, pos }) if rel_path == rel => {
                        Some(*pos)
                    }
                    _ => None,
                };
                let asset_tip = format!(
                    "File: {rel} · Click to preview · Cmd/Ctrl+Click or Shift+Click to multi-select · Double-click to rename · Drag into folders or onto work items"
                );
                let mut asset_btn = tree_row_owned(
                    format!("tree-asset-{rel}"),
                    disp_name.clone(),
                    meta,
                    is_single || is_multi,
                    item_indent,
                    t,
                    accent,
                    move |s: &mut State| {
                        s.clear_multi_selection();
                        s.select_tree_node_with_nav(
                            TreeSelection::AssetFile(rel_prev.clone()),
                            TreeNavNode::AssetFile(rel_prev.clone()),
                        );
                    },
                )
                .grow(1.0)
                .min_w(0.0);
                if is_multi {
                    asset_btn = asset_btn
                        .fill(accent.alpha(0.20))
                        .border(1.0, accent.alpha(0.75));
                }
                let row_el = row()
                    .w_full()
                    .items_center()
                    .gap(4.0)
                    .child(
                        tip(
                            asset_btn
                                .on_press_with(Mods::CMD, move |s: &mut State| {
                                    s.toggle_select_asset(rel_cmd.clone());
                                })
                                .on_press_with(Mods::SHIFT, move |s: &mut State| {
                                    s.range_select_asset(rel_shift.clone());
                                })
                                .on_double_press(move |s: &mut State, tx: &mut Tx| {
                                    s.clear_multi_selection();
                                    s.begin_rename_asset_tx(rel_dbl.clone(), false, tx);
                                })
                                .drag_payload(drag_item)
                                .drag_preview_label(drag_label)
                                .on_payload_drag_end(|s: &mut State, _outcome, _tx: &mut Tx| {
                                    s.drag_hover_target = None;
                                })
                                .accepts_payload(|s: &State, payload| {
                                    payload.downcast_ref::<LigmaDragItem>().is_some_and(|d| {
                                        !s.dragged_entries_for_section(TreeSectionKind::Assets, d)
                                            .is_empty()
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
                                    move |s: &mut State,
                                          dragged: &LigmaDragItem,
                                          pt,
                                          _tx: &mut Tx| {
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
                                        if s.selected_assets.len() >= 2
                                            && s.selected_assets.contains(&rel_ctx)
                                        {
                                            let keys = s.selected_keys_in_visual_order(
                                                TreeSectionKind::Assets,
                                            );
                                            s.context_menu = Some(ContextMenuState {
                                                target: ContextMenuTarget::MultiSelection {
                                                    section: TreeSectionKind::Assets,
                                                    keys,
                                                },
                                                x: pos.x,
                                                y: pos.y,
                                            });
                                        } else {
                                            s.clear_multi_selection();
                                            s.context_menu = Some(ContextMenuState {
                                                target: ContextMenuTarget::Asset {
                                                    rel_path: rel_ctx.clone(),
                                                    from_preview: false,
                                                },
                                                x: pos.x,
                                                y: pos.y,
                                            });
                                        }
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
                    container = container.child(inline_rename_row(
                        s,
                        InlineRenameKeys {
                            row_key: format!("tree-output-rename-{out_key}"),
                            input_key: format!("tree-output-rename-input-{out_key}"),
                            ok_key: format!("tree-output-rename-ok-{out_key}"),
                            cancel_key: format!("tree-output-rename-cancel-{out_key}"),
                        },
                        InlineRenameLabels {
                            input_label: "Rename output",
                            ok_label: "Save output name",
                            ok_tooltip: "Confirm output name (Enter)",
                        },
                        InlineRenameStyle::CardRow {
                            indent: item_indent,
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
                                    source: RenameOutputSource::OutputsList,
                                    ..
                                }) if rel_path == &rel_blur
                            )
                        },
                        |s| s.commit_active_rename(),
                        |s| s.cancel_active_rename(),
                    ));
                    continue;
                }

                let rel_sel = rel.clone();
                let rel_cmd = rel.clone();
                let rel_shift = rel.clone();
                let key_cmd = out_key.clone();
                let key_shift = out_key.clone();
                let key_ctx = out_key.clone();
                let rel_ctx = rel.clone();
                let rel_dbl = rel.clone();
                let rec_ctx = rec_id.clone();
                let key_hov = out_key.clone();
                let key_drop = out_key.clone();
                let meta = sz.filter(|&b| b > 0).map(cache::format_bytes);
                let is_multi = s.selected_outputs.contains(out_key);
                let is_single = s.is_tree_leaf_selected(
                    &TreeNavNode::OutputFile(rel.clone()),
                    &TreeSelection::OutputFile(rel.clone()),
                );
                let drag_item = s.drag_item_for_output(out_key, rec_id.clone(), rel);
                let drag_label = match &drag_item {
                    LigmaDragItem::MultiOutputs { items } => format!("{} Outputs", items.len()),
                    _ => format!("Output: {disp_label}"),
                };
                let tip_str = if let Some(oid) = rec_id.as_deref()
                    && let Some(rec) = proj.output_record_by_id(oid)
                {
                    format!(
                        "Generated by: {} · Seed: {} · File: {rel}\nClick to preview · Cmd/Ctrl+Click or Shift+Click to multi-select · Double-click to rename · Drag into folders or onto work items",
                        rec.work_item_name, rec.work_item_snapshot.tuning.seed
                    )
                } else {
                    format!(
                        "File: {rel}\nClick to preview · Cmd/Ctrl+Click or Shift+Click to multi-select · Double-click to rename · Drag into folders or onto work items"
                    )
                };
                let hover_pos = match &s.drag_hover_target {
                    Some(DragHoverTarget::OutputRow { key, pos }) if key == out_key => Some(*pos),
                    _ => None,
                };
                let rel_del = rel.clone();
                let rec_del = rec_id.clone();
                let rec_restore = rec_id.clone();
                let mut out_btn = tree_row_owned(
                    format!("tree-output-{out_key}"),
                    disp_label.clone(),
                    meta,
                    is_single || is_multi,
                    item_indent,
                    t,
                    accent,
                    move |s: &mut State| {
                        s.clear_multi_selection();
                        s.select_tree_node_with_nav(
                            TreeSelection::OutputFile(rel_sel.clone()),
                            TreeNavNode::OutputFile(rel_sel.clone()),
                        );
                    },
                )
                .grow(1.0)
                .min_w(0.0);
                if is_multi {
                    out_btn = out_btn
                        .fill(accent.alpha(0.20))
                        .border(1.0, accent.alpha(0.75));
                }
                let mut out_row = row().w_full().items_center().gap(4.0).child(
                    tip(
                        out_btn
                            .on_press_with(Mods::CMD, move |s: &mut State| {
                                s.toggle_select_output(key_cmd.clone(), rel_cmd.clone());
                            })
                            .on_press_with(Mods::SHIFT, move |s: &mut State| {
                                s.range_select_output(key_shift.clone(), rel_shift.clone());
                            })
                            .on_double_press(move |s: &mut State, tx: &mut Tx| {
                                s.clear_multi_selection();
                                s.begin_rename_output_from_tx(
                                    rel_dbl.clone(),
                                    RenameOutputSource::OutputsList,
                                    tx,
                                );
                            })
                            .drag_payload(drag_item)
                            .drag_preview_label(drag_label)
                            .on_payload_drag_end(|s: &mut State, _outcome, _tx: &mut Tx| {
                                s.drag_hover_target = None;
                            })
                            .accepts_payload(|s: &State, payload| {
                                payload.downcast_ref::<LigmaDragItem>().is_some_and(|d| {
                                    !s.dragged_entries_for_section(TreeSectionKind::Outputs, d)
                                        .is_empty()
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
                                    if s.selected_outputs.len() >= 2
                                        && s.selected_outputs.contains(&key_ctx)
                                    {
                                        let keys = s.selected_keys_in_visual_order(
                                            TreeSectionKind::Outputs,
                                        );
                                        s.context_menu = Some(ContextMenuState {
                                            target: ContextMenuTarget::MultiSelection {
                                                section: TreeSectionKind::Outputs,
                                                keys,
                                            },
                                            x: pos.x,
                                            y: pos.y,
                                        });
                                    } else {
                                        s.clear_multi_selection();
                                        s.context_menu = Some(ContextMenuState {
                                            target: ContextMenuTarget::Output {
                                                rel_path: rel_ctx.clone(),
                                                output_record_id: rec_ctx.clone(),
                                                source: RenameOutputSource::OutputsList,
                                            },
                                            x: pos.x,
                                            y: pos.y,
                                        });
                                    }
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
fn multi_select_action_bar(
    s: &State,
    proj: &project::Project,
    section: TreeSectionKind,
    count: usize,
    tips: bool,
    t: Theme,
    accent: Color,
    danger: Color,
) -> El {
    let prefix = match section {
        TreeSectionKind::Assets => "assets",
        TreeSectionKind::Outputs => "outputs",
    };
    let dropdown_key = match section {
        TreeSectionKind::Assets => "move-selected-assets",
        TreeSectionKind::Outputs => "move-selected-outputs",
    };
    let dropdown_open = s.open_dropdown.as_deref() == Some(dropdown_key);

    let bar = row()
        .key(format!("{prefix}-multi-select-bar"))
        .w_full()
        .flex_wrap()
        .justify_between()
        .items_center()
        .gap(6.0)
        .px(8.0)
        .py(4.0)
        .radius(radius::SM)
        .fill(accent.alpha(0.10))
        .border(1.0, accent.alpha(0.35))
        .child(
            text(format!("{count} selected"))
                .font(type_::MONO_CAPTION)
                .color(accent),
        )
        .child(
            row()
                .items_center()
                .gap(4.0)
                .child(tip(
                    el().key(format!("{prefix}-move-selected-btn"))
                        .role("button")
                        .label(format!("Move {count} selected items to folder"))
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(6.0)
                        .py(2.0)
                        .radius(4.0)
                        .fill(if dropdown_open {
                            accent.alpha(0.24)
                        } else {
                            t.control_track
                        })
                        .hover_fill(accent.alpha(0.22))
                        .on_press(move |s: &mut State| {
                            if s.open_dropdown.as_deref() == Some(dropdown_key) {
                                s.open_dropdown = None;
                            } else {
                                s.open_dropdown = Some(dropdown_key.to_owned());
                            }
                        })
                        .child(
                            text(if dropdown_open {
                                "Move to... ▴"
                            } else {
                                "Move to... ▾"
                            })
                            .font(type_::MONO_CAPTION)
                            .color(accent),
                        ),
                    tips,
                    "Move all selected items into a folder (or drag any selected row directly onto a folder)",
                ))
                .child(tip(
                    el().key(format!("{prefix}-delete-selected-btn"))
                        .role("button")
                        .label(format!("Delete {count} selected items"))
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(6.0)
                        .py(2.0)
                        .radius(4.0)
                        .fill(danger.alpha(0.16))
                        .hover_fill(danger.alpha(0.30))
                        .on_press(move |s: &mut State| {
                            s.request_delete_selected(section);
                        })
                        .child(text("Delete").font(type_::MONO_CAPTION).color(danger)),
                    tips,
                    "Delete all selected items (opens a confirmation dialog first)",
                ))
                .child(tip(
                    el().key(format!("{prefix}-clear-selected-btn"))
                        .role("button")
                        .label("Clear selection")
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(6.0)
                        .py(2.0)
                        .radius(4.0)
                        .fill(t.control_track)
                        .hover_fill(t.hover)
                        .on_press(|s: &mut State| {
                            s.clear_multi_selection();
                        })
                        .child(
                            text("Clear")
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary),
                        ),
                    tips,
                    "Clear multi-selection (Esc)",
                )),
        );

    let mut wrapper = col().w_full().gap(4.0).child(bar);
    if dropdown_open {
        let keys = s.selected_keys_in_visual_order(section);
        let folders = proj.section_tree(section).ordered_folders_with_depth();
        let keys_root = keys.clone();
        let keys_new = keys.clone();

        let mut folder_list = col()
            .w_full()
            .max_h(160.0)
            .min_h(0.0)
            .scroll(ScrollSpec::default())
            .gap(2.0)
            .child(
                el().key(format!("{prefix}-move-opt-root"))
                    .role("button")
                    .label("Move to Root")
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .w_full()
                    .px(8.0)
                    .py(4.0)
                    .radius(4.0)
                    .hover_fill(t.hover)
                    .on_press(move |s: &mut State| {
                        s.move_selected_entries_into_folder(section, keys_root.clone(), None);
                    })
                    .child(
                        text(format!("{} (Root)", section.label()))
                            .font(type_::MONO_CAPTION)
                            .color(t.text),
                    ),
            );

        for (folder, depth) in folders {
            let fid = folder.id.clone();
            let keys_f = keys.clone();
            let indent_str = "  ".repeat(depth.min(6));
            let label = format!("{indent_str}{}", folder.name);
            folder_list = folder_list.child(
                el().key(format!("{prefix}-move-opt-{}", folder.id))
                    .role("button")
                    .label(format!("Move to folder {}", folder.name))
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .w_full()
                    .px(8.0)
                    .py(4.0)
                    .radius(4.0)
                    .hover_fill(t.hover)
                    .on_press(move |s: &mut State| {
                        s.move_selected_entries_into_folder(
                            section,
                            keys_f.clone(),
                            Some(fid.as_str()),
                        );
                    })
                    .child(
                        text(label)
                            .font(type_::MONO_CAPTION)
                            .color(t.text)
                            .truncate(),
                    ),
            );
        }

        let picker = col()
            .key(format!("{prefix}-move-selected-dropdown"))
            .w_full()
            .padding(6.0)
            .gap(4.0)
            .radius(radius::SM)
            .fill(t.card)
            .border(1.0, t.card_border)
            .child(folder_list)
            .child(hairline(t.separator))
            .child(
                el().key(format!("{prefix}-move-new-folder-btn"))
                    .role("button")
                    .label("New Folder with Selection")
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .w_full()
                    .px(8.0)
                    .py(4.0)
                    .radius(4.0)
                    .hover_fill(accent.alpha(0.16))
                    .on_press(move |s: &mut State, tx: &mut Tx| {
                        s.create_folder_with_selected_tx(section, keys_new.clone(), tx);
                    })
                    .child(
                        text("+ New Folder with Selection")
                            .font(type_::MONO_CAPTION)
                            .color(accent),
                    ),
            );
        wrapper = wrapper.child(picker);
    }

    wrapper
}
