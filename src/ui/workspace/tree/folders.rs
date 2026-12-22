//! Virtual folder rows, recursive stats, and drag-and-drop indicators for the workspace tree.

use std::collections::BTreeMap;
use std::path::PathBuf;

use rune::tok::{Theme, radius, type_};
use rune::{Color, Cursor, El, PayloadHoverPhase, PointerPress, Tx, col, el, icon, row, text};

use super::{InlineRenameKeys, InlineRenameLabels, InlineRenameStyle, inline_rename_row};
use crate::hf::cache;
use crate::icons::ICON_FOLDER;
use crate::project::{self, OrganizedEntry, TreeSectionKind};
use crate::ui::widgets::tip;
use crate::workspace::TreeNavNode;
use crate::{
    ActiveRenameTarget, ContextMenuState, ContextMenuTarget, DragHoverTarget, DropPosition,
    LigmaDragItem, State,
};

pub(super) fn with_drop_indicator(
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

pub(super) fn folder_drop_position(pt: Option<rune::PointerEvent>) -> DropPosition {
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

pub(super) fn item_drop_position(pt: Option<rune::PointerEvent>) -> DropPosition {
    if let Some(p) = pt
        && p.h > 1.0
        && p.y >= p.h * 0.5
    {
        DropPosition::After
    } else {
        DropPosition::Before
    }
}

pub(super) fn folder_recursive_stats(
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
pub(super) fn build_folder_row(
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
        return inline_rename_row(
            s,
            InlineRenameKeys {
                row_key: format!("{key_prefix}-rename-{fid}"),
                input_key: format!("{key_prefix}-rename-input-{fid}"),
                ok_key: format!("{key_prefix}-rename-ok-{fid}"),
                cancel_key: format!("{key_prefix}-rename-cancel-{fid}"),
            },
            InlineRenameLabels {
                input_label: "Rename folder",
                ok_label: "Save folder name",
                ok_tooltip: "Confirm folder name (Enter)",
            },
            InlineRenameStyle::CardRow {
                indent,
                mono: false,
                leading_folder_icon: true,
            },
            tips,
            t,
            accent,
            move |s| {
                matches!(
                    &s.active_rename,
                    Some(ActiveRenameTarget::Folder {
                        section: rsec,
                        folder_id: rfid,
                    }) if *rsec == section && rfid == &fid_blur
                )
            },
            |s| s.commit_active_rename(),
            |s| s.cancel_active_rename(),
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
