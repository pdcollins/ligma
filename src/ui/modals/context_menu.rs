//! Right-click context menu overlay and item builders.

use rune::tok::{self, Theme, radius, type_};
use rune::{Color, Cursor, El, Tx, col, el, hairline, text};

use crate::project::{self, OrganizedEntry, TreeSectionKind};
use crate::workspace::TreeSelection;
use crate::{ContextMenuState, ContextMenuTarget, RenameOutputSource, State};

pub(crate) fn context_menu_overlay(
    s: &State,
    menu: &ContextMenuState,
    t: Theme,
    accent: Color,
) -> El {
    let menu_w = 216.0;
    let est_rows: usize = match &menu.target {
        ContextMenuTarget::WorkItem { .. } => 10,
        ContextMenuTarget::Output { .. } => 11,
        ContextMenuTarget::ReferenceInput { .. } => 4,
        ContextMenuTarget::PreviewArea => 2,
        ContextMenuTarget::Asset { .. } => 11,
        ContextMenuTarget::Folder { .. } => 11,
        ContextMenuTarget::SectionHeader { .. } => 4,
        ContextMenuTarget::HfModel { .. } => 5,
        ContextMenuTarget::ErrorReport { .. } => 3,
        ContextMenuTarget::MultiSelection { .. } => 5,
    };
    let menu_h = (est_rows as f32 * 30.0 + 18.0).clamp(64.0, 400.0);
    let left = menu.x.clamp(8.0, (s.window_size.0 - menu_w - 8.0).max(8.0));
    let top = menu.y.clamp(8.0, (s.window_size.1 - menu_h - 8.0).max(8.0));
    let danger = tok::accent(2, s.config.dark_mode);

    let card = match &menu.target {
        ContextMenuTarget::WorkItem { work_item_id } => {
            let Some(handle) = &s.active_project else {
                return el();
            };
            let Some((idx, item)) = handle
                .project
                .work_items
                .iter()
                .enumerate()
                .find(|(_, w)| w.id == *work_item_id)
            else {
                return el();
            };
            let report_key = s.report_key_for_work_item(&item.id);
            let has_report = report_key.is_some();
            let is_story = item.kind == project::WorkItemKind::Story;
            let edit_tuning_label = match item.kind {
                project::WorkItemKind::Story => "Edit Story Studio",
                project::WorkItemKind::CharacterDataset => "Edit Character Studio",
                project::WorkItemKind::LoraTrain => "Edit LoRA Trainer",
                project::WorkItemKind::VideoConcat => "Edit Video Concat",
                _ if item.is_video_post_process() => "Edit Video Post-Process",
                _ => "Edit Tuning",
            };
            let supports_variations = !matches!(
                item.kind,
                project::WorkItemKind::VideoConcat
                    | project::WorkItemKind::LoraTrain
                    | project::WorkItemKind::CharacterDataset
                    | project::WorkItemKind::Story
            ) && !item.is_video_post_process();
            let id_rename = item.id.clone();
            let id_run = item.id.clone();
            let id_vars = item.id.clone();
            let id_tuning = item.id.clone();
            let id_browse = item.id.clone();
            let id_report = report_key.unwrap_or_else(|| item.id.clone());

            let mut c = col()
                .key("work-item-context-menu")
                .w(menu_w)
                .padding(5.0)
                .gap(2.0)
                .radius(radius::MD)
                .fill(t.card)
                .border(1.0, t.card_border)
                .shadow(6.0, 18.0, t.shadow)
                .absolute(left, top)
                .child(context_menu_item_tx(
                    "ctx-rename",
                    "Rename",
                    t.text,
                    t.hover,
                    move |s, tx| s.begin_rename_work_item_tx(id_rename.clone(), tx),
                ))
                .child(context_menu_item(
                    "ctx-run-one",
                    if is_story {
                        "Generate Character (LLM)"
                    } else {
                        "Run This Item"
                    },
                    accent,
                    t.hover,
                    move |s| s.spawn_run_single_work_item(id_run.clone()),
                ));
            if supports_variations {
                c = c.child(context_menu_item(
                    "ctx-generate-variations",
                    "Generate Variations...",
                    t.text,
                    t.hover,
                    move |s| s.open_variations_modal(id_vars.clone()),
                ));
            }
            if !is_story {
                c = c.child(context_menu_item(
                    "ctx-enqueue",
                    "Add to Queue",
                    t.text,
                    t.hover,
                    move |s| {
                        s.context_menu = None;
                        s.enqueue_work_item(idx);
                    },
                ));
            }
            c = c
                .child(context_menu_item_tx(
                    "ctx-add-ref-file",
                    if is_story {
                        "Add Hero Reference..."
                    } else {
                        "Add Reference File..."
                    },
                    t.text,
                    t.hover,
                    move |s, tx| {
                        s.context_menu = None;
                        s.open_reference_file_picker(id_browse.clone(), tx);
                    },
                ))
                .child(context_menu_item(
                    "ctx-open-tuning",
                    edit_tuning_label,
                    t.text,
                    t.hover,
                    move |s| {
                        s.context_menu = None;
                        s.expanded_items.insert(id_tuning.clone());
                        s.select_tree_node(TreeSelection::WorkItemConfig(id_tuning.clone()));
                    },
                ))
                .child(context_menu_item(
                    "ctx-duplicate",
                    "Duplicate",
                    t.text,
                    t.hover,
                    move |s| {
                        s.context_menu = None;
                        s.duplicate_work_item(idx);
                    },
                ));

            if idx > 0 && !is_story {
                c = c.child(context_menu_item(
                    "ctx-chain-prev",
                    "Chain Previous Output",
                    t.text,
                    t.hover,
                    move |s| {
                        s.context_menu = None;
                        s.chain_previous_work_item(idx);
                    },
                ));
            }
            if has_report {
                c = c.child(context_menu_item(
                    "ctx-view-report",
                    "View Error Report",
                    danger,
                    t.hover,
                    move |s| s.show_work_item_report(&id_report),
                ));
            }
            c.child(hairline(t.separator)).child(context_menu_item(
                "ctx-delete",
                "Delete Work Item",
                danger,
                danger.alpha(0.18),
                move |s| {
                    s.context_menu = None;
                    s.delete_work_item(idx);
                },
            ))
        }
        ContextMenuTarget::Output {
            rel_path,
            output_record_id,
            source,
        } => {
            let from_preview = *source == RenameOutputSource::PreviewBar;
            let from_outputs_list = *source == RenameOutputSource::OutputsList;
            let rel_show = rel_path.clone();
            let rel_export = rel_path.clone();
            let rel_preview = rel_path.clone();
            let rel_rename = rel_path.clone();
            let out_key = output_record_id
                .clone()
                .unwrap_or_else(|| s.output_key_for_path(rel_path));
            let out_entry = OrganizedEntry::Item {
                key: out_key.clone(),
            };
            let parent_folder_id = s
                .active_project
                .as_ref()
                .and_then(|h| h.project.outputs_tree.parent_of_entry(&out_entry));

            let mut c = col()
                .key("output-context-menu")
                .w(menu_w)
                .padding(5.0)
                .gap(2.0)
                .radius(radius::MD)
                .fill(t.card)
                .border(1.0, t.card_border)
                .shadow(6.0, 18.0, t.shadow)
                .absolute(left, top);

            if !from_preview {
                c = c.child(context_menu_item(
                    "ctx-output-preview",
                    "Preview Output",
                    t.text,
                    t.hover,
                    move |s| {
                        s.context_menu = None;
                        s.select_tree_node(TreeSelection::OutputFile(rel_preview.clone()));
                    },
                ));
            }

            let rel_del = rel_path.clone();
            let rec_del = output_record_id.clone();
            let rename_src = source.clone();
            let is_video_file = matches!(
                std::path::Path::new(rel_path)
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.to_ascii_lowercase())
                    .as_deref(),
                Some("mp4" | "mov" | "mkv" | "webm" | "avi" | "m4v")
            );
            let is_lora_file = project::is_safetensors_path(rel_path);
            let is_image_file = project::is_image_path(rel_path);
            c = c.child(context_menu_item_tx(
                "ctx-output-rename",
                "Rename",
                t.text,
                t.hover,
                move |s, tx| {
                    s.begin_rename_output_from_tx(rel_rename.clone(), rename_src.clone(), tx)
                },
            ));
            if is_image_file {
                let ch_rel = rel_path.clone();
                let ch_rec_id = output_record_id.clone();
                c = c.child(context_menu_item(
                    "ctx-output-build-character",
                    "Build Character Dataset...",
                    accent,
                    accent.alpha(0.16),
                    move |s| {
                        s.create_character_dataset_from_output(ch_rel.clone(), ch_rec_id.clone())
                    },
                ));
            }
            if is_video_file {
                let pp_rel = rel_path.clone();
                let pp_rec_id = output_record_id.clone();
                c = c.child(context_menu_item(
                    "ctx-output-post-process",
                    "Post-Process Video...",
                    accent,
                    accent.alpha(0.16),
                    move |s| {
                        s.create_post_process_work_item_for_output(
                            pp_rel.clone(),
                            pp_rec_id.clone(),
                        )
                    },
                ));
            }
            if is_lora_file {
                let lora_rel = rel_path.clone();
                c = c.child(context_menu_item(
                    "ctx-output-use-lora",
                    "Use LoRA in New Image...",
                    accent,
                    accent.alpha(0.16),
                    move |s| s.create_image_work_item_for_lora(lora_rel.clone()),
                ));
            }
            c = c
                .child(context_menu_item(
                    "ctx-output-reveal",
                    "Show in File Browser",
                    t.text,
                    t.hover,
                    move |s| s.spawn_reveal_in_file_browser(rel_show.clone()),
                ))
                .child(context_menu_item_tx(
                    "ctx-output-export",
                    "Export to Location...",
                    accent,
                    t.hover,
                    move |s, tx| s.open_export_file_dialog(rel_export.clone(), tx),
                ));

            if from_outputs_list {
                let pf_new = parent_folder_id.clone();
                let entry_up = out_entry.clone();
                let entry_dn = out_entry.clone();
                let entry_root = out_entry.clone();
                c = c
                    .child(hairline(t.separator))
                    .child(context_menu_item_tx(
                        "ctx-output-new-folder",
                        "New Folder",
                        t.text,
                        t.hover,
                        move |s, tx| {
                            s.create_folder_and_rename_tx(
                                TreeSectionKind::Outputs,
                                pf_new.clone(),
                                tx,
                            )
                        },
                    ))
                    .child(context_menu_item(
                        "ctx-output-move-up",
                        "Move Up",
                        t.text,
                        t.hover,
                        move |s| {
                            s.reorder_section_entry(TreeSectionKind::Outputs, entry_up.clone(), -1);
                        },
                    ))
                    .child(context_menu_item(
                        "ctx-output-move-down",
                        "Move Down",
                        t.text,
                        t.hover,
                        move |s| {
                            s.reorder_section_entry(TreeSectionKind::Outputs, entry_dn.clone(), 1);
                        },
                    ));
                if parent_folder_id.is_some() {
                    c = c.child(context_menu_item(
                        "ctx-output-move-root",
                        "Move to Root",
                        t.text,
                        t.hover,
                        move |s| {
                            s.move_section_entry_to_root(
                                TreeSectionKind::Outputs,
                                entry_root.clone(),
                            );
                        },
                    ));
                }
            }

            if let Some(rec_id) = output_record_id.clone() {
                c = c.child(hairline(t.separator)).child(context_menu_item(
                    "ctx-output-restore",
                    "Restore Work Item(s)",
                    accent,
                    accent.alpha(0.16),
                    move |s| s.restore_work_item_from_output(rec_id.clone()),
                ));
            }
            c = c.child(hairline(t.separator)).child(context_menu_item(
                "ctx-output-delete",
                "Delete Output...",
                danger,
                danger.alpha(0.18),
                move |s| s.request_delete_output(rel_del.clone(), rec_del.clone()),
            ));
            if from_preview {
                c = c.child(hairline(t.separator)).child(context_menu_item(
                    "ctx-preview-toggle",
                    if s.config.preview_enabled {
                        "Disable Previews"
                    } else {
                        "Enable Previews"
                    },
                    t.text,
                    t.hover,
                    |s| s.toggle_preview_enabled(),
                ));
            }
            c
        }
        ContextMenuTarget::ReferenceInput {
            work_item_id,
            input_idx,
            rel_path,
            is_audio,
        } => {
            let id_prev = work_item_id.clone();
            let id_rm = work_item_id.clone();
            let idx_copy = *input_idx;
            let is_audio_copy = *is_audio;

            let mut c = col()
                .key("ref-context-menu")
                .w(menu_w)
                .padding(5.0)
                .gap(2.0)
                .radius(radius::MD)
                .fill(t.card)
                .border(1.0, t.card_border)
                .shadow(6.0, 18.0, t.shadow)
                .absolute(left, top)
                .child(context_menu_item(
                    "ctx-ref-preview",
                    "Preview Reference",
                    t.text,
                    t.hover,
                    move |s| {
                        s.context_menu = None;
                        if is_audio_copy {
                            s.select_tree_node(TreeSelection::WorkItemAudioInput {
                                work_item_id: id_prev.clone(),
                                input_idx: idx_copy,
                            });
                        } else {
                            s.select_tree_node(TreeSelection::WorkItemInput {
                                work_item_id: id_prev.clone(),
                                input_idx: idx_copy,
                            });
                        }
                    },
                ));

            if let Some(rel) = rel_path.clone() {
                let rel_exp = rel.clone();
                c = c
                    .child(context_menu_item(
                        "ctx-ref-reveal",
                        "Show in File Browser",
                        t.text,
                        t.hover,
                        move |s| s.spawn_reveal_in_file_browser(rel.clone()),
                    ))
                    .child(context_menu_item_tx(
                        "ctx-ref-export",
                        "Export to Location...",
                        accent,
                        t.hover,
                        move |s, tx| s.open_export_file_dialog(rel_exp.clone(), tx),
                    ));
            }

            c.child(hairline(t.separator)).child(context_menu_item(
                "ctx-ref-remove",
                "Remove Reference",
                danger,
                danger.alpha(0.18),
                move |s| {
                    s.context_menu = None;
                    if let Some(h) = s.active_project.as_mut()
                        && let Some(wi) = h.project.work_items.iter_mut().find(|w| w.id == id_rm)
                    {
                        if is_audio_copy {
                            if idx_copy < wi.audio.inputs.len() {
                                wi.audio.remove_input(idx_copy);
                                s.sync_json_editor_from_selection();
                                s.mark_project_dirty();
                                s.spawn_save_project();
                                s.spawn_prune_provenance_and_rescan();
                            }
                        } else if idx_copy < wi.inputs.len() {
                            wi.remove_input(idx_copy);
                            s.sync_json_editor_from_selection();
                            s.mark_project_dirty();
                            s.spawn_save_project();
                            s.spawn_prune_provenance_and_rescan();
                        }
                    }
                },
            ))
        }
        ContextMenuTarget::Asset {
            rel_path,
            from_preview,
        } => {
            let from_prev = *from_preview;
            let rel_prev = rel_path.clone();
            let rel_rename = rel_path.clone();
            let rel_add = rel_path.clone();
            let rel_show = rel_path.clone();
            let rel_export = rel_path.clone();
            let rel_del = rel_path.clone();
            let asset_entry = OrganizedEntry::Item {
                key: rel_path.clone(),
            };
            let parent_folder_id = s
                .active_project
                .as_ref()
                .and_then(|h| h.project.assets_tree.parent_of_entry(&asset_entry));

            let mut c = col()
                .key("asset-context-menu")
                .w(menu_w)
                .padding(5.0)
                .gap(2.0)
                .radius(radius::MD)
                .fill(t.card)
                .border(1.0, t.card_border)
                .shadow(6.0, 18.0, t.shadow)
                .absolute(left, top);
            if !from_prev {
                c = c.child(context_menu_item(
                    "ctx-asset-preview",
                    "Preview Asset",
                    t.text,
                    t.hover,
                    move |s| {
                        s.context_menu = None;
                        s.select_tree_node(TreeSelection::AssetFile(rel_prev.clone()));
                    },
                ));
            }
            let is_video_asset = matches!(
                std::path::Path::new(rel_path)
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.to_ascii_lowercase())
                    .as_deref(),
                Some("mp4" | "mov" | "mkv" | "webm" | "avi" | "m4v")
            );
            c = c
                .child(context_menu_item_tx(
                    "ctx-asset-rename",
                    "Rename",
                    t.text,
                    t.hover,
                    move |s, tx| s.begin_rename_asset_tx(rel_rename.clone(), from_prev, tx),
                ))
                .child(context_menu_item(
                    "ctx-asset-attach",
                    "Add to Selected Work Item",
                    t.text,
                    t.hover,
                    move |s| {
                        s.context_menu = None;
                        s.add_asset_to_selected_work_item(rel_add.clone());
                    },
                ));
            if is_video_asset {
                let pp_rel = rel_path.clone();
                c = c.child(context_menu_item(
                    "ctx-asset-post-process",
                    "Post-Process Video...",
                    accent,
                    accent.alpha(0.16),
                    move |s| s.create_post_process_work_item_for_asset(pp_rel.clone()),
                ));
            }
            if project::is_image_path(rel_path) {
                let ch_rel = rel_path.clone();
                c = c.child(context_menu_item(
                    "ctx-asset-build-character",
                    "Build Character Dataset...",
                    accent,
                    accent.alpha(0.16),
                    move |s| s.create_character_dataset_from_asset(ch_rel.clone()),
                ));
            }
            c = c
                .child(context_menu_item(
                    "ctx-asset-reveal",
                    "Show in File Browser",
                    t.text,
                    t.hover,
                    move |s| s.spawn_reveal_in_file_browser(rel_show.clone()),
                ))
                .child(context_menu_item_tx(
                    "ctx-asset-export",
                    "Export to Location...",
                    accent,
                    t.hover,
                    move |s, tx| s.open_export_file_dialog(rel_export.clone(), tx),
                ));
            if !from_prev {
                let pf_new = parent_folder_id.clone();
                let entry_up = asset_entry.clone();
                let entry_dn = asset_entry.clone();
                let entry_root = asset_entry.clone();
                c = c
                    .child(hairline(t.separator))
                    .child(context_menu_item_tx(
                        "ctx-asset-new-folder",
                        "New Folder",
                        t.text,
                        t.hover,
                        move |s, tx| {
                            s.create_folder_and_rename_tx(
                                TreeSectionKind::Assets,
                                pf_new.clone(),
                                tx,
                            )
                        },
                    ))
                    .child(context_menu_item(
                        "ctx-asset-move-up",
                        "Move Up",
                        t.text,
                        t.hover,
                        move |s| {
                            s.reorder_section_entry(TreeSectionKind::Assets, entry_up.clone(), -1);
                        },
                    ))
                    .child(context_menu_item(
                        "ctx-asset-move-down",
                        "Move Down",
                        t.text,
                        t.hover,
                        move |s| {
                            s.reorder_section_entry(TreeSectionKind::Assets, entry_dn.clone(), 1);
                        },
                    ));
                if parent_folder_id.is_some() {
                    c = c.child(context_menu_item(
                        "ctx-asset-move-root",
                        "Move to Root",
                        t.text,
                        t.hover,
                        move |s| {
                            s.move_section_entry_to_root(
                                TreeSectionKind::Assets,
                                entry_root.clone(),
                            );
                        },
                    ));
                }
            }
            c = c.child(hairline(t.separator)).child(context_menu_item(
                "ctx-asset-delete",
                "Delete Asset Copy...",
                danger,
                danger.alpha(0.18),
                move |s| s.request_delete_asset(rel_del.clone()),
            ));
            if from_prev {
                c = c.child(hairline(t.separator)).child(context_menu_item(
                    "ctx-preview-toggle",
                    if s.config.preview_enabled {
                        "Disable Previews"
                    } else {
                        "Enable Previews"
                    },
                    t.text,
                    t.hover,
                    |s| s.toggle_preview_enabled(),
                ));
            }
            c
        }
        ContextMenuTarget::Folder { section, folder_id } => {
            let sec = *section;
            let fid_sub = folder_id.clone();
            let fid_ren = folder_id.clone();
            let fid_add = folder_id.clone();
            let fid_del = folder_id.clone();
            let fid_exp = folder_id.clone();
            let fid_col = folder_id.clone();
            let folder_entry = OrganizedEntry::Folder {
                id: folder_id.clone(),
            };
            let (is_nested, has_sub) = s
                .active_project
                .as_ref()
                .map(|h| {
                    let tree = h.project.section_tree(sec);
                    (
                        tree.parent_of_entry(&folder_entry).is_some(),
                        tree.has_subfolders(folder_id),
                    )
                })
                .unwrap_or((false, false));

            let mut c = col()
                .key("folder-context-menu")
                .w(menu_w)
                .padding(5.0)
                .gap(2.0)
                .radius(radius::MD)
                .fill(t.card)
                .border(1.0, t.card_border)
                .shadow(6.0, 18.0, t.shadow)
                .absolute(left, top)
                .child(context_menu_item_tx(
                    "ctx-folder-new-subfolder",
                    "New Subfolder",
                    accent,
                    t.hover,
                    move |s, tx| s.create_folder_and_rename_tx(sec, Some(fid_sub.clone()), tx),
                ))
                .child(context_menu_item_tx(
                    "ctx-folder-rename",
                    "Rename Folder...",
                    t.text,
                    t.hover,
                    move |s, tx| s.begin_rename_folder_tx(sec, fid_ren.clone(), tx),
                ));
            if sec == TreeSectionKind::Assets {
                c = c.child(context_menu_item_tx(
                    "ctx-folder-add-asset",
                    "Add Reference Here...",
                    t.text,
                    t.hover,
                    move |s, tx| s.open_add_asset_file_dialog_in_folder(Some(fid_add.clone()), tx),
                ));
            }
            let fid_lora = folder_id.clone();
            c = c.child(context_menu_item(
                "ctx-folder-train-lora",
                "Train LoRA from Folder...",
                accent,
                accent.alpha(0.16),
                move |s| s.create_lora_from_folder(sec, fid_lora.clone()),
            ));
            let entry_up = folder_entry.clone();
            let entry_dn = folder_entry.clone();
            let entry_root = folder_entry.clone();
            c = c
                .child(hairline(t.separator))
                .child(context_menu_item(
                    "ctx-folder-move-up",
                    "Move Up",
                    t.text,
                    t.hover,
                    move |s| {
                        s.reorder_section_entry(sec, entry_up.clone(), -1);
                    },
                ))
                .child(context_menu_item(
                    "ctx-folder-move-down",
                    "Move Down",
                    t.text,
                    t.hover,
                    move |s| {
                        s.reorder_section_entry(sec, entry_dn.clone(), 1);
                    },
                ));
            if is_nested {
                c = c.child(context_menu_item(
                    "ctx-folder-move-root",
                    "Move to Root",
                    t.text,
                    t.hover,
                    move |s| s.move_section_entry_to_root(sec, entry_root.clone()),
                ));
            }
            if has_sub {
                c = c
                    .child(hairline(t.separator))
                    .child(context_menu_item(
                        "ctx-folder-expand-all",
                        "Expand All Subfolders",
                        t.text,
                        t.hover,
                        move |s| s.set_all_folders_collapsed(sec, Some(&fid_exp), false),
                    ))
                    .child(context_menu_item(
                        "ctx-folder-collapse-all",
                        "Collapse All Subfolders",
                        t.text,
                        t.hover,
                        move |s| s.set_all_folders_collapsed(sec, Some(&fid_col), true),
                    ));
            }
            c = c.child(hairline(t.separator));
            if sec == TreeSectionKind::Outputs {
                let fid_unlinked = folder_id.clone();
                c = c.child(context_menu_item(
                    "ctx-folder-delete-unlinked",
                    "Delete Unlinked Outputs...",
                    danger,
                    danger.alpha(0.18),
                    move |s| s.request_delete_unlinked_outputs(Some(fid_unlinked.clone())),
                ));
            }
            c.child(context_menu_item(
                "ctx-folder-delete",
                "Delete Folder...",
                danger,
                danger.alpha(0.18),
                move |s| s.request_delete_folder(sec, fid_del.clone()),
            ))
        }
        ContextMenuTarget::SectionHeader { section } => {
            let sec = *section;
            let has_folders = s
                .active_project
                .as_ref()
                .is_some_and(|h| !h.project.section_tree(sec).folders.is_empty());
            let mut c = col()
                .key("section-context-menu")
                .w(menu_w)
                .padding(5.0)
                .gap(2.0)
                .radius(radius::MD)
                .fill(t.card)
                .border(1.0, t.card_border)
                .shadow(6.0, 18.0, t.shadow)
                .absolute(left, top)
                .child(context_menu_item_tx(
                    "ctx-section-new-folder",
                    "New Folder",
                    accent,
                    t.hover,
                    move |s, tx| s.create_folder_and_rename_tx(sec, None, tx),
                ));
            if sec == TreeSectionKind::Assets {
                c = c.child(context_menu_item_tx(
                    "ctx-section-add-asset",
                    "Add Reference...",
                    t.text,
                    t.hover,
                    |s, tx| s.open_add_asset_file_dialog(tx),
                ));
            }
            if has_folders {
                c = c
                    .child(hairline(t.separator))
                    .child(context_menu_item(
                        "ctx-section-expand-all",
                        "Expand All Folders",
                        t.text,
                        t.hover,
                        move |s| s.set_all_folders_collapsed(sec, None, false),
                    ))
                    .child(context_menu_item(
                        "ctx-section-collapse-all",
                        "Collapse All Folders",
                        t.text,
                        t.hover,
                        move |s| s.set_all_folders_collapsed(sec, None, true),
                    ));
            }
            if sec == TreeSectionKind::Outputs {
                c = c.child(hairline(t.separator)).child(context_menu_item(
                    "ctx-section-delete-unlinked",
                    "Delete Unlinked Outputs...",
                    danger,
                    danger.alpha(0.18),
                    |s| s.request_delete_unlinked_outputs(None),
                ));
            }
            c
        }
        ContextMenuTarget::HfModel {
            repo_id,
            cached_model,
        } => {
            let repo_open = repo_id.clone();
            let repo_inspect = repo_id.clone();
            let is_cached_ctx = cached_model.is_some();
            let local_cache_path = cached_model
                .as_ref()
                .map(|m| m.path.clone())
                .or_else(|| {
                    s.hf_cached_models
                        .iter()
                        .find(|m| m.repo_id == *repo_id)
                        .map(|m| m.path.clone())
                })
                .filter(|p| !p.as_os_str().is_empty());
            let mut c = col()
                .key("hf-model-context-menu")
                .w(menu_w)
                .padding(5.0)
                .gap(2.0)
                .radius(radius::MD)
                .fill(t.card)
                .border(1.0, t.card_border)
                .shadow(6.0, 18.0, t.shadow)
                .absolute(left, top)
                .child(context_menu_item(
                    "ctx-hf-inspect-variants",
                    "Inspect Variants & Sizes",
                    t.text,
                    t.hover,
                    move |s| {
                        s.context_menu = None;
                        if is_cached_ctx {
                            s.inspect_cached_hf_repo_variants(repo_inspect.clone());
                        } else {
                            s.toggle_expand_hf_repo(repo_inspect.clone());
                        }
                    },
                ));
            if let Some(local_path) = local_cache_path {
                c = c.child(context_menu_item(
                    "ctx-hf-show-file-browser",
                    "Show in File Browser",
                    t.text,
                    t.hover,
                    move |s| s.spawn_reveal_abs_path_in_file_browser(local_path.clone()),
                ));
            }
            c = c.child(context_menu_item(
                "ctx-hf-show-browser",
                "Show in Web Browser",
                accent,
                t.hover,
                move |s| s.open_hf_model_in_browser(&repo_open),
            ));
            if let Some(model) = cached_model.clone() {
                c = c.child(hairline(t.separator)).child(context_menu_item(
                    "ctx-hf-delete-cache",
                    "Delete Entire Repo from Cache...",
                    danger,
                    danger.alpha(0.18),
                    move |s| {
                        s.context_menu = None;
                        s.hf_confirm_delete = Some((*model).clone());
                    },
                ));
            }
            c
        }
        ContextMenuTarget::PreviewArea => col()
            .key("preview-area-context-menu")
            .w(menu_w)
            .padding(5.0)
            .gap(2.0)
            .radius(radius::MD)
            .fill(t.card)
            .border(1.0, t.card_border)
            .shadow(6.0, 18.0, t.shadow)
            .absolute(left, top)
            .child(context_menu_item(
                "ctx-preview-toggle",
                if s.config.preview_enabled {
                    "Disable Previews"
                } else {
                    "Enable Previews"
                },
                t.text,
                t.hover,
                |s| s.toggle_preview_enabled(),
            )),
        ContextMenuTarget::ErrorReport { work_item_id } => {
            let report_opt = s.work_item_reports.get(work_item_id).cloned().or_else(|| {
                if let crate::workspace::PreviewContent::Report(r) = &s.preview
                    && r.work_item_id == *work_item_id
                {
                    Some(r.clone())
                } else {
                    None
                }
            });
            let Some(report) = report_opt else {
                return el();
            };
            let copy_body = report.formatted_text();
            let export_rep = report.clone();
            let view_id = work_item_id.clone();

            col()
                .key("error-report-context-menu")
                .w(menu_w)
                .padding(5.0)
                .gap(2.0)
                .radius(radius::MD)
                .fill(t.card)
                .border(1.0, t.card_border)
                .shadow(6.0, 18.0, t.shadow)
                .absolute(left, top)
                .child(context_menu_item(
                    "ctx-report-view",
                    "View Error Report",
                    t.text,
                    t.hover,
                    move |s| s.show_work_item_report(&view_id),
                ))
                .child(context_menu_item_tx(
                    "ctx-report-copy",
                    "Copy Error Report",
                    t.text,
                    t.hover,
                    move |s, tx| {
                        s.context_menu = None;
                        tx.copy(copy_body.clone());
                        s.status_text = "Copied error report to clipboard".to_owned();
                    },
                ))
                .child(context_menu_item_tx(
                    "ctx-report-export",
                    "Export Error Report...",
                    accent,
                    t.hover,
                    move |s, tx| s.export_error_report(export_rep.clone(), tx),
                ))
        }
        ContextMenuTarget::MultiSelection { section, keys } => {
            let sec = *section;
            let count = keys.len();
            let keys_new = keys.clone();
            let keys_lora = keys.clone();
            let keys_root = keys.clone();
            let any_nested = s.active_project.as_ref().is_some_and(|h| {
                let tree = h.project.section_tree(sec);
                keys.iter().any(|k| {
                    tree.parent_of_entry(&OrganizedEntry::Item { key: k.clone() })
                        .is_some()
                })
            });
            let del_label = format!("Delete {count} Selected...");
            let mut c = col()
                .key("multi-select-context-menu")
                .w(menu_w)
                .padding(5.0)
                .gap(2.0)
                .radius(radius::MD)
                .fill(t.card)
                .border(1.0, t.card_border)
                .shadow(6.0, 18.0, t.shadow)
                .absolute(left, top)
                .child(context_menu_item_tx(
                    "ctx-multi-new-folder",
                    "New Folder with Selection",
                    accent,
                    accent.alpha(0.16),
                    move |s, tx| {
                        s.create_folder_with_selected_tx(sec, keys_new.clone(), tx);
                    },
                ))
                .child(context_menu_item(
                    "ctx-multi-train-lora",
                    "Train LoRA from Selected...",
                    accent,
                    accent.alpha(0.16),
                    move |s| {
                        s.create_lora_from_selection(sec, keys_lora.clone());
                    },
                ));
            if any_nested {
                c = c.child(context_menu_item(
                    "ctx-multi-move-root",
                    "Move Selected to Root",
                    t.text,
                    t.hover,
                    move |s| {
                        s.move_selected_entries_into_folder(sec, keys_root.clone(), None);
                    },
                ));
            }
            c = c
                .child(context_menu_item(
                    "ctx-multi-clear",
                    "Clear Selection",
                    t.text,
                    t.hover,
                    |s| {
                        s.context_menu = None;
                        s.clear_multi_selection();
                    },
                ))
                .child(hairline(t.separator))
                .child(
                    el().key("ctx-multi-delete")
                        .role("button")
                        .label(del_label.clone())
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .w_full()
                        .px(8.0)
                        .py(5.0)
                        .radius(4.0)
                        .hover_fill(danger.alpha(0.18))
                        .on_press(move |s: &mut State| {
                            s.request_delete_selected(sec);
                        })
                        .child(text(del_label).font(type_::LABEL).color(danger)),
                );
            c
        }
    };

    el().key("context-menu-backdrop")
        .w_full()
        .h_full()
        .absolute(0.0, 0.0)
        .on_press(|s: &mut State| s.context_menu = None)
        .child(card)
}

fn context_menu_item<F>(
    key: &'static str,
    label_text: &'static str,
    text_color: Color,
    hover_bg: Color,
    on_press: F,
) -> El
where
    F: Fn(&mut State) + 'static,
{
    el().key(key)
        .role("button")
        .label(label_text)
        .focusable(true)
        .cursor(Cursor::Pointer)
        .w_full()
        .px(8.0)
        .py(5.0)
        .radius(4.0)
        .hover_fill(hover_bg)
        .on_press(on_press)
        .child(text(label_text).font(type_::LABEL).color(text_color))
}

fn context_menu_item_tx<F>(
    key: &'static str,
    label_text: &'static str,
    text_color: Color,
    hover_bg: Color,
    on_press: F,
) -> El
where
    F: Fn(&mut State, &mut Tx) + 'static,
{
    el().key(key)
        .role("button")
        .label(label_text)
        .focusable(true)
        .cursor(Cursor::Pointer)
        .w_full()
        .px(8.0)
        .py(5.0)
        .radius(4.0)
        .hover_fill(hover_bg)
        .on_press(on_press)
        .child(text(label_text).font(type_::LABEL).color(text_color))
}
