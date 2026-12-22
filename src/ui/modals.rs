//! Modal dialogs and right-click context menu overlays.

use std::path::PathBuf;

use rune::tok::{self, Theme, motion, radius, type_};
use rune::{
    Color, Cursor, El, FileDialogOptions, ScrollSpec, Tx, col, el, hairline, icon, row,
    secret_input, text,
};

use crate::hardware::WarningSeverity;
use crate::hf::auth::HfAuthState;
use crate::hf::cache::{self, CachedModel, ModelCategory};
use crate::hf::hub::DownloadState;
use crate::icons::{ICON_APP_L, ICON_FOLDER};
use crate::project::{self, OrganizedEntry, TreeSectionKind};
use crate::ui::widgets::{field_input, primary_button, secondary_button, secondary_button_tx, tip};
use crate::workspace::TreeSelection;
use crate::{
    ContextMenuState, ContextMenuTarget, DeleteAssetConfirmState, DeleteFolderConfirmState,
    DeleteHfVariantConfirmState, DeleteOutputConfirmState, DeleteProjectConfirmState,
    DeleteWorkItemConfirmState, GenerateVariationsModalState, ModelChangeConfirmState,
    PreflightPromptState, RenameOutputSource, RestoreOutputModalState, State,
    default_projects_parent_dir,
};

pub(crate) fn delete_project_confirm_modal(
    confirm: &DeleteProjectConfirmState,
    dark: bool,
    tips: bool,
    t: Theme,
    accent: Color,
) -> El {
    let danger = tok::accent(2, dark);
    let name_exp = confirm.name.clone();
    let path_exp = confirm.path.clone();

    let dialog = col()
        .key("delete-project-confirm-modal")
        .w(480.0)
        .padding(18.0)
        .gap(12.0)
        .radius(radius::LG)
        .fill(t.card)
        .border(1.0, danger.alpha(0.55))
        .shadow(10.0, 28.0, t.shadow)
        .child(
            text(format!("Delete Project \"{}\"?", confirm.name))
                .font(type_::TITLE)
                .color(danger),
        )
        .child(
            text(format!(
                "This will permanently delete the project folder `{}` (including all prompts, assets, and outputs) from disk and unlink it from ligma.",
                confirm.path.display()
            ))
            .font(type_::BODY)
            .color(t.text)
            .wrap(),
        )
        .child(
            text("If you only want to remove it from the Linked Projects list without deleting files, use the Unlink button instead. Or export a portable .ligma-bundle backup first.")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        )
        .child(
            row()
                .w_full()
                .justify_end()
                .flex_wrap()
                .gap(8.0)
                .child(tip(
                    secondary_button(
                        "delete-project-cancel",
                        "Cancel",
                        t,
                        accent,
                        |s: &mut State| s.delete_project_confirm = None,
                    ),
                    tips,
                    "Cancel without deleting any files",
                ))
                .child(tip(
                    secondary_button_tx(
                        "delete-project-export-then-del",
                        "Export Bundle & Delete",
                        t,
                        accent,
                        move |s: &mut State, tx: &mut Tx| {
                            s.export_bundle_then_delete_project(
                                name_exp.clone(),
                                path_exp.clone(),
                                tx,
                            );
                        },
                    ),
                    tips,
                    "Choose where to save a .ligma-bundle backup archive first, then delete the project folder and unlink it",
                ))
                .child(tip(
                    primary_button(
                        "delete-project-confirm",
                        "Delete Project",
                        danger,
                        Color::WHITE,
                        |s: &mut State| {
                            if let Some(c) = s.delete_project_confirm.clone() {
                                s.execute_delete_project(c.path);
                            }
                        },
                    ),
                    tips,
                    "Permanently delete the project directory from disk and remove it from Linked Projects",
                )),
        );

    col()
        .key("delete-project-confirm-backdrop")
        .w_full()
        .h_full()
        .center()
        .absolute(0.0, 0.0)
        .fill(Color::srgba(0x00000073))
        .child(dialog)
}

pub(crate) fn delete_work_item_confirm_modal(
    confirm: &DeleteWorkItemConfirmState,
    dark: bool,
    t: Theme,
    accent: Color,
) -> El {
    let danger = tok::accent(2, dark);
    let deps_list = confirm.dependent_names.join(", ");

    let dialog = col()
        .key("delete-wi-confirm-modal")
        .w(460.0)
        .padding(18.0)
        .gap(12.0)
        .radius(radius::LG)
        .fill(t.card)
        .border(1.0, danger.alpha(0.55))
        .shadow(10.0, 28.0, t.shadow)
        .child(
            text(format!("Delete \"{}\" and Dependents?", confirm.work_item_name))
                .font(type_::TITLE)
                .color(danger),
        )
        .child(
            text(format!(
                "The following {} dependent work item(s) rely on \"{}\" as an input and will also be cleared:",
                confirm.dependent_names.len(),
                confirm.work_item_name
            ))
            .font(type_::BODY)
            .color(t.text)
            .wrap(),
        )
        .child(
            col()
                .w_full()
                .padding(10.0)
                .radius(radius::SM)
                .fill(danger.alpha(0.10))
                .border(1.0, danger.alpha(0.30))
                .child(
                    text(deps_list)
                        .font(type_::MONO_CAPTION)
                        .color(t.text)
                        .wrap(),
                ),
        )
        .child(
            text("Note: Previously generated files in Outputs are kept intact — you can restore any of these work items from Outputs later if needed.")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        )
        .child(
            row()
                .w_full()
                .justify_end()
                .gap(8.0)
                .child(secondary_button(
                    "delete-wi-cancel",
                    "Cancel",
                    t,
                    accent,
                    |s: &mut State| s.delete_work_item_confirm = None,
                ))
                .child(primary_button(
                    "delete-wi-confirm",
                    "Delete All",
                    danger,
                    Color::WHITE,
                    |s: &mut State| s.confirm_delete_work_item_cascade(),
                )),
        );

    col()
        .key("delete-wi-confirm-backdrop")
        .w_full()
        .h_full()
        .center()
        .absolute(0.0, 0.0)
        .fill(Color::srgba(0x00000073))
        .child(dialog)
}

pub(crate) fn delete_output_confirm_modal(
    confirm: &DeleteOutputConfirmState,
    dark: bool,
    t: Theme,
    accent: Color,
) -> El {
    let danger = tok::accent(2, dark);
    let dont_ask = confirm.dont_ask_again;

    let dialog = col()
        .key("delete-output-confirm-modal")
        .w(440.0)
        .padding(18.0)
        .gap(12.0)
        .radius(radius::LG)
        .fill(t.card)
        .border(1.0, danger.alpha(0.5))
        .shadow(10.0, 28.0, t.shadow)
        .child(
            text("Delete Generated Output?")
                .font(type_::TITLE)
                .color(danger),
        )
        .child(
            text(format!(
                "Permanently delete `{}` from disk and remove it from Outputs history?",
                confirm.rel_path
            ))
            .font(type_::BODY)
            .color(t.text)
            .wrap(),
        )
        .child(
            text("Any work item using this output as a reference keeps its preserved copy; the producing work item will show Output: n/a until regenerated.")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        )
        .child(
            row()
                .key("delete-output-dont-ask-row")
                .items_center()
                .gap(8.0)
                .cursor(Cursor::Pointer)
                .on_press(|s: &mut State| {
                    if let Some(c) = s.delete_output_confirm.as_mut() {
                        c.dont_ask_again = !c.dont_ask_again;
                    }
                })
                .child(
                    el().size(16.0, 16.0)
                        .radius(4.0)
                        .center()
                        .fill(if dont_ask { accent } else { t.control_off })
                        .border(1.0, t.card_border)
                        .child(
                            text(if dont_ask { "✓" } else { "" })
                                .font(type_::MONO_CAPTION)
                                .color(Color::WHITE),
                        ),
                )
                .child(
                    text("Don't ask again (can be re-enabled in Settings)")
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary),
                ),
        )
        .child(
            row()
                .w_full()
                .justify_end()
                .gap(8.0)
                .child(secondary_button(
                    "delete-output-cancel",
                    "Cancel",
                    t,
                    accent,
                    |s: &mut State| s.delete_output_confirm = None,
                ))
                .child(primary_button(
                    "delete-output-confirm",
                    "Delete Output",
                    danger,
                    Color::WHITE,
                    |s: &mut State| {
                        if let Some(c) = s.delete_output_confirm.clone() {
                            s.execute_delete_output(
                                c.rel_path,
                                c.output_record_id,
                                c.dont_ask_again,
                            );
                        }
                    },
                )),
        );

    col()
        .key("delete-output-confirm-backdrop")
        .w_full()
        .h_full()
        .center()
        .absolute(0.0, 0.0)
        .fill(Color::srgba(0x00000073))
        .child(dialog)
}

pub(crate) fn delete_asset_confirm_modal(
    confirm: &DeleteAssetConfirmState,
    dark: bool,
    t: Theme,
    accent: Color,
) -> El {
    let danger = tok::accent(2, dark);
    let dont_ask = confirm.dont_ask_again;

    let dialog = col()
        .key("delete-asset-confirm-modal")
        .w(440.0)
        .padding(18.0)
        .gap(12.0)
        .radius(radius::LG)
        .fill(t.card)
        .border(1.0, t.card_border)
        .shadow(10.0, 28.0, t.shadow)
        .child(
            text("Delete Imported Asset Copy?")
                .font(type_::TITLE)
                .color(t.text),
        )
        .child(
            text(format!(
                "Remove `{}` from this project and delete the copied file from disk?",
                confirm.rel_path
            ))
            .font(type_::BODY)
            .color(t.text)
            .wrap(),
        )
        .child(
            text("This only deletes the copy stored inside this project's assets/ folder. Your original source file outside the project will NOT be deleted, and any work items referencing this asset keep their preserved copy.")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        )
        .child(
            row()
                .key("delete-asset-dont-ask-row")
                .items_center()
                .gap(8.0)
                .cursor(Cursor::Pointer)
                .on_press(|s: &mut State| {
                    if let Some(c) = s.delete_asset_confirm.as_mut() {
                        c.dont_ask_again = !c.dont_ask_again;
                    }
                })
                .child(
                    el().size(16.0, 16.0)
                        .radius(4.0)
                        .center()
                        .fill(if dont_ask { accent } else { t.control_off })
                        .border(1.0, t.card_border)
                        .child(
                            text(if dont_ask { "✓" } else { "" })
                                .font(type_::MONO_CAPTION)
                                .color(Color::WHITE),
                        ),
                )
                .child(
                    text("Don't ask again (can be re-enabled in Settings)")
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary),
                ),
        )
        .child(
            row()
                .w_full()
                .justify_end()
                .gap(8.0)
                .child(secondary_button(
                    "delete-asset-cancel",
                    "Cancel",
                    t,
                    accent,
                    |s: &mut State| s.delete_asset_confirm = None,
                ))
                .child(primary_button(
                    "delete-asset-confirm",
                    "Delete Copy",
                    danger,
                    Color::WHITE,
                    |s: &mut State| {
                        if let Some(c) = s.delete_asset_confirm.clone() {
                            s.execute_delete_asset(c.rel_path, c.dont_ask_again);
                        }
                    },
                )),
        );

    col()
        .key("delete-asset-confirm-backdrop")
        .w_full()
        .h_full()
        .center()
        .absolute(0.0, 0.0)
        .fill(Color::srgba(0x00000073))
        .child(dialog)
}

pub(crate) fn delete_folder_confirm_modal(
    confirm: &DeleteFolderConfirmState,
    dark: bool,
    t: Theme,
    accent: Color,
) -> El {
    let danger = tok::accent(2, dark);
    let sec_label = confirm.section.label();
    let mut parts = Vec::new();
    if confirm.descendant_item_count > 0 {
        parts.push(format!("{} item(s)", confirm.descendant_item_count));
    }
    if confirm.descendant_folder_count > 0 {
        parts.push(format!("{} subfolder(s)", confirm.descendant_folder_count));
    }
    let contents_summary = if parts.is_empty() {
        "items".to_owned()
    } else {
        parts.join(" and ")
    };

    let dialog = col()
        .key("delete-folder-confirm-modal")
        .w(490.0)
        .padding(18.0)
        .gap(12.0)
        .radius(radius::LG)
        .fill(t.card)
        .border(1.0, t.card_border)
        .shadow(10.0, 28.0, t.shadow)
        .child(
            text(format!("Delete {sec_label} Folder \"{}\"?", confirm.folder_name))
                .font(type_::TITLE)
                .color(t.text),
        )
        .child(
            text(format!(
                "This folder contains {contents_summary}. Choose whether to keep its contents or permanently delete everything inside it."
            ))
            .font(type_::BODY)
            .color(t.text)
            .wrap(),
        )
        .child(
            text("• Delete Folder Only: removes the folder and moves its contents up to the parent folder (safe, zero files deleted).\n• Delete Folder & Contents: permanently removes all contained files/records from disk (work item references keep their preserved copies).")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        )
        .child(
            row()
                .w_full()
                .justify_end()
                .flex_wrap()
                .gap(8.0)
                .child(secondary_button(
                    "delete-folder-cancel",
                    "Cancel",
                    t,
                    accent,
                    |s: &mut State| s.delete_folder_confirm = None,
                ))
                .child(secondary_button(
                    "delete-folder-keep-items",
                    "Delete Folder Only",
                    t,
                    accent,
                    |s: &mut State| {
                        if let Some(c) = s.delete_folder_confirm.clone() {
                            s.execute_delete_folder(c.section, c.folder_id, false);
                        }
                    },
                ))
                .child(primary_button(
                    "delete-folder-and-contents",
                    "Delete Folder & Contents",
                    danger,
                    Color::WHITE,
                    |s: &mut State| {
                        if let Some(c) = s.delete_folder_confirm.clone() {
                            s.execute_delete_folder(c.section, c.folder_id, true);
                        }
                    },
                )),
        );

    col()
        .key("delete-folder-confirm-backdrop")
        .w_full()
        .h_full()
        .center()
        .absolute(0.0, 0.0)
        .fill(Color::srgba(0x00000073))
        .child(dialog)
}

pub(crate) fn model_change_confirm_modal(
    confirm: &ModelChangeConfirmState,
    dark: bool,
    t: Theme,
    accent: Color,
) -> El {
    let warn = tok::accent(3, dark);
    let dont_ask = confirm.dont_ask_again;
    let title = if confirm.is_audio {
        "Change Audio Model & Reset Tuning?"
    } else {
        "Change Model & Reset Tuning?"
    };
    let scope_desc = if confirm.is_audio {
        format!("{} (Audio)", confirm.work_item_name)
    } else {
        confirm.work_item_name.clone()
    };

    let dialog = col()
        .key("model-change-confirm-modal")
        .w(460.0)
        .padding(18.0)
        .gap(12.0)
        .radius(radius::LG)
        .fill(t.card)
        .border(1.0, warn.alpha(0.55))
        .shadow(10.0, 28.0, t.shadow)
        .child(text(title).font(type_::TITLE).color(warn))
        .child(
            text(format!(
                "Switching {scope_desc} from `{}` to `{}` will reset all tuning parameters to the new model's defaults.",
                confirm.from_model_id, confirm.to_model_id
            ))
            .font(type_::BODY)
            .color(t.text)
            .wrap(),
        )
        .child(
            text("Any custom steps, guidance, resolution, video timing, LoRA, or cached expanded prompts for this item will be reset.")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        )
        .child(
            row()
                .key("model-change-dont-ask-row")
                .items_center()
                .gap(8.0)
                .cursor(Cursor::Pointer)
                .on_press(|s: &mut State| {
                    if let Some(c) = s.model_change_confirm.as_mut() {
                        c.dont_ask_again = !c.dont_ask_again;
                    }
                })
                .child(
                    el().size(16.0, 16.0)
                        .radius(4.0)
                        .center()
                        .fill(if dont_ask { accent } else { t.control_off })
                        .border(1.0, t.card_border)
                        .child(
                            text(if dont_ask { "✓" } else { "" })
                                .font(type_::MONO_CAPTION)
                                .color(Color::WHITE),
                        ),
                )
                .child(
                    text("Don't warn again on model change (can be re-enabled in Settings)")
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary),
                ),
        )
        .child(
            row()
                .w_full()
                .justify_end()
                .gap(8.0)
                .child(secondary_button(
                    "model-change-cancel",
                    "Cancel",
                    t,
                    accent,
                    |s: &mut State| s.model_change_confirm = None,
                ))
                .child(primary_button(
                    "model-change-confirm",
                    "Change Model",
                    warn,
                    Color::WHITE,
                    |s: &mut State| {
                        if let Some(c) = s.model_change_confirm.clone() {
                            s.execute_model_change(
                                c.work_item_id,
                                c.is_audio,
                                c.to_model_id,
                                c.detected_adapter,
                                c.dont_ask_again,
                            );
                        }
                    },
                )),
        );

    col()
        .key("model-change-confirm-backdrop")
        .w_full()
        .h_full()
        .center()
        .absolute(0.0, 0.0)
        .fill(Color::srgba(0x00000073))
        .child(dialog)
}

pub(crate) fn restore_output_modal(modal: &RestoreOutputModalState, t: Theme, accent: Color) -> El {
    let make_default = modal.make_default;

    let dialog = col()
        .key("restore-output-modal")
        .w(470.0)
        .padding(18.0)
        .gap(12.0)
        .radius(radius::LG)
        .fill(t.card)
        .border(1.0, t.card_border)
        .shadow(10.0, 28.0, t.shadow)
        .child(
            text("Restore Work Item from Output")
                .font(type_::TITLE)
                .color(t.text),
        )
        .child(
            text(format!(
                "How would you like to restore `{}`?",
                modal.output_name
            ))
            .font(type_::BODY)
            .color(t.text)
            .wrap(),
        )
        .child(
            text("• Restore Entire Chain: recreates this work item plus all upstream work items that fed into it.\n• Restore Single Work Item: creates only this work item, wired directly to the exact input files/outputs used when it was generated.")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        )
        .child(
            row()
                .key("restore-output-default-row")
                .items_center()
                .gap(8.0)
                .cursor(Cursor::Pointer)
                .on_press(|s: &mut State| {
                    if let Some(m) = s.restore_output_modal.as_mut() {
                        m.make_default = !m.make_default;
                    }
                })
                .child(
                    el().size(16.0, 16.0)
                        .radius(4.0)
                        .center()
                        .fill(if make_default { accent } else { t.control_off })
                        .border(1.0, t.card_border)
                        .child(
                            text(if make_default { "✓" } else { "" })
                                .font(type_::MONO_CAPTION)
                                .color(Color::WHITE),
                        ),
                )
                .child(
                    text("Make default behavior & don't ask again (changeable in Settings)")
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary),
                ),
        )
        .child(
            row()
                .w_full()
                .justify_end()
                .gap(8.0)
                .child(secondary_button(
                    "restore-cancel",
                    "Cancel",
                    t,
                    accent,
                    |s: &mut State| s.restore_output_modal = None,
                ))
                .child(secondary_button(
                    "restore-single-btn",
                    "Restore Single Work Item",
                    t,
                    accent,
                    |s: &mut State| {
                        if let Some(m) = s.restore_output_modal.clone() {
                            s.execute_restore_from_output(m.record_id, true, m.make_default);
                        }
                    },
                ))
                .child(primary_button(
                    "restore-chain-btn",
                    "Restore Entire Chain",
                    accent,
                    Color::WHITE,
                    |s: &mut State| {
                        if let Some(m) = s.restore_output_modal.clone() {
                            s.execute_restore_from_output(m.record_id, false, m.make_default);
                        }
                    },
                )),
        );

    col()
        .key("restore-output-backdrop")
        .w_full()
        .h_full()
        .center()
        .absolute(0.0, 0.0)
        .fill(Color::srgba(0x00000073))
        .child(dialog)
}

pub(crate) fn notice_modal(title: &str, message: &str, t: Theme, accent: Color) -> El {
    let dialog = col()
        .key("notice-modal")
        .w(420.0)
        .padding(18.0)
        .gap(12.0)
        .radius(radius::LG)
        .fill(t.card)
        .border(1.0, t.card_border)
        .shadow(10.0, 28.0, t.shadow)
        .child(text(title).font(type_::TITLE).color(t.text))
        .child(
            text(message)
                .font(type_::BODY)
                .color(t.text_secondary)
                .wrap(),
        )
        .child(row().w_full().justify_end().child(primary_button(
            "notice-ok",
            "OK",
            accent,
            Color::WHITE,
            |s: &mut State| {
                s.notice_modal = None;
            },
        )));

    col()
        .key("notice-modal-backdrop")
        .w_full()
        .h_full()
        .center()
        .absolute(0.0, 0.0)
        .fill(Color::srgba(0x00000073))
        .child(dialog)
}

pub(crate) fn context_menu_overlay(
    s: &State,
    menu: &ContextMenuState,
    t: Theme,
    accent: Color,
) -> El {
    let menu_w = 216.0;
    let est_rows: usize = match &menu.target {
        ContextMenuTarget::WorkItem { .. } => 10,
        ContextMenuTarget::Output { .. } => 7,
        ContextMenuTarget::ReferenceInput { .. } => 4,
        ContextMenuTarget::PreviewArea => 2,
        ContextMenuTarget::Asset { .. } => 6,
        ContextMenuTarget::Folder { .. } => 5,
        ContextMenuTarget::SectionHeader { .. } => 3,
        ContextMenuTarget::HfModel { .. } => 5,
        ContextMenuTarget::ErrorReport { .. } => 3,
    };
    let menu_h = (est_rows as f32 * 30.0 + 18.0).clamp(64.0, 360.0);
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
            let supports_variations = item.kind != project::WorkItemKind::VideoConcat;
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
                    "Run This Item",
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
            c = c
                .child(context_menu_item(
                    "ctx-enqueue",
                    "Add to Queue",
                    t.text,
                    t.hover,
                    move |s| {
                        s.context_menu = None;
                        s.enqueue_work_item(idx);
                    },
                ))
                .child(context_menu_item_tx(
                    "ctx-add-ref-file",
                    "Add Reference File...",
                    t.text,
                    t.hover,
                    move |s, tx| {
                        s.context_menu = None;
                        s.open_reference_file_picker(id_browse.clone(), tx);
                    },
                ))
                .child(context_menu_item(
                    "ctx-open-tuning",
                    "Edit Tuning",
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

            if idx > 0 {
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
            c = c
                .child(context_menu_item_tx(
                    "ctx-output-rename",
                    "Rename...",
                    t.text,
                    t.hover,
                    move |s, tx| {
                        s.begin_rename_output_from_tx(rel_rename.clone(), rename_src.clone(), tx)
                    },
                ))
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
            c = c
                .child(context_menu_item_tx(
                    "ctx-asset-rename",
                    "Rename...",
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
                ))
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
            c.child(hairline(t.separator)).child(context_menu_item(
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

pub(crate) fn clear_outputs_confirm_modal(s: &State, t: Theme, accent: Color) -> El {
    let danger = tok::accent(2, s.config.dark_mode);
    let file_count = s.project_files.outputs.len();
    let hist_count = s
        .active_project
        .as_ref()
        .map(|h| h.project.output_history.len())
        .unwrap_or(0);
    let total_size = cache::format_bytes(s.project_files.outputs_bytes);

    let dialog = col()
        .key("clear-outputs-modal")
        .w(430.0)
        .padding(18.0)
        .gap(12.0)
        .radius(radius::LG)
        .fill(t.card)
        .border(1.0, t.card_border)
        .shadow(10.0, 28.0, t.shadow)
        .child(
            text("Clear All Outputs?")
                .font(type_::TITLE)
                .color(t.text),
        )
        .child(
            text(format!(
                "This will permanently delete {file_count} output file(s) ({total_size}) from outputs/ and clear {hist_count} saved output snapshot(s). Your work items and reference assets will not be affected."
            ))
            .font(type_::BODY)
            .color(t.text_secondary)
            .wrap(),
        )
        .child(hairline(t.separator))
        .child(
            row()
                .w_full()
                .flex_wrap()
                .gap(8.0)
                .justify_between()
                .items_center()
                .child(
                    text("Esc to cancel")
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary),
                )
                .child(
                    row()
                        .gap(8.0)
                        .child(secondary_button(
                            "clear-outputs-cancel",
                            "Cancel",
                            t,
                            accent,
                            |s: &mut State| s.clear_outputs_modal_open = false,
                        ))
                        .child(
                            el().key("clear-outputs-confirm")
                                .role("button")
                                .label("Confirm clear all outputs")
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .px(12.0)
                                .py(6.0)
                                .radius(radius::SM)
                                .fill(danger)
                                .hover_fill(danger.mix(Color::WHITE, 0.14))
                                .press_fill(danger.mix(Color::BLACK, 0.14))
                                .on_press(|s: &mut State| s.spawn_clear_all_outputs())
                                .child(
                                    text("Clear All Outputs")
                                        .font(type_::LABEL)
                                        .color(t.knob),
                                ),
                        ),
                ),
        );

    el().key("clear-outputs-backdrop")
        .absolute(0.0, 0.0)
        .w_full()
        .h_full()
        .center()
        .fill(Color::srgba_u8(0, 0, 0, 150))
        .child(dialog)
}

pub(crate) fn hf_delete_confirm_modal(
    model: &CachedModel,
    dark: bool,
    t: Theme,
    accent: Color,
) -> El {
    let danger = tok::accent(2, dark);
    let model_to_delete = model.clone();
    let size_label = cache::format_bytes(model.size_bytes);

    let dialog = col()
        .key("hf-delete-modal")
        .w(420.0)
        .padding(20.0)
        .gap(12.0)
        .radius(radius::LG)
        .fill(t.card)
        .border(1.0, t.card_border)
        .child(
            text("Delete cached model?")
                .font(type_::TITLE)
                .color(t.text),
        )
        .child(
            text(format!(
                "This removes {} ({}) from your local Hugging Face cache. You can re-download it later.",
                model.repo_id, size_label
            ))
            .font(type_::BODY)
            .color(t.text_secondary)
            .wrap(),
        )
        .child(hairline(t.separator))
        .child(
            row()
                .w_full()
                .flex_wrap()
                .gap(8.0)
                .justify_between()
                .items_center()
                .child(
                    text("Esc to cancel")
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary),
                )
                .child(
                    row()
                        .gap(8.0)
                        .child(secondary_button(
                            "hf-delete-cancel",
                            "Cancel",
                            t,
                            accent,
                            |s: &mut State| s.hf_confirm_delete = None,
                        ))
                        .child(
                            el().key("hf-delete-confirm")
                                .role("button")
                                .label("Confirm delete model")
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .px(12.0)
                                .py(6.0)
                                .radius(radius::SM)
                                .center()
                                .fill(danger)
                                .hover_fill(danger.mix(Color::WHITE, 0.14))
                                .press_fill(danger.mix(Color::BLACK, 0.14))
                                .motion(motion::SNAPPY)
                                .on_press(move |s: &mut State| {
                                    s.spawn_delete_hf_model(model_to_delete.clone());
                                })
                                .child(text("Delete").font(type_::LABEL).color(t.knob)),
                        ),
                ),
        );

    el().key("hf-delete-modal-backdrop")
        .absolute(0.0, 0.0)
        .w_full()
        .h_full()
        .center()
        .fill(Color::srgba_u8(0, 0, 0, 145))
        .child(dialog)
}

pub(crate) fn hf_delete_variant_confirm_modal(
    req: &DeleteHfVariantConfirmState,
    dark: bool,
    t: Theme,
    accent: Color,
) -> El {
    let danger = tok::accent(2, dark);
    let req_to_delete = req.clone();
    let size_label = cache::format_bytes(req.size_bytes);
    let extra_note = if req.model.category == crate::hf::cache::ModelCategory::Lora
        || req.model.lora.is_some()
    {
        let total_lora_files = req
            .model
            .lora
            .as_ref()
            .map(|l| l.weight_files.len())
            .unwrap_or(0);
        let remaining_files = total_lora_files.saturating_sub(req.files.len());
        if remaining_files == 0 {
            "This is the last cached weight file in this LoRA repository, so the repository folder will also be removed."
                .to_owned()
        } else {
            format!(
                "Other cached weight file(s) ({remaining_files} remaining) in {} will be kept intact.",
                req.model.repo_id
            )
        }
    } else {
        let remaining_variants = req.model.gguf_variants.len().saturating_sub(1);
        if remaining_variants == 0 {
            "This is the last cached quantization in this repository, so the repository folder will also be removed."
                .to_owned()
        } else {
            format!(
                "Other cached quantization(s) ({remaining_variants} remaining) and Vision mmproj files in {} will be kept intact.",
                req.model.repo_id
            )
        }
    };

    let dialog = col()
        .key("hf-delete-variant-modal")
        .w(440.0)
        .padding(20.0)
        .gap(12.0)
        .radius(radius::LG)
        .fill(t.card)
        .border(1.0, t.card_border)
        .child(
            text(format!("Delete variant {}?", req.variant_label))
                .font(type_::TITLE)
                .color(t.text),
        )
        .child(
            text(format!(
                "Remove {} ({}, {} file(s)) from {} in your local Hugging Face cache?",
                req.variant_label,
                size_label,
                req.files.len(),
                req.model.repo_id
            ))
            .font(type_::BODY)
            .color(t.text_secondary)
            .wrap(),
        )
        .child(
            text(extra_note)
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        )
        .child(hairline(t.separator))
        .child(
            row()
                .w_full()
                .flex_wrap()
                .gap(8.0)
                .justify_between()
                .items_center()
                .child(
                    text("Esc to cancel")
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary),
                )
                .child(
                    row()
                        .gap(8.0)
                        .child(secondary_button(
                            "hf-delete-variant-cancel",
                            "Cancel",
                            t,
                            accent,
                            |s: &mut State| s.hf_confirm_delete_variant = None,
                        ))
                        .child(
                            el().key("hf-delete-variant-confirm")
                                .role("button")
                                .label("Confirm delete variant")
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .px(12.0)
                                .py(6.0)
                                .radius(radius::SM)
                                .center()
                                .fill(danger)
                                .hover_fill(danger.mix(Color::WHITE, 0.14))
                                .press_fill(danger.mix(Color::BLACK, 0.14))
                                .motion(motion::SNAPPY)
                                .on_press(move |s: &mut State| {
                                    s.spawn_delete_hf_variant(req_to_delete.clone());
                                })
                                .child(text("Delete Variant").font(type_::LABEL).color(t.knob)),
                        ),
                ),
        );

    el().key("hf-delete-variant-modal-backdrop")
        .absolute(0.0, 0.0)
        .w_full()
        .h_full()
        .center()
        .fill(Color::srgba_u8(0, 0, 0, 145))
        .child(dialog)
}

pub(crate) fn preflight_warning_modal(
    pf: &PreflightPromptState,
    dark: bool,
    tips: bool,
    t: Theme,
    accent: Color,
) -> El {
    let danger = tok::accent(2, dark);
    let warn_color = tok::accent(3, dark);

    let mut list = col()
        .w_full()
        .max_h(280.0)
        .min_h(0.0)
        .scroll(ScrollSpec::default())
        .gap(8.0);

    for (idx, w) in pf.warnings.iter().enumerate() {
        let (tag, col_c) = match w.severity {
            WarningSeverity::Critical => ("CRITICAL", danger),
            WarningSeverity::Warning => ("WARNING", warn_color),
        };
        list = list.child(
            col()
                .key(format!("preflight-warn-{idx}"))
                .w_full()
                .padding(10.0)
                .gap(4.0)
                .radius(radius::SM)
                .fill(col_c.alpha(0.11))
                .border(1.0, col_c.alpha(0.4))
                .child(
                    row()
                        .w_full()
                        .items_center()
                        .gap(6.0)
                        .child(
                            el().px(5.0)
                                .py(1.0)
                                .radius(3.0)
                                .fill(col_c.alpha(0.22))
                                .child(text(tag).font(type_::MONO_CAPTION).color(col_c)),
                        )
                        .child(
                            text(format!("[{}] {}", w.scope, w.title))
                                .shrink()
                                .min_w(0.0)
                                .font(type_::LABEL)
                                .color(t.text)
                                .wrap(),
                        ),
                )
                .child(
                    text(w.suggestion.clone())
                        .font(type_::BODY)
                        .color(t.text_secondary)
                        .wrap(),
                ),
        );
    }

    let mut action_row = row().flex_wrap().gap(8.0).items_center();
    action_row = action_row.child(tip(
        secondary_button("preflight-cancel", "Cancel & Adjust", t, accent, |s| {
            s.preflight_modal = None;
        }),
        tips,
        "Close this dialog so you can adjust System Config or Tuning settings first",
    ));
    if pf.missing_deps {
        action_row = action_row.child(tip(
            primary_button(
                "preflight-install-deps",
                "Install Missing Deps",
                accent,
                t.knob,
                |s| s.spawn_install_dependencies(),
            ),
            tips,
            "Open Settings and automatically create .venv with PyTorch, Diffusers, and FFmpeg",
        ));
    }
    if !pf.auto_adjust_preview.is_empty() && !pf.has_unadjustable_critical {
        let adjust_tip = format!(
            "Automatically apply recommended fixes and start the queue:\n• {}",
            pf.auto_adjust_preview.join("\n• ")
        );
        action_row = action_row.child(tip(
            primary_button(
                "preflight-auto-adjust",
                "Auto-Adjust & Run",
                accent,
                Color::WHITE,
                |s: &mut State| s.auto_adjust_and_run_queue(),
            ),
            tips,
            adjust_tip,
        ));
    }
    action_row = action_row.child(tip(
        el().key("preflight-run-anyway")
            .role("button")
            .label("Run Anyway")
            .focusable(true)
            .cursor(Cursor::Pointer)
            .px(12.0)
            .py(6.0)
            .radius(radius::SM)
            .fill(if pf.missing_deps { t.card } else { warn_color })
            .hover_fill(if pf.missing_deps {
                t.hover
            } else {
                warn_color.mix(Color::WHITE, 0.14)
            })
            .border(
                1.0,
                if pf.missing_deps {
                    t.card_border
                } else {
                    warn_color
                },
            )
            .on_press(|s: &mut State| s.run_preflight_anyway())
            .child(
                text("Run Anyway")
                    .font(type_::LABEL)
                    .color(if pf.missing_deps { t.text } else { t.knob }),
            ),
        tips,
        "Ignore warnings and start queue execution anyway",
    ));

    let dialog = col()
        .key("preflight-modal")
        .w_full()
        .max_w(620.0)
        .padding(18.0)
        .gap(12.0)
        .radius(radius::LG)
        .fill(t.card)
        .border(1.0, t.card_border)
        .shadow(10.0, 28.0, t.shadow)
        .child(
            row()
                .w_full()
                .justify_between()
                .items_center()
                .child(
                    text("Queue Preflight Warnings")
                        .font(type_::TITLE)
                        .color(t.text),
                )
                .child(
                    text(format!("{} issue(s)", pf.warnings.len()))
                        .font(type_::MONO_CAPTION)
                        .color(warn_color),
                ),
        )
        .child(
            text("One or more queued settings or dependencies may fail on your detected hardware:")
                .font(type_::BODY)
                .color(t.text_secondary)
                .wrap(),
        )
        .child(list)
        .child(hairline(t.separator))
        .child(
            row()
                .w_full()
                .flex_wrap()
                .gap(8.0)
                .justify_between()
                .items_center()
                .child(
                    text("Esc to cancel")
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary),
                )
                .child(action_row),
        );

    el().key("preflight-modal-backdrop")
        .absolute(0.0, 0.0)
        .w_full()
        .h_full()
        .center()
        .fill(Color::srgba_u8(0, 0, 0, 150))
        .child(dialog)
}

pub(crate) fn new_project_modal(s: &State, t: Theme, accent: Color) -> El {
    let preview_path = s
        .resolved_new_project_dir()
        .map(|p| p.join(project::PROJECT_FILE).display().to_string())
        .unwrap_or_else(|| "Select a directory...".to_owned());

    let mut dialog = col()
        .key("new-project-modal")
        .w(460.0)
        .padding(20.0)
        .gap(14.0)
        .radius(radius::LG)
        .fill(t.card)
        .border(1.0, t.card_border)
        .child(
            row()
                .w_full()
                .justify_between()
                .items_center()
                .child(
                    row()
                        .gap(8.0)
                        .items_center()
                        .child(icon(&ICON_FOLDER, 16.0).color(accent))
                        .child(text("New Project").font(type_::TITLE).color(t.text)),
                )
                .child(
                    el().key("new-project-modal-close")
                        .role("button")
                        .label("Close New Project dialog")
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .size(26.0, 26.0)
                        .radius(radius::SM)
                        .center()
                        .hover_fill(t.hover)
                        .press_fill(t.press)
                        .on_press(|s: &mut State| s.close_new_project_modal())
                        .child(text("x").font(type_::LABEL).color(t.text_secondary)),
                ),
        )
        .child(hairline(t.separator))
        .child(
            col()
                .w_full()
                .gap(6.0)
                .child(text("Project name").font(type_::LABEL).color(t.text))
                .child(
                    field_input(
                        "modal-project-name",
                        &s.project_new_name,
                        "e.g. Winter Poster",
                        t,
                    )
                    .on_edit(|s: &mut State| &mut s.project_new_name)
                    .on_submit(|s: &mut State, _tx| s.submit_new_project_modal()),
                ),
        )
        .child(
            col()
                .w_full()
                .gap(6.0)
                .child(text("Location").font(type_::LABEL).color(t.text))
                .child(
                    row()
                        .w_full()
                        .gap(8.0)
                        .items_center()
                        .child(
                            field_input(
                                "modal-project-dir",
                                &s.project_new_dir,
                                "Choose parent folder...",
                                t,
                            )
                            .grow(1.0)
                            .min_w(0.0)
                            .on_edit(|s: &mut State| &mut s.project_new_dir),
                        )
                        .child(secondary_button_tx(
                            "modal-project-browse",
                            "Browse...",
                            t,
                            accent,
                            |s, tx| {
                                let current = s.project_new_dir.text.trim();
                                let start_dir = if !current.is_empty() {
                                    Some(PathBuf::from(current))
                                } else {
                                    Some(default_projects_parent_dir(s.active_project.as_ref()))
                                };
                                let opts = FileDialogOptions {
                                    title: "Choose parent directory for new project".to_owned(),
                                    directory: start_dir,
                                    ..FileDialogOptions::default()
                                };
                                tx.open_folder::<State>(opts, |s, result, _tx| match result {
                                    Ok(Some(path)) => {
                                        s.project_new_dir.text = path.display().to_string();
                                        s.new_project_error = None;
                                    }
                                    Ok(None) => {}
                                    Err(err) => {
                                        s.new_project_error =
                                            Some(format!("Folder browser error: {err}"));
                                    }
                                });
                            },
                        )),
                )
                .child(
                    text(format!("Will create: {preview_path}"))
                        .key("modal-project-preview")
                        .w_full()
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary)
                        .truncate(),
                ),
        );

    if let Some(err) = &s.new_project_error {
        dialog = dialog.child(
            text(err.clone())
                .key("modal-project-error")
                .font(type_::MONO_CAPTION)
                .color(tok::accent(2, s.config.dark_mode))
                .wrap(),
        );
    }

    dialog = dialog.child(hairline(t.separator)).child(
        row()
            .w_full()
            .justify_between()
            .items_center()
            .child(
                text("Esc to cancel")
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary),
            )
            .child(
                row()
                    .gap(8.0)
                    .child(secondary_button(
                        "modal-project-cancel",
                        "Cancel",
                        t,
                        accent,
                        |s: &mut State| s.close_new_project_modal(),
                    ))
                    .child(primary_button(
                        "modal-project-create",
                        "Create Project",
                        accent,
                        t.knob,
                        |s: &mut State| s.submit_new_project_modal(),
                    )),
            ),
    );

    el().key("new-project-modal-backdrop")
        .absolute(0.0, 0.0)
        .w_full()
        .h_full()
        .center()
        .fill(Color::srgba_u8(0, 0, 0, 145))
        .child(dialog)
}

pub(crate) fn generate_variations_modal(
    s: &State,
    modal: &GenerateVariationsModalState,
    t: Theme,
    accent: Color,
) -> El {
    let parsed_count = s
        .variations_count_edit
        .text
        .trim()
        .parse::<usize>()
        .ok()
        .filter(|&n| (1..=100).contains(&n));

    let mut notes: Vec<String> = Vec::new();
    if let Some(n) = parsed_count
        && modal.num_images_per_prompt > 1
    {
        let total_outputs = n.saturating_mul(modal.num_images_per_prompt as usize);
        notes.push(format!(
            "{n} variations x {} images per prompt = {total_outputs} total outputs.",
            modal.num_images_per_prompt
        ));
    }
    if modal.output_uses_uuid {
        notes.push("Each variation will be saved with a unique UUID output filename.".to_owned());
    } else {
        notes.push("Each variation output will be saved with a -{seed} suffix.".to_owned());
    }
    if modal.audio_enabled {
        notes.push("Attached audio seeds will also be randomized per variation.".to_owned());
    }
    match s.config.queue_behavior {
        crate::config::QueueBehavior::Batching => {
            notes.push(
                "Batching mode: variations are added to the Working Queue until you click Run Queue."
                    .to_owned(),
            );
        }
        crate::config::QueueBehavior::Continuous => {
            notes
                .push("Continuous mode: variations are queued and start automatically.".to_owned());
        }
    }

    let mut dialog = col()
        .key("variations-modal")
        .w(430.0)
        .padding(20.0)
        .gap(14.0)
        .radius(radius::LG)
        .fill(t.card)
        .border(1.0, t.card_border)
        .shadow(10.0, 28.0, t.shadow)
        .child(
            row()
                .w_full()
                .justify_between()
                .items_center()
                .child(
                    text("Generate Variations")
                        .font(type_::TITLE)
                        .color(t.text),
                )
                .child(
                    el().key("variations-modal-close")
                        .role("button")
                        .label("Close Generate Variations dialog")
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .size(26.0, 26.0)
                        .radius(radius::SM)
                        .center()
                        .hover_fill(t.hover)
                        .press_fill(t.press)
                        .on_press(|s: &mut State| s.close_variations_modal())
                        .child(text("x").font(type_::LABEL).color(t.text_secondary)),
                ),
        )
        .child(hairline(t.separator))
        .child(
            text(format!(
                "Queue random seed variations of \"{}\". Only the base work item stays in the project; each completed variation is recorded in Outputs and can be restored anytime.",
                modal.work_item_name
            ))
            .font(type_::BODY)
            .color(t.text_secondary)
            .wrap(),
        )
        .child(
            col()
                .w_full()
                .gap(6.0)
                .child(
                    text("Number of variations (1-100)")
                        .font(type_::LABEL)
                        .color(t.text),
                )
                .child(
                    field_input(
                        "modal-variations-count",
                        &s.variations_count_edit,
                        "1-100",
                        t,
                    )
                    .autofocus()
                    .on_edit(|s: &mut State| &mut s.variations_count_edit)
                    .on_submit(|s: &mut State, _tx| s.submit_variations_modal()),
                ),
        )
        .child(
            text(notes.join(" "))
                .key("modal-variations-notes")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        );

    if let Some(err) = &modal.error {
        dialog = dialog.child(
            text(err.clone())
                .key("modal-variations-error")
                .font(type_::MONO_CAPTION)
                .color(tok::accent(2, s.config.dark_mode))
                .wrap(),
        );
    }

    dialog = dialog.child(hairline(t.separator)).child(
        row()
            .w_full()
            .justify_between()
            .items_center()
            .child(
                text("Esc to cancel")
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary),
            )
            .child(
                row()
                    .gap(8.0)
                    .child(secondary_button(
                        "modal-variations-cancel",
                        "Cancel",
                        t,
                        accent,
                        |s: &mut State| s.close_variations_modal(),
                    ))
                    .child(primary_button(
                        "modal-variations-submit",
                        if s.config.queue_behavior == crate::config::QueueBehavior::Continuous {
                            "Queue & Run"
                        } else {
                            "Add to Queue"
                        },
                        accent,
                        t.knob,
                        |s: &mut State| s.submit_variations_modal(),
                    )),
            ),
    );

    el().key("variations-modal-backdrop")
        .absolute(0.0, 0.0)
        .w_full()
        .h_full()
        .center()
        .fill(Color::srgba_u8(0, 0, 0, 145))
        .child(dialog)
}

pub(crate) fn welcome_tour_modal(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let ok_color = tok::accent(4, s.config.dark_mode);
    let warn_color = tok::accent(3, s.config.dark_mode);
    let step = s.tour_step.min(4);
    let step_titles = [
        "1. Welcome",
        "2. Dependencies",
        "3. Hugging Face",
        "4. Starter Model",
        "5. Test Project",
    ];

    let mut step_pills = row().w_full().gap(4.0).flex_wrap();
    for (idx, title) in step_titles.iter().enumerate() {
        let active = idx == step;
        let done = idx < step;
        step_pills = step_pills.child(
            el().key(format!("tour-step-pill-{idx}"))
                .role("button")
                .label(*title)
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(8.0)
                .py(3.0)
                .radius(4.0)
                .fill(if active {
                    accent.alpha(0.22)
                } else if done {
                    ok_color.alpha(0.14)
                } else {
                    t.bg
                })
                .border(
                    1.0,
                    if active {
                        accent
                    } else if done {
                        ok_color.alpha(0.45)
                    } else {
                        t.card_border
                    },
                )
                .on_press(move |s: &mut State| {
                    s.tour_step = idx;
                })
                .child(text(*title).font(type_::MONO_CAPTION).color(if active {
                    accent
                } else if done {
                    ok_color
                } else {
                    t.text_secondary
                })),
        );
    }

    let starter_model_id = "black-forest-labs/FLUX.2-klein-4B";
    let starter_incomplete = s.is_model_incomplete(starter_model_id);
    let cached_starter_name = s
        .hf_cached_models
        .iter()
        .find(|m| !m.incomplete && m.supported && m.repo_id.eq_ignore_ascii_case(starter_model_id))
        .or_else(|| {
            s.hf_cached_models.iter().find(|m| {
                !m.incomplete
                    && m.supported
                    && m.category == ModelCategory::ImageGeneration
                    && m.repo_id.to_ascii_lowercase().contains("flux")
            })
        })
        .map(|m| m.repo_id.clone());
    let has_cached_image_model = cached_starter_name.is_some();

    let step_body = match step {
        0 => {
            let (gpu_summary, ram_summary) = if let Some(hw) = s.hardware.as_ref() {
                let gpu = if let Some(name) = hw.gpu_name.as_deref() {
                    if hw.vram_mb > 0 {
                        format!("{name} ({:.1} GB VRAM)", hw.vram_mb as f64 / 1024.0)
                    } else {
                        name.to_owned()
                    }
                } else {
                    "No dedicated GPU detected (CPU / remote LAN worker mode)".to_owned()
                };
                let ram = format!(
                    "RAM: {:.1} GB · Tier: {}",
                    hw.system_ram_mb as f64 / 1024.0,
                    hw.tier.label()
                );
                (gpu, ram)
            } else {
                (
                    "Detecting hardware...".to_owned(),
                    "RAM: probing...".to_owned(),
                )
            };
            col()
                .w_full()
                .gap(10.0)
                .child(
                    text("Welcome to ligma")
                        .font(type_::TITLE)
                        .color(t.text),
                )
                .child(
                    text("Local Image Generation and Media Application — a native Rust GPU-rendered studio for local image, video, and audio generation (FLUX.2, Ideogram 4.6, Qwen-Image, Z-Image, SDXL/3.5, Wan 2.2, MiniMax-H3, LTX-2, MMAudio, MusicGen), Vision I2T & local LLM prompt expansion, and LAN offloading.")
                        .font(type_::BODY)
                        .color(t.text_secondary)
                        .wrap(),
                )
                .child(
                    col()
                        .w_full()
                        .padding(10.0)
                        .gap(6.0)
                        .radius(radius::SM)
                        .fill(t.bg)
                        .border(1.0, t.card_border)
                        .child(
                            text("DETECTED HARDWARE")
                                .font(type_::SECTION)
                                .color(t.text_secondary),
                        )
                        .child(
                            text(format!("GPU: {gpu_summary}"))
                                .font(type_::MONO_CAPTION)
                                .color(t.text)
                                .wrap(),
                        )
                        .child(
                            text(ram_summary)
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary),
                        ),
                )
                .child(
                    text("This quick tour will check your Python runtime, help you optionally sign in to Hugging Face, suggest a fast lightweight starter model, and scaffold an \"Orange Cat by the Fireplace\" test project.")
                        .font(type_::BODY)
                        .color(t.text_secondary)
                        .wrap(),
                )
        }
        1 => {
            let missing_req = s.deps.missing_required().len();
            let status_line = if missing_req == 0 {
                "All required Python & media dependencies are installed and ready.".to_owned()
            } else {
                format!(
                    "{missing_req} required dependencies are missing. Click below to set up the isolated .venv automatically."
                )
            };
            let mut c = col()
                .w_full()
                .gap(10.0)
                .child(
                    text("Python & Runtime Dependencies")
                        .font(type_::TITLE)
                        .color(t.text),
                )
                .child(
                    text(status_line)
                        .font(type_::BODY)
                        .color(if missing_req == 0 {
                            ok_color
                        } else {
                            warn_color
                        })
                        .wrap(),
                );
            let mut list_box = col()
                .w_full()
                .padding(10.0)
                .gap(4.0)
                .radius(radius::SM)
                .fill(t.bg)
                .border(1.0, t.card_border);
            for item in s.deps.items.iter().take(6) {
                let badge_col = if item.installed { ok_color } else { warn_color };
                list_box = list_box.child(
                    row()
                        .w_full()
                        .justify_between()
                        .items_center()
                        .child(text(item.name.clone()).font(type_::LABEL).color(t.text))
                        .child(
                            text(if item.installed {
                                if item.detail.is_empty() {
                                    "Installed".to_owned()
                                } else {
                                    item.detail.clone()
                                }
                            } else {
                                "Missing".to_owned()
                            })
                            .font(type_::MONO_CAPTION)
                            .color(badge_col),
                        ),
                );
            }
            c = c.child(list_box);
            let btn_label = if s.dep_installing {
                "Installing dependencies..."
            } else if missing_req == 0 {
                "Re-check Dependencies"
            } else {
                "Install Required Dependencies"
            };
            c.child(row().w_full().gap(8.0).child(tip(
                primary_button(
                    "tour-install-deps",
                    btn_label,
                    accent,
                    t.knob,
                    |s: &mut State| {
                        if !s.dep_installing {
                            if s.deps.missing_required().is_empty() {
                                s.spawn_check_dependencies();
                            } else {
                                s.spawn_install_dependencies();
                            }
                        }
                    },
                ),
                tips,
                "Create/update the isolated .venv and install required PyTorch/diffusers packages",
            )))
        }
        2 => {
            let auth_summary = match &s.hf_auth {
                HfAuthState::SignedIn { username, .. } => {
                    format!("Signed in to Hugging Face as @{username}.")
                }
                HfAuthState::SigningIn => {
                    "Waiting for Hugging Face sign-in in your browser...".to_owned()
                }
                HfAuthState::Error(e) => format!("Auth error: {e}"),
                HfAuthState::SignedOut => {
                    "Not signed in. Open models like FLUX.2-klein-4B work without logging in, while gated models require a free Hugging Face account.".to_owned()
                }
                HfAuthState::Verifying => "Checking Hugging Face credentials...".to_owned(),
            };
            let is_signed_in = matches!(&s.hf_auth, HfAuthState::SignedIn { .. });
            let is_signing_in = matches!(&s.hf_auth, HfAuthState::SigningIn);
            let mut c = col()
                .w_full()
                .gap(10.0)
                .child(
                    text("Hugging Face Sign In (Optional)")
                        .font(type_::TITLE)
                        .color(t.text),
                )
                .child(
                    text(auth_summary)
                        .font(type_::BODY)
                        .color(if is_signed_in {
                            ok_color
                        } else {
                            t.text_secondary
                        })
                        .wrap(),
                );
            if !is_signed_in {
                if is_signing_in {
                    c = c.child(secondary_button(
                        "tour-hf-oauth-cancel",
                        "Cancel Sign-In",
                        t,
                        accent,
                        |s: &mut State| s.cancel_hf_oauth_login(),
                    ));
                } else {
                    c = c
                        .child(
                            row()
                                .w_full()
                                .gap(8.0)
                                .child(tip(
                                    primary_button(
                                        "tour-hf-oauth-signin",
                                        "Sign in with Hugging Face",
                                        accent,
                                        t.knob,
                                        |s: &mut State| s.spawn_hf_oauth_login(),
                                    ),
                                    tips,
                                    "Sign in seamlessly via Hugging Face OAuth 2.0 (PKCE) in your browser",
                                ))
                                .child(tip(
                                    secondary_button(
                                        "tour-hf-create-account",
                                        "Create Free Account",
                                        t,
                                        accent,
                                        |s: &mut State| s.open_hf_signup_in_browser(),
                                    ),
                                    tips,
                                    "Create a free Hugging Face account in your browser",
                                )),
                        )
                        .child(
                            el().key("tour-hf-token-fallback-toggle")
                                .role("button")
                                .label("Toggle manual token entry")
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .on_press(|s: &mut State| {
                                    s.hf_show_token_fallback = !s.hf_show_token_fallback;
                                })
                                .child(
                                    text(if s.hf_show_token_fallback {
                                        "Hide manual token entry ▾"
                                    } else {
                                        "Or paste an access token ▸"
                                    })
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text_secondary),
                                ),
                        );
                    if s.hf_show_token_fallback {
                        c = c.child(
                            row()
                                .w_full()
                                .gap(8.0)
                                .items_center()
                                .child(
                                    secret_input(&s.hf_token_input, type_::BODY)
                                        .key("tour-hf-token-input")
                                        .label("Hugging Face Access Token")
                                        .placeholder("hf_...", t.text_secondary)
                                        .grow(1.0)
                                        .min_w(160.0)
                                        .px(10.0)
                                        .py(6.0)
                                        .radius(radius::SM)
                                        .fill(t.bg)
                                        .border(1.0, t.card_border)
                                        .color(t.text)
                                        .on_secret_edit(|s: &mut State| &mut s.hf_token_input)
                                        .on_submit(|s: &mut State, _tx: &mut Tx| {
                                            s.submit_hf_login()
                                        }),
                                )
                                .child(primary_button(
                                    "tour-hf-signin",
                                    "Sign In",
                                    accent,
                                    t.knob,
                                    |s: &mut State| s.submit_hf_login(),
                                ))
                                .child(secondary_button(
                                    "tour-hf-get-token",
                                    "Create Token",
                                    t,
                                    accent,
                                    |s: &mut State| s.open_hf_signin_in_browser(),
                                )),
                        );
                    }
                }
            }
            c
        }
        3 => {
            let dl_line = match &s.hf_download {
                DownloadState::Downloading {
                    repo_id,
                    detail,
                    progress,
                    ..
                } => {
                    let pct = progress
                        .map(|f| format!("{:.0}% — ", f * 100.0))
                        .unwrap_or_default();
                    Some(format!("Downloading {repo_id}: {pct}{detail}"))
                }
                DownloadState::Idle => None,
            };
            let mut c = col()
                .w_full()
                .gap(10.0)
                .child(
                    text("Download a Lightweight Starter Model")
                        .font(type_::TITLE)
                        .color(t.text),
                )
                .child(
                    text("To run your first local image generation quickly (no LLM prompt expansion needed), we recommend FLUX.2-klein-4B — an open Apache-2.0 4-step text-to-image model.")
                        .font(type_::BODY)
                        .color(t.text_secondary)
                        .wrap(),
                )
                .child(
                    col()
                        .w_full()
                        .padding(10.0)
                        .gap(6.0)
                        .radius(radius::SM)
                        .fill(t.bg)
                        .border(1.0, t.card_border)
                        .child(
                            text(if let Some(cached) = &cached_starter_name {
                                format!("Image model already cached: {cached}")
                            } else if starter_incomplete {
                                format!("Incomplete download detected: {starter_model_id} (resume to finish missing weights)")
                            } else {
                                format!("Recommended: {starter_model_id}")
                            })
                            .font(type_::MONO_CAPTION)
                            .color(if has_cached_image_model {
                                ok_color
                            } else if starter_incomplete {
                                warn_color
                            } else {
                                accent
                            })
                            .wrap(),
                        )
                        .child(
                            text("4 inference steps · Text-to-Image · Works out of the box without LLM expansion")
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary)
                                .wrap(),
                        ),
                );
            if let Some(line) = dl_line {
                c = c.child(text(line).font(type_::MONO_CAPTION).color(accent).wrap());
            }
            if !has_cached_image_model {
                let is_running = s.hf_download.is_downloading();
                c = c.child(
                    row().w_full().gap(8.0).child(tip(
                        primary_button(
                            "tour-download-starter",
                            if is_running {
                                "Downloading..."
                            } else if starter_incomplete {
                                "Resume FLUX.2-klein-4B"
                            } else {
                                "Download FLUX.2-klein-4B"
                            },
                            accent,
                            t.knob,
                            |s: &mut State| {
                                if !s.hf_download.is_downloading() {
                                    s.spawn_hf_download(
                                        "black-forest-labs/FLUX.2-klein-4B".to_owned(),
                                    );
                                }
                            },
                        ),
                        tips,
                        "Download the lightweight open FLUX.2-klein-4B model to your local Hugging Face cache",
                    )),
                );
            }
            c
        }
        _ => {
            let model_preview = cached_starter_name.unwrap_or_else(|| starter_model_id.to_owned());
            col()
                .w_full()
                .gap(10.0)
                .child(
                    text("Create Your First Test Project")
                        .font(type_::TITLE)
                        .color(t.text),
                )
                .child(
                    text("Let's create a ready-to-run starter project called \"Orange Cat by the Fireplace\" with a single queued text-to-image work item (4 steps, 1024x1024, no LLM expansion).")
                        .font(type_::BODY)
                        .color(t.text_secondary)
                        .wrap(),
                )
                .child(
                    col()
                        .w_full()
                        .padding(10.0)
                        .gap(4.0)
                        .radius(radius::SM)
                        .fill(t.bg)
                        .border(1.0, t.card_border)
                        .child(
                            text(format!("Model: {model_preview}"))
                                .font(type_::MONO_CAPTION)
                                .color(accent)
                                .wrap(),
                        )
                        .child(
                            text("Prompt: \"A cozy orange tabby cat curled up peacefully asleep on a soft woven rug in front of a crackling stone fireplace, warm golden firelight...\"")
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary)
                                .wrap(),
                        ),
                )
                .child(
                    text("Once created, simply click Run Queue in the bottom-right Working Queue panel to generate your first image!")
                        .font(type_::BODY)
                        .color(t.text)
                        .wrap(),
                )
        }
    };

    let mut footer_right = row().gap(8.0);
    if step > 0 {
        footer_right = footer_right.child(secondary_button(
            "tour-back",
            "Back",
            t,
            accent,
            |s: &mut State| {
                s.tour_step = s.tour_step.saturating_sub(1);
            },
        ));
    }
    if step < 4 {
        footer_right = footer_right.child(primary_button(
            "tour-next",
            "Next",
            accent,
            t.knob,
            |s: &mut State| {
                s.tour_step = (s.tour_step + 1).min(4);
            },
        ));
    } else {
        footer_right = footer_right.child(primary_button(
            "tour-create-starter",
            "Create Starter Project & Finish",
            accent,
            t.knob,
            |s: &mut State| s.create_starter_cat_project(),
        ));
    }

    let dialog = col()
        .key("welcome-tour-modal")
        .w(560.0)
        .padding(18.0)
        .gap(12.0)
        .radius(radius::LG)
        .fill(t.card)
        .border(1.0, accent.alpha(0.55))
        .shadow(10.0, 28.0, t.shadow)
        .child(
            row()
                .w_full()
                .justify_between()
                .items_center()
                .child(
                    row()
                        .items_center()
                        .gap(8.0)
                        .child(icon(&ICON_APP_L, 22.0))
                        .child(text("ligma Welcome Tour").font(type_::TITLE).color(t.text)),
                )
                .child(
                    text(format!("Step {} of 5", step + 1))
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary),
                ),
        )
        .child(step_pills)
        .child(hairline(t.separator))
        .child(step_body)
        .child(hairline(t.separator))
        .child(
            row()
                .w_full()
                .justify_between()
                .items_center()
                .child(tip(
                    secondary_button("tour-skip", "Skip Tour", t, accent, |s: &mut State| {
                        s.finish_welcome_tour()
                    }),
                    tips,
                    "Close the tour (you can relaunch it anytime from Settings)",
                ))
                .child(footer_right),
        );

    el().key("welcome-tour-backdrop")
        .absolute(0.0, 0.0)
        .w_full()
        .h_full()
        .center()
        .fill(Color::srgba_u8(0, 0, 0, 155))
        .child(dialog)
}
