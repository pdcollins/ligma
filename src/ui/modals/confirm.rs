//! Confirmation modals for destructive actions, model changes, output clearing, and restores.

use rune::tok::{Theme, radius, type_};
use rune::{Color, Cursor, El, ScrollSpec, col, el, hairline, row, text, text_input};

use super::{danger_button, modal_backdrop, modal_card, modal_checkbox_row, modal_footer_with_esc};
use crate::hf::cache::{self, CachedModel, ModelCategory};
use crate::ui::widgets::{primary_button, secondary_button, secondary_button_tx, tip};
use crate::{
    AttachCharacterShotModalState, AttachCharacterShotTab, DeleteAssetConfirmState,
    DeleteFolderConfirmState, DeleteHfVariantConfirmState, DeleteMultiConfirmState,
    DeleteOutputConfirmState, DeleteProjectConfirmState, DeleteUnlinkedOutputsConfirmState,
    DeleteWorkItemConfirmState, ModelChangeConfirmState, RestoreOutputModalState,
    RewriteCharacterShotsConfirmState, State,
};

pub(crate) fn delete_project_confirm_modal(
    confirm: &DeleteProjectConfirmState,
    dark: bool,
    tips: bool,
    t: Theme,
    accent: Color,
) -> El {
    let danger = crate::ui::widgets::semantic_colors(dark).danger;
    let name_exp = confirm.name.clone();
    let path_exp = confirm.path.clone();

    let actions = row()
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
                move |s: &mut State, tx| {
                    s.export_bundle_then_delete_project(name_exp.clone(), path_exp.clone(), tx);
                },
            ),
            tips,
            "Choose where to save a .ligma-bundle backup archive first, then delete the project folder and unlink it",
        ))
        .child(tip(
            danger_button(
                "delete-project-confirm",
                "Delete Project",
                "Confirm delete project",
                danger,
                t.knob,
                |s: &mut State| {
                    if let Some(c) = s.delete_project_confirm.clone() {
                        s.execute_delete_project(c.path);
                    }
                },
            ),
            tips,
            "Permanently delete the project directory from disk and remove it from Linked Projects",
        ));

    let dialog = modal_card("delete-project-confirm-modal", 520.0, danger.alpha(0.55), t)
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
        .child(hairline(t.separator))
        .child(modal_footer_with_esc(actions, t));

    modal_backdrop("delete-project-confirm-backdrop", dialog)
}

pub(crate) fn delete_work_item_confirm_modal(
    confirm: &DeleteWorkItemConfirmState,
    dark: bool,
    t: Theme,
    accent: Color,
) -> El {
    let danger = crate::ui::widgets::semantic_colors(dark).danger;
    let deps_list = confirm.dependent_names.join(", ");

    let actions = row()
        .gap(8.0)
        .child(secondary_button(
            "delete-wi-cancel",
            "Cancel",
            t,
            accent,
            |s: &mut State| s.delete_work_item_confirm = None,
        ))
        .child(danger_button(
            "delete-wi-confirm",
            "Delete All",
            "Confirm delete work item and dependents",
            danger,
            t.knob,
            |s: &mut State| s.confirm_delete_work_item_cascade(),
        ));

    let dialog = modal_card("delete-wi-confirm-modal", 460.0, danger.alpha(0.55), t)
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
        .child(hairline(t.separator))
        .child(modal_footer_with_esc(actions, t));

    modal_backdrop("delete-wi-confirm-backdrop", dialog)
}

pub(crate) fn delete_output_confirm_modal(
    confirm: &DeleteOutputConfirmState,
    dark: bool,
    t: Theme,
    accent: Color,
) -> El {
    let danger = crate::ui::widgets::semantic_colors(dark).danger;
    let actions = row()
        .gap(8.0)
        .child(secondary_button(
            "delete-output-cancel",
            "Cancel",
            t,
            accent,
            |s: &mut State| s.delete_output_confirm = None,
        ))
        .child(danger_button(
            "delete-output-confirm",
            "Delete Output",
            "Confirm delete output",
            danger,
            t.knob,
            |s: &mut State| {
                if let Some(c) = s.delete_output_confirm.clone() {
                    s.execute_delete_output(c.rel_path, c.output_record_id, c.dont_ask_again);
                }
            },
        ));

    let dialog = modal_card("delete-output-confirm-modal", 440.0, danger.alpha(0.55), t)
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
        .child(modal_checkbox_row(
            "delete-output-dont-ask-row",
            confirm.dont_ask_again,
            "Don't ask again (can be re-enabled in Settings)",
            t,
            accent,
            |s: &mut State| {
                if let Some(c) = s.delete_output_confirm.as_mut() {
                    c.dont_ask_again = !c.dont_ask_again;
                }
            },
        ))
        .child(hairline(t.separator))
        .child(modal_footer_with_esc(actions, t));

    modal_backdrop("delete-output-confirm-backdrop", dialog)
}

pub(crate) fn delete_asset_confirm_modal(
    confirm: &DeleteAssetConfirmState,
    dark: bool,
    t: Theme,
    accent: Color,
) -> El {
    let danger = crate::ui::widgets::semantic_colors(dark).danger;
    let actions = row()
        .gap(8.0)
        .child(secondary_button(
            "delete-asset-cancel",
            "Cancel",
            t,
            accent,
            |s: &mut State| s.delete_asset_confirm = None,
        ))
        .child(danger_button(
            "delete-asset-confirm",
            "Delete Copy",
            "Confirm delete asset copy",
            danger,
            t.knob,
            |s: &mut State| {
                if let Some(c) = s.delete_asset_confirm.clone() {
                    s.execute_delete_asset(c.rel_path, c.dont_ask_again);
                }
            },
        ));

    let dialog = modal_card("delete-asset-confirm-modal", 440.0, danger.alpha(0.55), t)
        .child(
            text("Delete Imported Asset Copy?")
                .font(type_::TITLE)
                .color(danger),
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
        .child(modal_checkbox_row(
            "delete-asset-dont-ask-row",
            confirm.dont_ask_again,
            "Don't ask again (can be re-enabled in Settings)",
            t,
            accent,
            |s: &mut State| {
                if let Some(c) = s.delete_asset_confirm.as_mut() {
                    c.dont_ask_again = !c.dont_ask_again;
                }
            },
        ))
        .child(hairline(t.separator))
        .child(modal_footer_with_esc(actions, t));

    modal_backdrop("delete-asset-confirm-backdrop", dialog)
}

pub(crate) fn delete_folder_confirm_modal(
    confirm: &DeleteFolderConfirmState,
    dark: bool,
    t: Theme,
    accent: Color,
) -> El {
    let danger = crate::ui::widgets::semantic_colors(dark).danger;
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

    let actions = row()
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
        .child(danger_button(
            "delete-folder-and-contents",
            "Delete Folder & Contents",
            "Confirm delete folder and contents",
            danger,
            t.knob,
            |s: &mut State| {
                if let Some(c) = s.delete_folder_confirm.clone() {
                    s.execute_delete_folder(c.section, c.folder_id, true);
                }
            },
        ));

    let dialog = modal_card("delete-folder-confirm-modal", 520.0, danger.alpha(0.55), t)
        .child(
            text(format!("Delete {sec_label} Folder \"{}\"?", confirm.folder_name))
                .font(type_::TITLE)
                .color(danger),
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
        .child(hairline(t.separator))
        .child(modal_footer_with_esc(actions, t));

    modal_backdrop("delete-folder-confirm-backdrop", dialog)
}

pub(crate) fn delete_unlinked_outputs_confirm_modal(
    confirm: &DeleteUnlinkedOutputsConfirmState,
    dark: bool,
    t: Theme,
    accent: Color,
) -> El {
    let danger = crate::ui::widgets::semantic_colors(dark).danger;
    let count = confirm.targets.len();
    let size_suffix = if confirm.total_bytes > 0 {
        format!(" ({})", cache::format_bytes(confirm.total_bytes))
    } else {
        String::new()
    };
    let btn_label = format!("Delete {count} Unlinked");

    let max_preview = 6usize;
    let mut preview_lines: Vec<String> = confirm
        .display_names
        .iter()
        .take(max_preview)
        .map(|name| format!("• {name}"))
        .collect();
    if confirm.display_names.len() > max_preview {
        preview_lines.push(format!(
            "…and {} more",
            confirm.display_names.len() - max_preview
        ));
    }

    let actions = row()
        .gap(8.0)
        .child(secondary_button(
            "delete-unlinked-cancel",
            "Cancel",
            t,
            accent,
            |s: &mut State| s.delete_unlinked_outputs_confirm = None,
        ))
        .child(danger_button(
            "delete-unlinked-confirm",
            &btn_label,
            "Confirm delete unlinked outputs",
            danger,
            t.knob,
            |s: &mut State| s.execute_delete_unlinked_outputs(),
        ));

    let kept_note = if confirm.linked_kept_count > 0 {
        format!(
            "{} linked output(s) in {} will be preserved (latest work item outputs, chained/referenced inputs, selected or anchored Character shots, LoRA weights, and active/queued runs).",
            confirm.linked_kept_count, confirm.scope_label
        )
    } else {
        "Only outputs not tied to any live or queued work item are included (latest outputs, chained/referenced inputs, selected or anchored Character shots, and LoRA weights are always preserved).".to_owned()
    };

    let mut dialog = modal_card("delete-unlinked-confirm-modal", 480.0, danger.alpha(0.55), t)
        .child(
            text(format!("Delete {count} Unlinked Output(s)?"))
                .font(type_::TITLE)
                .color(danger),
        )
        .child(
            text(format!(
                "Permanently delete {count} unlinked output file(s){size_suffix} from {} and remove them from Outputs history?",
                confirm.scope_label
            ))
            .font(type_::BODY)
            .color(t.text)
            .wrap(),
        );
    if !preview_lines.is_empty() {
        dialog = dialog.child(
            col()
                .w_full()
                .padding(8.0)
                .radius(radius::SM)
                .fill(danger.alpha(0.08))
                .border(1.0, danger.alpha(0.28))
                .child(
                    text(preview_lines.join("\n"))
                        .font(type_::MONO_CAPTION)
                        .color(t.text)
                        .wrap(),
                ),
        );
    }
    dialog = dialog
        .child(
            text(kept_note)
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        )
        .child(hairline(t.separator))
        .child(modal_footer_with_esc(actions, t));

    modal_backdrop("delete-unlinked-confirm-backdrop", dialog)
}

pub(crate) fn delete_multi_confirm_modal(
    confirm: &DeleteMultiConfirmState,
    dark: bool,
    t: Theme,
    accent: Color,
) -> El {
    let danger = crate::ui::widgets::semantic_colors(dark).danger;
    let count = confirm.keys.len();
    let (title, body_msg, note_msg, btn_label) = match confirm.section {
        crate::project::TreeSectionKind::Assets => (
            format!("Delete {count} Imported Asset Copies?"),
            format!(
                "Remove {count} selected asset(s) from this project and delete their copied files from disk?"
            ),
            "This only deletes the copies stored inside this project's assets/ folder. Your original source files outside the project will NOT be deleted, and any work items referencing these assets keep their preserved copies.",
            format!("Delete {count} Assets"),
        ),
        crate::project::TreeSectionKind::Outputs => (
            format!("Delete {count} Generated Outputs?"),
            format!(
                "Permanently delete {count} selected output file(s) from disk and remove them from Outputs history?"
            ),
            "Any work item using these outputs as a reference keeps its preserved copy; producing work items will show Output: n/a until regenerated.",
            format!("Delete {count} Outputs"),
        ),
    };

    let max_preview = 6usize;
    let mut preview_lines: Vec<String> = confirm
        .display_names
        .iter()
        .take(max_preview)
        .map(|name| format!("• {name}"))
        .collect();
    if confirm.display_names.len() > max_preview {
        preview_lines.push(format!(
            "…and {} more",
            confirm.display_names.len() - max_preview
        ));
    }

    let actions = row()
        .gap(8.0)
        .child(secondary_button(
            "delete-multi-cancel",
            "Cancel",
            t,
            accent,
            |s: &mut State| s.delete_multi_confirm = None,
        ))
        .child(danger_button(
            "delete-multi-confirm",
            btn_label,
            "Confirm delete selected items",
            danger,
            t.knob,
            |s: &mut State| {
                if let Some(c) = s.delete_multi_confirm.clone() {
                    s.execute_delete_selected(c.section, c.keys);
                }
            },
        ));

    let dialog = modal_card("delete-multi-confirm-modal", 480.0, danger.alpha(0.55), t)
        .child(text(title).font(type_::TITLE).color(danger))
        .child(text(body_msg).font(type_::BODY).color(t.text).wrap())
        .child(
            col()
                .w_full()
                .padding(10.0)
                .radius(radius::SM)
                .fill(danger.alpha(0.10))
                .border(1.0, danger.alpha(0.30))
                .child(
                    text(preview_lines.join("\n"))
                        .font(type_::MONO_CAPTION)
                        .color(t.text)
                        .wrap(),
                ),
        )
        .child(
            text(note_msg)
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        )
        .child(hairline(t.separator))
        .child(modal_footer_with_esc(actions, t));

    modal_backdrop("delete-multi-confirm-backdrop", dialog)
}

pub(crate) fn model_change_confirm_modal(
    confirm: &ModelChangeConfirmState,
    dark: bool,
    t: Theme,
    accent: Color,
) -> El {
    let warn = crate::ui::widgets::semantic_colors(dark).warn;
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

    let actions = row()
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
            t.knob,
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
        ));

    let dialog = modal_card("model-change-confirm-modal", 460.0, warn.alpha(0.55), t)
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
        .child(modal_checkbox_row(
            "model-change-dont-ask-row",
            confirm.dont_ask_again,
            "Don't warn again on model change (can be re-enabled in Settings)",
            t,
            accent,
            |s: &mut State| {
                if let Some(c) = s.model_change_confirm.as_mut() {
                    c.dont_ask_again = !c.dont_ask_again;
                }
            },
        ))
        .child(hairline(t.separator))
        .child(modal_footer_with_esc(actions, t));

    modal_backdrop("model-change-confirm-backdrop", dialog)
}

pub(crate) fn restore_output_modal(modal: &RestoreOutputModalState, t: Theme, accent: Color) -> El {
    let actions = row()
        .flex_wrap()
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
            t.knob,
            |s: &mut State| {
                if let Some(m) = s.restore_output_modal.clone() {
                    s.execute_restore_from_output(m.record_id, false, m.make_default);
                }
            },
        ));

    let dialog = modal_card("restore-output-modal", 510.0, t.card_border, t)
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
        .child(modal_checkbox_row(
            "restore-output-default-row",
            modal.make_default,
            "Make default behavior & don't ask again (changeable in Settings)",
            t,
            accent,
            |s: &mut State| {
                if let Some(m) = s.restore_output_modal.as_mut() {
                    m.make_default = !m.make_default;
                }
            },
        ))
        .child(hairline(t.separator))
        .child(modal_footer_with_esc(actions, t));

    modal_backdrop("restore-output-backdrop", dialog)
}

pub(crate) fn clear_outputs_confirm_modal(s: &State, t: Theme, accent: Color) -> El {
    let danger = crate::ui::widgets::semantic_colors(s.config.dark_mode).danger;
    let file_count = s.project_files.outputs.len();
    let hist_count = s
        .active_project
        .as_ref()
        .map(|h| h.project.output_history.len())
        .unwrap_or(0);
    let total_size = cache::format_bytes(s.project_files.outputs_bytes);

    let actions = row()
        .gap(8.0)
        .child(secondary_button(
            "clear-outputs-cancel",
            "Cancel",
            t,
            accent,
            |s: &mut State| s.clear_outputs_modal_open = false,
        ))
        .child(danger_button(
            "clear-outputs-confirm",
            "Clear All Outputs",
            "Confirm clear all outputs",
            danger,
            t.knob,
            |s: &mut State| s.spawn_clear_all_outputs(),
        ));

    let dialog = modal_card("clear-outputs-modal", 430.0, danger.alpha(0.55), t)
        .child(
            text("Clear All Outputs?")
                .font(type_::TITLE)
                .color(danger),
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
        .child(modal_footer_with_esc(actions, t));

    modal_backdrop("clear-outputs-backdrop", dialog)
}

pub(crate) fn hf_delete_confirm_modal(
    model: &CachedModel,
    dark: bool,
    t: Theme,
    accent: Color,
) -> El {
    let danger = crate::ui::widgets::semantic_colors(dark).danger;
    let model_to_delete = model.clone();
    let size_label = cache::format_bytes(model.size_bytes);

    let actions = row()
        .gap(8.0)
        .child(secondary_button(
            "hf-delete-cancel",
            "Cancel",
            t,
            accent,
            |s: &mut State| s.hf_confirm_delete = None,
        ))
        .child(danger_button(
            "hf-delete-confirm",
            "Delete",
            "Confirm delete model",
            danger,
            t.knob,
            move |s: &mut State| {
                s.spawn_delete_hf_model(model_to_delete.clone());
            },
        ));

    let dialog = modal_card("hf-delete-modal", 420.0, danger.alpha(0.55), t)
        .child(
            text("Delete Cached Model?")
                .font(type_::TITLE)
                .color(danger),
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
        .child(modal_footer_with_esc(actions, t));

    modal_backdrop("hf-delete-modal-backdrop", dialog)
}

pub(crate) fn hf_delete_variant_confirm_modal(
    req: &DeleteHfVariantConfirmState,
    dark: bool,
    t: Theme,
    accent: Color,
) -> El {
    let danger = crate::ui::widgets::semantic_colors(dark).danger;
    let req_to_delete = req.clone();
    let size_label = cache::format_bytes(req.size_bytes);
    let extra_note = if req.model.category == ModelCategory::Lora || req.model.lora.is_some() {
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

    let actions = row()
        .gap(8.0)
        .child(secondary_button(
            "hf-delete-variant-cancel",
            "Cancel",
            t,
            accent,
            |s: &mut State| s.hf_confirm_delete_variant = None,
        ))
        .child(danger_button(
            "hf-delete-variant-confirm",
            "Delete Variant",
            "Confirm delete variant",
            danger,
            t.knob,
            move |s: &mut State| {
                s.spawn_delete_hf_variant(req_to_delete.clone());
            },
        ));

    let dialog = modal_card("hf-delete-variant-modal", 440.0, danger.alpha(0.55), t)
        .child(
            text(format!("Delete Variant {}?", req.variant_label))
                .font(type_::TITLE)
                .color(danger),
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
        .child(modal_footer_with_esc(actions, t));

    modal_backdrop("hf-delete-variant-modal-backdrop", dialog)
}

pub(crate) fn rewrite_character_shots_confirm_modal(
    confirm: &RewriteCharacterShotsConfirmState,
    dark: bool,
    t: Theme,
    accent: Color,
) -> El {
    let warn = crate::ui::widgets::semantic_colors(dark).warn;
    let danger = crate::ui::widgets::semantic_colors(dark).danger;
    let wi_id = confirm.work_item_id.clone();
    let clear_cands = confirm.clear_stage2_candidates;

    let actions = row()
        .gap(8.0)
        .child(secondary_button(
            "rewrite-char-shots-cancel",
            "Cancel",
            t,
            accent,
            |s: &mut State| s.rewrite_character_shots_confirm = None,
        ))
        .child(danger_button(
            "rewrite-char-shots-confirm",
            format!("Rewrite All {} Shots", confirm.target_count),
            "Confirm destructive rewrite of all Stage 2 shots via Local LLM",
            danger,
            t.knob,
            move |s: &mut State| {
                s.rewrite_character_shots_confirm = None;
                s.spawn_tailor_character_shots(wi_id.clone(), clear_cands);
            },
        ));

    let mut dialog = modal_card("rewrite-char-shots-modal", 520.0, warn.alpha(0.65), t)
        .child(
            text(format!("Rewrite All Stage 2 Shots for \"{}\"?", confirm.character_name))
                .font(type_::TITLE)
                .color(warn),
        )
        .child(
            text(format!(
                "Local LLM will author a completely fresh {}-shot Stage 2 list from scratch tailored to theme \"{}\", your character traits, and your signature concept tags — replacing every existing Stage 2 shot (no generic defaults). Stage 1 anchors are preserved.",
                confirm.target_count, confirm.theme
            ))
            .font(type_::BODY)
            .color(t.text)
            .wrap(),
        )
        .child(
            col()
                .w_full()
                .padding(10.0)
                .gap(4.0)
                .radius(radius::SM)
                .fill(accent.alpha(0.10))
                .border(1.0, accent.alpha(0.30))
                .child(
                    text("PLANNED SHOT DISTRIBUTION")
                        .font(type_::SECTION)
                        .color(accent),
                )
                .child(
                    text(confirm.plan_summary.clone())
                        .font(type_::MONO_CAPTION)
                        .color(t.text)
                        .wrap(),
                ),
        );

    if confirm.existing_stage2_candidates > 0 {
        dialog = dialog.child(modal_checkbox_row(
            "rewrite-char-clear-cands",
            confirm.clear_stage2_candidates,
            "Clear existing Stage 2 candidate links (generated files stay safe in Outputs for reuse)",
            t,
            accent,
            |s: &mut State| {
                if let Some(c) = s.rewrite_character_shots_confirm.as_mut() {
                    c.clear_stage2_candidates = !c.clear_stage2_candidates;
                }
            },
        ));
    }

    dialog = dialog
        .child(hairline(t.separator))
        .child(modal_footer_with_esc(actions, t));

    modal_backdrop("rewrite-char-shots-backdrop", dialog)
}

pub(crate) fn attach_character_shot_modal(
    s: &State,
    modal: &AttachCharacterShotModalState,
    t: Theme,
    accent: Color,
) -> El {
    let query = s.attach_shot_search.text.trim().to_ascii_lowercase();
    let wi_id_browse = modal.work_item_id.clone();
    let sid_browse = modal.shot_id.clone();

    let tab_btn = |key: &'static str, label: &'static str, tab: AttachCharacterShotTab| -> El {
        let active = modal.tab == tab;
        el().key(key)
            .role("tab")
            .label(label)
            .focusable(true)
            .cursor(Cursor::Pointer)
            .px(10.0)
            .py(4.0)
            .radius(radius::SM)
            .fill(if active { accent } else { t.control_track })
            .hover_fill(if active {
                accent.mix(Color::WHITE, 0.12)
            } else {
                t.hover
            })
            .on_press(move |s: &mut State| {
                if let Some(m) = s.attach_character_shot_modal.as_mut() {
                    m.tab = tab;
                }
            })
            .child(
                text(label)
                    .font(type_::LABEL)
                    .color(if active { Color::WHITE } else { t.text }),
            )
    };

    let mut rows: Vec<El> = Vec::new();
    if let Some(handle) = s.active_project.as_ref() {
        match modal.tab {
            AttachCharacterShotTab::Outputs => {
                let mut seen_paths = std::collections::BTreeSet::new();
                for rec in handle.project.output_history.iter().rev() {
                    if !crate::project::is_image_path(&rec.path) {
                        continue;
                    }
                    if !seen_paths.insert(rec.path.clone()) {
                        continue;
                    }
                    let disp = handle.project.output_display_name(rec);
                    if !query.is_empty()
                        && !disp.to_ascii_lowercase().contains(&query)
                        && !rec.path.to_ascii_lowercase().contains(&query)
                    {
                        continue;
                    }
                    let wid = modal.work_item_id.clone();
                    let sid = modal.shot_id.clone();
                    let oid = Some(rec.id.clone());
                    let rel = rec.path.clone();
                    let rel_prev = rec.path.clone();
                    rows.push(
                        row()
                            .key(format!("attach-out-row-{}", rec.id))
                            .w_full()
                            .px(8.0)
                            .py(5.0)
                            .radius(radius::SM)
                            .fill(t.bg.alpha(0.55))
                            .border(1.0, t.card_border)
                            .items_center()
                            .justify_between()
                            .gap(6.0)
                            .child(
                                col()
                                    .grow(1.0)
                                    .min_w(0.0)
                                    .gap(2.0)
                                    .child(text(disp).font(type_::LABEL).color(t.text).truncate())
                                    .child(
                                        text(rec.path.clone())
                                            .font(type_::MONO_CAPTION)
                                            .color(t.text_secondary)
                                            .truncate(),
                                    ),
                            )
                            .child(
                                row()
                                    .items_center()
                                    .gap(4.0)
                                    .child(
                                        el().key(format!("attach-out-prev-{}", rec.id))
                                            .role("button")
                                            .label("Preview output")
                                            .focusable(true)
                                            .cursor(Cursor::Pointer)
                                            .px(7.0)
                                            .py(3.0)
                                            .radius(4.0)
                                            .fill(t.control_track)
                                            .hover_fill(t.hover)
                                            .on_press(move |s: &mut State| {
                                                s.spawn_load_preview(rel_prev.clone());
                                            })
                                            .child(
                                                text("View")
                                                    .font(type_::MONO_CAPTION)
                                                    .color(t.text),
                                            ),
                                    )
                                    .child(
                                        el().key(format!("attach-out-pick-{}", rec.id))
                                            .role("button")
                                            .label("Attach output to shot")
                                            .focusable(true)
                                            .cursor(Cursor::Pointer)
                                            .px(8.0)
                                            .py(3.0)
                                            .radius(4.0)
                                            .fill(accent)
                                            .hover_fill(accent.mix(Color::WHITE, 0.14))
                                            .on_press(move |s: &mut State| {
                                                if s.attach_output_to_character_shot(
                                                    &wid,
                                                    &sid,
                                                    oid.clone(),
                                                    rel.clone(),
                                                ) {
                                                    s.spawn_load_preview(rel.clone());
                                                    s.attach_character_shot_modal = None;
                                                    s.status_text = format!(
                                                        "Attached existing output to shot `{sid}`"
                                                    );
                                                }
                                            })
                                            .child(
                                                text("Attach")
                                                    .font(type_::MONO_CAPTION)
                                                    .color(Color::WHITE),
                                            ),
                                    ),
                            ),
                    );
                }
            }
            AttachCharacterShotTab::Assets => {
                for asset_rel in &s.project_files.assets {
                    if !crate::project::is_image_path(asset_rel) {
                        continue;
                    }
                    let disp = handle.project.asset_display_name(asset_rel);
                    if !query.is_empty()
                        && !disp.to_ascii_lowercase().contains(&query)
                        && !asset_rel.to_ascii_lowercase().contains(&query)
                    {
                        continue;
                    }
                    let wid = modal.work_item_id.clone();
                    let sid = modal.shot_id.clone();
                    let rel = asset_rel.clone();
                    let rel_prev = asset_rel.clone();
                    rows.push(
                        row()
                            .key(format!("attach-asset-row-{asset_rel}"))
                            .w_full()
                            .px(8.0)
                            .py(5.0)
                            .radius(radius::SM)
                            .fill(t.bg.alpha(0.55))
                            .border(1.0, t.card_border)
                            .items_center()
                            .justify_between()
                            .gap(6.0)
                            .child(
                                col()
                                    .grow(1.0)
                                    .min_w(0.0)
                                    .gap(2.0)
                                    .child(text(disp).font(type_::LABEL).color(t.text).truncate())
                                    .child(
                                        text(asset_rel.clone())
                                            .font(type_::MONO_CAPTION)
                                            .color(t.text_secondary)
                                            .truncate(),
                                    ),
                            )
                            .child(
                                row()
                                    .items_center()
                                    .gap(4.0)
                                    .child(
                                        el().key(format!("attach-asset-prev-{asset_rel}"))
                                            .role("button")
                                            .label("Preview asset")
                                            .focusable(true)
                                            .cursor(Cursor::Pointer)
                                            .px(7.0)
                                            .py(3.0)
                                            .radius(4.0)
                                            .fill(t.control_track)
                                            .hover_fill(t.hover)
                                            .on_press(move |s: &mut State| {
                                                s.spawn_load_preview(rel_prev.clone());
                                            })
                                            .child(
                                                text("View")
                                                    .font(type_::MONO_CAPTION)
                                                    .color(t.text),
                                            ),
                                    )
                                    .child(
                                        el().key(format!("attach-asset-pick-{asset_rel}"))
                                            .role("button")
                                            .label("Attach asset to shot")
                                            .focusable(true)
                                            .cursor(Cursor::Pointer)
                                            .px(8.0)
                                            .py(3.0)
                                            .radius(4.0)
                                            .fill(accent)
                                            .hover_fill(accent.mix(Color::WHITE, 0.14))
                                            .on_press(move |s: &mut State| {
                                                if s.attach_asset_to_character_shot(
                                                    &wid,
                                                    &sid,
                                                    rel.clone(),
                                                ) {
                                                    s.spawn_load_preview(rel.clone());
                                                    s.attach_character_shot_modal = None;
                                                    s.status_text = format!(
                                                        "Attached existing asset to shot `{sid}`"
                                                    );
                                                }
                                            })
                                            .child(
                                                text("Attach")
                                                    .font(type_::MONO_CAPTION)
                                                    .color(Color::WHITE),
                                            ),
                                    ),
                            ),
                    );
                }
            }
        }
    }

    let mut list_box = col()
        .key("attach-shot-list")
        .w_full()
        .h(280.0)
        .min_h(0.0)
        .scroll(ScrollSpec::default())
        .gap(4.0);
    if rows.is_empty() {
        list_box = list_box.child(
            text("No matching project images found. Switch tabs, clear the filter, or click Browse File... below.")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        );
    } else {
        for r in rows {
            list_box = list_box.child(r);
        }
    }

    let actions = row()
        .gap(8.0)
        .child(secondary_button_tx(
            "attach-shot-browse-os",
            "Browse File...",
            t,
            accent,
            move |s, tx| {
                s.open_character_shot_file_picker(wi_id_browse.clone(), sid_browse.clone(), tx);
            },
        ))
        .child(secondary_button(
            "attach-shot-close",
            "Close",
            t,
            accent,
            |s: &mut State| s.attach_character_shot_modal = None,
        ));

    let dialog = modal_card("attach-char-shot-modal", 540.0, accent.alpha(0.55), t)
        .child(
            text(format!("Attach Existing Image -> {}", modal.shot_label))
                .font(type_::TITLE)
                .color(t.text),
        )
        .child(
            text("Reuse any output from earlier runs or any project asset on this shot without regenerating. You can also drag images directly from Outputs/Assets onto any shot row.")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        )
        .child(
            row()
                .w_full()
                .items_center()
                .justify_between()
                .gap(8.0)
                .child(
                    row()
                        .items_center()
                        .gap(6.0)
                        .child(tab_btn(
                            "attach-shot-tab-outputs",
                            "Outputs",
                            AttachCharacterShotTab::Outputs,
                        ))
                        .child(tab_btn(
                            "attach-shot-tab-assets",
                            "Assets",
                            AttachCharacterShotTab::Assets,
                        )),
                )
                .child(
                    text_input(&s.attach_shot_search, type_::MONO_CAPTION)
                        .key("attach-shot-search")
                        .label("Filter images by name or path")
                        .single_line()
                        .placeholder("Filter by name...", t.text_secondary)
                        .grow(1.0)
                        .min_w(140.0)
                        .px(8.0)
                        .py(4.0)
                        .radius(radius::SM)
                        .fill(t.bg.alpha(0.6))
                        .border(1.0, t.card_border)
                        .color(t.text)
                        .on_edit(|s: &mut State| &mut s.attach_shot_search),
                ),
        )
        .child(list_box)
        .child(hairline(t.separator))
        .child(modal_footer_with_esc(actions, t));

    modal_backdrop("attach-char-shot-backdrop", dialog)
}
