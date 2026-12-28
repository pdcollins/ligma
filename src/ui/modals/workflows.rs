//! Workflow modals: queue preflight warnings, new project creation, and variations batching.

use std::path::PathBuf;

use rune::tok::{Theme, radius, type_};
use rune::{Color, Cursor, El, FileDialogOptions, ScrollSpec, col, el, hairline, icon, row, text};

use super::{modal_backdrop, modal_card, modal_footer_with_esc};
use crate::hardware::WarningSeverity;
use crate::icons::ICON_FOLDER;
use crate::project;
use crate::ui::widgets::{field_input, primary_button, secondary_button, secondary_button_tx, tip};
use crate::{
    GenerateVariationsModalState, PreflightPromptState, State, default_projects_parent_dir,
};

pub(crate) fn preflight_warning_modal(
    pf: &PreflightPromptState,
    dark: bool,
    tips: bool,
    t: Theme,
    accent: Color,
) -> El {
    let sem = crate::ui::widgets::semantic_colors(dark);
    let danger = sem.danger;
    let warn_color = sem.warn;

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
                t.knob,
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

    let dialog = modal_card("preflight-modal", 620.0, t.card_border, t)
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
        .child(modal_footer_with_esc(action_row, t));

    modal_backdrop("preflight-modal-backdrop", dialog)
}

pub(crate) fn new_project_modal(s: &State, t: Theme, accent: Color) -> El {
    let preview_path = s
        .resolved_new_project_dir()
        .map(|p| p.join(project::PROJECT_FILE).display().to_string())
        .unwrap_or_else(|| "Select a directory...".to_owned());

    let mut dialog = modal_card("new-project-modal", 460.0, t.card_border, t)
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
                .color(crate::ui::widgets::semantic_colors(s.config.dark_mode).danger)
                .wrap(),
        );
    }

    dialog = dialog
        .child(hairline(t.separator))
        .child(modal_footer_with_esc(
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
            t,
        ));

    modal_backdrop("new-project-modal-backdrop", dialog)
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

    let mut dialog = modal_card("variations-modal", 430.0, t.card_border, t)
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
                .color(crate::ui::widgets::semantic_colors(s.config.dark_mode).danger)
                .wrap(),
        );
    }

    dialog = dialog
        .child(hairline(t.separator))
        .child(modal_footer_with_esc(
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
            t,
        ));

    modal_backdrop("variations-modal-backdrop", dialog)
}
