//! Projects drawer: create/open/save, portable bundle export/import, and linked project list.

use std::path::PathBuf;

use rune::tok::{Theme, radius, type_};
use rune::{Color, Cursor, El, FileDialogOptions, Tx, col, el, row, text};

use crate::hf::cache;
use crate::ui::widgets::{field_input, primary_button, secondary_button, secondary_button_tx, tip};
use crate::{DeleteProjectConfirmState, State, default_projects_parent_dir};

pub(crate) fn projects_drawer_content(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let quick_actions = row()
        .w_full()
        .gap(8.0)
        .child(
            tip(
                primary_button(
                    "project-new-modal-btn",
                    "New Project...",
                    accent,
                    t.knob,
                    |s| {
                        s.open_new_project_modal();
                    },
                ),
                tips,
                "Create a new portable project folder with project.json, assets/, prompts/, and outputs/",
            )
            .grow(1.0),
        )
        .child(
            tip(
                secondary_button_tx(
                    "project-open-browse-btn",
                    "Open Folder...",
                    t,
                    accent,
                    |s, tx| {
                        let start_dir = default_projects_parent_dir(s.active_project.as_ref());
                        let opts = FileDialogOptions {
                            title: "Open ligma project folder".to_owned(),
                            directory: Some(start_dir),
                            ..FileDialogOptions::default()
                        };
                        tx.open_folder::<State>(opts, |s, result, _tx| match result {
                            Ok(Some(path)) => s.spawn_open_project(path),
                            Ok(None) => {}
                            Err(err) => {
                                s.status_text = format!("Folder browser unavailable: {err}");
                            }
                        });
                    },
                ),
                tips,
                "Browse for an existing ligma project directory containing project.json",
            )
            .grow(1.0),
        );

    let active_card = match &s.active_project {
        Some(handle) => col()
            .key("active-project-card")
            .w_full()
            .padding(10.0)
            .gap(8.0)
            .radius(radius::MD)
            .fill(t.bg)
            .border(1.0, t.card_border)
            .child(
                row()
                    .w_full()
                    .justify_between()
                    .items_center()
                    .gap(8.0)
                    .child(
                        col()
                            .shrink()
                            .gap(2.0)
                            .child(
                                row()
                                    .items_center()
                                    .gap(6.0)
                                    .child(
                                        text(handle.project.name.clone())
                                            .shrink()
                                            .font(type_::LABEL)
                                            .color(t.text)
                                            .truncate(),
                                    )
                                    .child(
                                        text(cache::format_bytes(
                                            s.project_files.project_total_bytes,
                                        ))
                                        .key("active-project-size")
                                        .font(type_::MONO_CAPTION)
                                        .color(t.text_secondary),
                                    ),
                            )
                            .child(
                                text(handle.root.display().to_string())
                                    .w_full()
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text_secondary)
                                    .truncate(),
                            ),
                    )
                    .child(tip(
                        primary_button(
                            "project-save-btn",
                            "Save",
                            accent,
                            t.knob,
                            |s: &mut State| s.spawn_save_project(),
                        ),
                        tips,
                        "Write project.json to disk now",
                    )),
            )
            .child(
                row()
                    .w_full()
                    .gap(6.0)
                    .child(
                        tip(
                            secondary_button_tx(
                                "project-export-bundle-btn",
                                "Export Bundle...",
                                t,
                                accent,
                                |s: &mut State, tx: &mut Tx| {
                                    s.open_export_project_bundle_dialog(tx);
                                },
                            ),
                            tips,
                            "Package project.json, assets/, prompts/, and outputs/ into a single portable .ligma-bundle file",
                        )
                        .grow(1.0),
                    )
                    .child(
                        tip(
                            secondary_button_tx(
                                "project-import-bundle-btn",
                                "Import Bundle...",
                                t,
                                accent,
                                |s: &mut State, tx: &mut Tx| {
                                    s.open_import_project_bundle_dialog(tx);
                                },
                            ),
                            tips,
                            "Unpack a portable .ligma-bundle archive into a project folder and open it",
                        )
                        .grow(1.0),
                    ),
            ),
        None => col()
            .key("active-project-card")
            .w_full()
            .padding(10.0)
            .gap(8.0)
            .radius(radius::MD)
            .fill(t.bg)
            .border(1.0, t.card_border)
            .child(
                text("No project open")
                    .font(type_::BODY)
                    .color(t.text_secondary),
            )
            .child(tip(
                secondary_button_tx(
                    "project-import-bundle-btn",
                    "Import Project Bundle...",
                    t,
                    accent,
                    |s: &mut State, tx: &mut Tx| {
                        s.open_import_project_bundle_dialog(tx);
                    },
                )
                .w_full(),
                tips,
                "Unpack a portable .ligma-bundle archive exported from another machine",
            )),
    };

    let mut linked_list = col().key("linked-projects-list").w_full().gap(6.0);
    if s.config.linked_projects.is_empty() {
        linked_list = linked_list.child(
            text("No linked projects yet.")
                .font(type_::BODY)
                .color(t.text_secondary),
        );
    } else {
        let active_root = s.active_project.as_ref().map(|h| h.root.as_path());
        let danger = rune::tok::accent(2, s.config.dark_mode);
        for (idx, item) in s.config.linked_projects.iter().enumerate() {
            let is_active = active_root == Some(item.path.as_path());
            let open_path = item.path.clone();
            let unlink_path = item.path.clone();
            let del_name = item.name.clone();
            let del_path = item.path.clone();
            linked_list = linked_list.child(
                row()
                    .key(format!("linked-project-{idx}"))
                    .w_full()
                    .items_center()
                    .justify_between()
                    .gap(6.0)
                    .padding(8.0)
                    .radius(radius::SM)
                    .fill(if is_active { t.hover } else { t.bg })
                    .hover_fill(t.hover)
                    .press_fill(t.press)
                    .border(1.0, if is_active { accent } else { t.card_border })
                    .hover_border(accent.alpha(0.6))
                    .child(
                        tip(
                            col()
                                .key(format!("project-open-linked-{idx}"))
                                .role("button")
                                .label(format!("Open {}", item.name))
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .grow(1.0)
                                .min_w(0.0)
                                .gap(2.0)
                                .on_press(move |s: &mut State| {
                                    s.spawn_open_project(open_path.clone());
                                })
                                .child(
                                    text(item.name.clone())
                                        .font(type_::LABEL)
                                        .color(t.text)
                                        .truncate(),
                                )
                                .child(
                                    text(item.path.display().to_string())
                                        .w_full()
                                        .font(type_::MONO_CAPTION)
                                        .color(t.text_secondary)
                                        .truncate(),
                                ),
                            tips,
                            format!("Open project \"{}\" at {}", item.name, item.path.display()),
                        )
                        .grow(1.0)
                        .min_w(0.0),
                    )
                    .child(
                        row()
                            .items_center()
                            .gap(4.0)
                            .child(tip(
                                el().key(format!("project-unlink-{idx}"))
                                    .role("button")
                                    .label(format!("Unlink {}", item.name))
                                    .focusable(true)
                                    .cursor(Cursor::Pointer)
                                    .px(6.0)
                                    .py(2.0)
                                    .radius(radius::SM)
                                    .center()
                                    .fill(t.control_track)
                                    .hover_fill(t.hover)
                                    .on_press(move |s: &mut State| s.unlink_project(&unlink_path))
                                    .child(
                                        text("Unlink")
                                            .font(type_::MONO_CAPTION)
                                            .color(t.text_secondary),
                                    ),
                                tips,
                                "Remove this project from the Linked Projects list (keeps all project files untouched on disk)",
                            ))
                            .child(tip(
                                el().key(format!("project-delete-{idx}"))
                                    .role("button")
                                    .label(format!("Delete {}", item.name))
                                    .focusable(true)
                                    .cursor(Cursor::Pointer)
                                    .px(6.0)
                                    .py(2.0)
                                    .radius(radius::SM)
                                    .center()
                                    .fill(danger.alpha(0.14))
                                    .hover_fill(danger.alpha(0.28))
                                    .on_press(move |s: &mut State| {
                                        s.delete_project_confirm = Some(DeleteProjectConfirmState {
                                            name: del_name.clone(),
                                            path: del_path.clone(),
                                        });
                                    })
                                    .child(
                                        text("Del")
                                            .font(type_::MONO_CAPTION)
                                            .color(danger),
                                    ),
                                tips,
                                "Permanently delete this project folder from disk and unlink it (asks for confirmation and offers exporting a .ligma-bundle backup first)",
                            )),
                    ),
            );
        }
    }

    let open_form = col()
        .w_full()
        .padding(10.0)
        .gap(8.0)
        .radius(radius::MD)
        .fill(t.bg)
        .border(1.0, t.card_border)
        .child(
            field_input(
                "project-open-path",
                &s.project_open_path,
                "Paste folder or project.json",
                t,
            )
            .on_edit(|s: &mut State| &mut s.project_open_path),
        )
        .child(
            row()
                .w_full()
                .justify_between()
                .items_center()
                .gap(8.0)
                .child(
                    text("Or drop folder here")
                        .shrink()
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary)
                        .truncate(),
                )
                .child(tip(
                    secondary_button(
                        "project-open-btn",
                        "Open",
                        t,
                        accent,
                        |s: &mut State| {
                            let raw = s.project_open_path.text.trim();
                            if raw.is_empty() {
                                s.status_text = "Enter a project path to open".to_owned();
                            } else {
                                s.spawn_open_project(PathBuf::from(raw));
                            }
                        },
                    ),
                    tips,
                    "Open the project directory or project.json path entered above",
                )),
        );

    col()
        .key("projects-drawer")
        .w_full()
        .gap(12.0)
        .on_drop_files(|s: &mut State, files: &[PathBuf], _tx| {
            if let Some(first) = files.first() {
                let is_bundle = first
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("ligma-bundle"));
                if is_bundle {
                    let parent = default_projects_parent_dir(s.active_project.as_ref());
                    let stem = first
                        .file_stem()
                        .and_then(|n| n.to_str())
                        .unwrap_or("imported-project");
                    let dest = parent.join(crate::slugify_folder_name(stem));
                    s.spawn_import_project_bundle(first.clone(), dest);
                } else {
                    s.spawn_open_project(first.clone());
                }
            }
        })
        .child(quick_actions)
        .child(
            text("ACTIVE PROJECT")
                .font(type_::SECTION)
                .color(t.text_secondary),
        )
        .child(active_card)
        .child(
            text("LINKED PROJECTS")
                .font(type_::SECTION)
                .color(t.text_secondary),
        )
        .child(linked_list)
        .child(
            text("OPEN BY PATH")
                .font(type_::SECTION)
                .color(t.text_secondary),
        )
        .child(open_form)
}
