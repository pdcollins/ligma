//! Right-hand panel: Output Preview (with persistent Enable/Disable toggle and selectable
//! Error Reports) on top, separated by a draggable horizontal splitter from the relocated
//! Working Queue & Run Queue monitor on the bottom.

use std::path::Path;

use rune::tok::{self, Theme, motion, radius, type_};
use rune::{
    Color, Cursor, Drag, El, Phase, PointerPress, ScrollSpec, SurfaceFit, Tx, col, el, hairline,
    icon, row, text, text_input,
};

use crate::hf::cache;
use crate::icons::{ICON_EYE, ICON_EYE_OFF};
use crate::network::JobPhase;
use crate::ui::widgets::{secondary_button, tip};
use crate::workspace::PreviewContent;
use crate::{ContextMenuState, ContextMenuTarget, LigmaDragItem, RenameOutputSource, State};

const MIN_PREVIEW_FRAC: f32 = 0.25;
const MAX_PREVIEW_FRAC: f32 = 0.86;

pub(crate) fn preview_panel_view(s: &State, t: Theme, accent: Color) -> El {
    let preview_top = preview_top_pane(s, t, accent);
    let queue_bottom = working_queue_pane(s, t, accent);

    col()
        .key("preview-panel")
        .grow(1.0 - s.workspace_split_frac)
        .h_full()
        .min_w(200.0)
        .min_h(0.0)
        .fill(t.bg)
        .on_layout_tx(|s: &mut State, rect: [f32; 4], tx: &mut Tx| {
            tx.live_only();
            if rect[3] > 1.0 {
                s.right_panel_h = rect[3];
            }
        })
        .child(preview_top)
        .child(preview_queue_split_handle(t, accent))
        .child(queue_bottom)
}

fn preview_queue_split_handle(t: Theme, accent: Color) -> El {
    el().key("preview-queue-handle")
        .label("Resize output preview and working queue")
        .w_full()
        .h(5.0)
        .center()
        .cursor(Cursor::ResizeRow)
        .fill(t.bg.alpha(0.0))
        .hover_fill(accent.alpha(0.28))
        .press_fill(accent.alpha(0.45))
        .on_drag(
            |s: &mut State, drag: &mut Drag, _tx: &mut Tx| match drag.phase {
                Phase::Down => drag.data = s.preview_queue_split_frac,
                Phase::Move | Phase::Up => {
                    let denom = s.right_panel_h.max(200.0);
                    s.preview_queue_split_frac =
                        (drag.data + drag.dy / denom).clamp(MIN_PREVIEW_FRAC, MAX_PREVIEW_FRAC);
                }
            },
        )
        .child(hairline(t.separator))
}

fn preview_top_pane(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let subtitle = if !s.config.preview_enabled {
        Some("Disabled".to_owned())
    } else {
        match &s.preview {
            PreviewContent::Image {
                rel_path,
                bytes_len,
                ..
            } => Some(format!("{rel_path} · {}", cache::format_bytes(*bytes_len))),
            PreviewContent::Video {
                rel_path,
                bytes_len,
            } => Some(format!("{rel_path} · {}", cache::format_bytes(*bytes_len))),
            PreviewContent::Missing(rel) => Some(rel.clone()),
            PreviewContent::PendingUpstream { expected_path, .. } => Some(expected_path.clone()),
            PreviewContent::Report(r) => Some(format!("Error Report · {}", r.work_item_name)),
            PreviewContent::Empty => None,
        }
    };

    let header = row()
        .w_full()
        .h(32.0)
        .px(12.0)
        .justify_between()
        .items_center()
        .gap(8.0)
        .child(text("Preview").font(type_::SECTION).color(t.text_secondary))
        .child(
            text(subtitle.unwrap_or_default())
                .shrink()
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .truncate(),
        );

    let body = if !s.config.preview_enabled && !matches!(&s.preview, PreviewContent::Report(_)) {
        col()
            .key("preview-disabled-body")
            .grow(1.0)
            .w_full()
            .min_h(0.0)
            .padding(24.0)
            .center()
            .gap(10.0)
            .on_secondary_press(|s: &mut State, pos: PointerPress, _tx: &mut Tx| {
                s.open_dropdown = None;
                s.context_menu = Some(ContextMenuState {
                    target: ContextMenuTarget::PreviewArea,
                    x: pos.x,
                    y: pos.y,
                });
            })
            .child(
                icon(&ICON_EYE_OFF, 40.0)
                    .key("preview-disabled-icon")
                    .color(t.text_secondary),
            )
            .child(
                text("Previews are currently disabled")
                    .font(type_::LABEL)
                    .color(t.text_secondary),
            )
            .child(
                text(
                    "Use the Preview toggle below or right-click here to re-enable media previews.",
                )
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
            )
    } else {
        match &s.preview {
            PreviewContent::Image {
                rel_path, image, ..
            } => {
                let rel_ctx = rel_path.clone();
                let rec_ctx = s
                    .active_project
                    .as_ref()
                    .and_then(|h| h.project.output_record_by_path(rel_path))
                    .map(|r| r.id.clone());
                let fname = Path::new(rel_path)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or(rel_path)
                    .to_owned();
                let drag_payload = if rec_ctx.is_some() || rel_path.starts_with("outputs/") {
                    LigmaDragItem::Output {
                        output_id: rec_ctx.clone(),
                        rel_path: rel_path.clone(),
                    }
                } else {
                    LigmaDragItem::Asset {
                        rel_path: rel_path.clone(),
                    }
                };
                let is_renaming =
                    s.renaming_output_rel_path.as_deref() == Some(rel_path.as_str())
                        && s.renaming_output_source == Some(RenameOutputSource::PreviewBar);

                let mut body_col = col()
                    .key("preview-image-body")
                    .grow(1.0)
                    .w_full()
                    .min_h(0.0)
                    .padding(14.0)
                    .gap(8.0)
                    .on_secondary_press(move |s: &mut State, pos: PointerPress, _tx: &mut Tx| {
                        s.open_dropdown = None;
                        s.context_menu = Some(ContextMenuState {
                            target: ContextMenuTarget::Output {
                                rel_path: rel_ctx.clone(),
                                output_record_id: rec_ctx.clone(),
                                from_preview: true,
                            },
                            x: pos.x,
                            y: pos.y,
                        });
                    });

                if is_renaming {
                    body_col = body_col.child(
                        row()
                            .key("preview-rename-bar")
                            .w_full()
                            .items_center()
                            .gap(6.0)
                            .padding(6.0)
                            .radius(radius::SM)
                            .fill(t.card)
                            .border(1.0, accent)
                            .child(
                                text("Rename:")
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text_secondary),
                            )
                            .child(
                                text_input(&s.rename_output_edit, type_::MONO_CAPTION)
                                    .key("preview-rename-input")
                                    .label("Rename output file")
                                    .autofocus()
                                    .grow(1.0)
                                    .min_w(100.0)
                                    .px(6.0)
                                    .py(3.0)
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
                                el().key("preview-rename-save")
                                    .role("button")
                                    .label("Confirm rename")
                                    .focusable(true)
                                    .cursor(Cursor::Pointer)
                                    .px(8.0)
                                    .py(3.0)
                                    .radius(4.0)
                                    .fill(accent)
                                    .on_press(|s: &mut State| s.commit_rename_output())
                                    .child(text("Save").font(type_::MONO_CAPTION).color(t.knob)),
                            )
                            .child(
                                el().key("preview-rename-cancel")
                                    .role("button")
                                    .label("Cancel rename")
                                    .focusable(true)
                                    .cursor(Cursor::Pointer)
                                    .px(6.0)
                                    .py(3.0)
                                    .radius(4.0)
                                    .fill(t.control_track)
                                    .on_press(|s: &mut State| s.cancel_rename_output())
                                    .child(
                                        text("Esc")
                                            .font(type_::MONO_CAPTION)
                                            .color(t.text_secondary),
                                    ),
                            ),
                    );
                }

                tip(
                    body_col.child(
                        el().key("preview-image-frame")
                            .grow(1.0)
                            .w_full()
                            .min_h(0.0)
                            .radius(radius::MD)
                            .clip_rounded(radius::MD)
                            .fill(t.card)
                            .border(1.0, t.card_border)
                            .cursor(Cursor::Grab)
                            .role("img")
                            .label(format!("Preview of {rel_path}"))
                            .drag_payload(drag_payload)
                            .drag_preview_label(format!("Image: {fname}"))
                            .pixels_fit(image.pixels(), SurfaceFit::Fit),
                    ),
                    tips,
                    "Drag image onto any work item to use as an input · Right-click to rename, show in file browser, export, restore, or disable previews",
                )
            }
            PreviewContent::Video {
                rel_path,
                bytes_len,
            } => {
                let rel_ctx = rel_path.clone();
                let rec_ctx = s
                    .active_project
                    .as_ref()
                    .and_then(|h| h.project.output_record_by_path(rel_path))
                    .map(|r| r.id.clone());
                let fname = Path::new(rel_path)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or(rel_path)
                    .to_owned();
                let drag_payload = if rec_ctx.is_some() || rel_path.starts_with("outputs/") {
                    LigmaDragItem::Output {
                        output_id: rec_ctx.clone(),
                        rel_path: rel_path.clone(),
                    }
                } else {
                    LigmaDragItem::Asset {
                        rel_path: rel_path.clone(),
                    }
                };
                tip(
                    col()
                        .key("preview-video-body")
                        .grow(1.0)
                        .w_full()
                        .min_h(0.0)
                        .padding(20.0)
                        .center()
                        .gap(8.0)
                        .on_secondary_press(move |s: &mut State, pos: PointerPress, _tx: &mut Tx| {
                            s.open_dropdown = None;
                            s.context_menu = Some(ContextMenuState {
                                target: ContextMenuTarget::Output {
                                    rel_path: rel_ctx.clone(),
                                    output_record_id: rec_ctx.clone(),
                                    from_preview: true,
                                },
                                x: pos.x,
                                y: pos.y,
                            });
                        })
                        .child(
                            col()
                                .padding(16.0)
                                .gap(6.0)
                                .radius(radius::MD)
                                .fill(t.card)
                                .border(1.0, accent.alpha(0.5))
                                .cursor(Cursor::Grab)
                                .drag_payload(drag_payload)
                                .drag_preview_label(format!("Video: {fname}"))
                                .child(
                                    text("Video Output Ready")
                                        .font(type_::LABEL)
                                        .color(t.text),
                                )
                                .child(
                                    text(rel_path.clone())
                                        .font(type_::MONO_CAPTION)
                                        .color(accent),
                                )
                                .child(
                                    text(format!("File size: {}", cache::format_bytes(*bytes_len)))
                                        .font(type_::MONO_CAPTION)
                                        .color(t.text_secondary),
                                )
                                .child(
                                    text("Drag onto a Concat/Video work item · Right-click to export or show in file browser")
                                        .font(type_::MONO_CAPTION)
                                        .color(t.text_secondary)
                                        .wrap(),
                                ),
                        ),
                    tips,
                    "Drag video onto a work item to chain as clip · Right-click to show in file browser, export, or restore",
                )
            }
            PreviewContent::PendingUpstream {
                upstream_name,
                expected_path,
            } => col()
                .key("preview-pending-upstream")
                .grow(1.0)
                .w_full()
                .min_h(0.0)
                .padding(24.0)
                .center()
                .gap(8.0)
                .on_secondary_press(|s: &mut State, pos: PointerPress, _tx: &mut Tx| {
                    s.open_dropdown = None;
                    s.context_menu = Some(ContextMenuState {
                        target: ContextMenuTarget::PreviewArea,
                        x: pos.x,
                        y: pos.y,
                    });
                })
                .child(
                    col()
                        .padding(16.0)
                        .gap(6.0)
                        .radius(radius::MD)
                        .fill(t.card)
                        .border(1.0, t.card_border)
                        .child(
                            text("Upstream Input Pending")
                                .font(type_::LABEL)
                                .color(t.text),
                        )
                        .child(
                            text(format!(
                                "This input uses the output of `{upstream_name}` ({expected_path}), which hasn't been generated yet."
                            ))
                            .font(type_::BODY)
                            .color(t.text_secondary)
                            .wrap(),
                        )
                        .child(
                            text("Queue and run — ligma will generate the upstream item first and preview it here once available.")
                                .font(type_::MONO_CAPTION)
                                .color(accent)
                                .wrap(),
                        ),
                ),
            PreviewContent::Report(report) => {
                let danger = tok::accent(2, s.config.dark_mode);
                let copy_text = report.formatted_text();
                let export_rep = report.clone();
                let rep_wi_id = report.work_item_id.clone();
                let exit_label = report
                    .exit_code
                    .map(|c| format!("Exit code {c}"))
                    .unwrap_or_else(|| "Process / runtime error".to_owned());

                col()
                    .key("preview-report-body")
                    .grow(1.0)
                    .w_full()
                    .min_h(0.0)
                    .padding(14.0)
                    .gap(10.0)
                    .on_secondary_press(move |s: &mut State, pos: PointerPress, _tx: &mut Tx| {
                        s.open_dropdown = None;
                        s.context_menu = Some(ContextMenuState {
                            target: ContextMenuTarget::ErrorReport {
                                work_item_id: rep_wi_id.clone(),
                            },
                            x: pos.x,
                            y: pos.y,
                        });
                    })
                    .child(
                        row()
                            .w_full()
                            .justify_between()
                            .items_center()
                            .gap(8.0)
                            .child(
                                row()
                                    .items_center()
                                    .gap(8.0)
                                    .shrink()
                                    .child(
                                        el().px(7.0)
                                            .py(2.0)
                                            .radius(4.0)
                                            .fill(danger.alpha(0.22))
                                            .child(
                                                text("FAILED")
                                                    .font(type_::MONO_CAPTION)
                                                    .color(danger),
                                            ),
                                    )
                                    .child(
                                        text(format!(
                                            "{} — {}",
                                            report.work_item_name, report.stage
                                        ))
                                        .shrink()
                                        .font(type_::LABEL)
                                        .color(t.text)
                                        .truncate(),
                                    ),
                            )
                            .child(
                                row()
                                    .items_center()
                                    .gap(6.0)
                                    .child(tip(
                                        el().key("preview-report-copy")
                                            .role("button")
                                            .label("Copy error report")
                                            .focusable(true)
                                            .cursor(Cursor::Pointer)
                                            .px(8.0)
                                            .py(4.0)
                                            .radius(radius::SM)
                                            .fill(t.card)
                                            .hover_fill(t.hover)
                                            .border(1.0, t.card_border)
                                            .on_press(move |s: &mut State, tx: &mut Tx| {
                                                tx.copy(copy_text.clone());
                                                s.status_text =
                                                    "Copied error report to clipboard".to_owned();
                                            })
                                            .child(
                                                text("Copy Log")
                                                    .font(type_::MONO_CAPTION)
                                                    .color(t.text),
                                            ),
                                        tips,
                                        "Copy the full error summary and traceback/stderr log to your clipboard",
                                    ))
                                    .child(tip(
                                        el().key("preview-report-export")
                                            .role("button")
                                            .label("Export error report")
                                            .focusable(true)
                                            .cursor(Cursor::Pointer)
                                            .px(8.0)
                                            .py(4.0)
                                            .radius(radius::SM)
                                            .fill(t.card)
                                            .hover_fill(t.hover)
                                            .border(1.0, t.card_border)
                                            .on_press(move |s: &mut State, tx: &mut Tx| {
                                                s.export_error_report(export_rep.clone(), tx);
                                            })
                                            .child(
                                                text("Export...")
                                                    .font(type_::MONO_CAPTION)
                                                    .color(accent),
                                            ),
                                        tips,
                                        "Save the full error report to a text file",
                                    )),
                            ),
                    )
                    .child(
                        col()
                            .w_full()
                            .padding(10.0)
                            .gap(4.0)
                            .radius(radius::SM)
                            .fill(danger.alpha(0.12))
                            .border(1.0, danger.alpha(0.35))
                            .child(
                                text(report.summary.clone())
                                    .key("preview-report-summary")
                                    .font(type_::LABEL)
                                    .color(danger)
                                    .wrap(),
                            )
                            .child(
                                text(exit_label)
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text_secondary),
                            ),
                    )
                    .child(
                        col()
                            .grow(1.0)
                            .w_full()
                            .min_h(0.0)
                            .scroll(ScrollSpec::default())
                            .padding(10.0)
                            .radius(radius::SM)
                            .fill(t.card)
                            .border(1.0, t.card_border)
                            .child(
                                text_input(&s.report_text_edit, type_::MONO_CAPTION)
                                    .key("preview-report-details")
                                    .label("Error report log (selectable)")
                                    .w_full()
                                    .wrap()
                                    .return_inserts_newline(true)
                                    .color(t.text)
                                    .on_edit(|s: &mut State| &mut s.report_text_edit),
                            ),
                    )
            }
            PreviewContent::Missing(rel) => col()
                .grow(1.0)
                .w_full()
                .min_h(0.0)
                .padding(24.0)
                .center()
                .gap(6.0)
                .on_secondary_press(|s: &mut State, pos: PointerPress, _tx: &mut Tx| {
                    s.open_dropdown = None;
                    s.context_menu = Some(ContextMenuState {
                        target: ContextMenuTarget::PreviewArea,
                        x: pos.x,
                        y: pos.y,
                    });
                })
                .child(
                    text("Output not generated yet")
                        .font(type_::LABEL)
                        .color(t.text_secondary),
                )
                .child(
                    text(format!("Queue and run to generate {rel}"))
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary)
                        .wrap(),
                ),
            PreviewContent::Empty => col()
                .grow(1.0)
                .w_full()
                .min_h(0.0)
                .padding(24.0)
                .center()
                .gap(6.0)
                .on_secondary_press(|s: &mut State, pos: PointerPress, _tx: &mut Tx| {
                    s.open_dropdown = None;
                    s.context_menu = Some(ContextMenuState {
                        target: ContextMenuTarget::PreviewArea,
                        x: pos.x,
                        y: pos.y,
                    });
                })
                .child(
                    text("Output preview")
                        .font(type_::LABEL)
                        .color(t.text_secondary),
                )
                .child(
                    text("Generated images, videos, and failure reports will appear here.")
                        .font(type_::BODY)
                        .color(t.text_secondary)
                        .wrap(),
                ),
        }
    };

    let preview_footer = row()
        .key("preview-footer-bar")
        .w_full()
        .h(28.0)
        .px(10.0)
        .justify_between()
        .items_center()
        .fill(t.card.alpha(0.5))
        .child(
            text(if s.config.preview_enabled {
                "Media previews active"
            } else {
                "Media previews paused"
            })
            .font(type_::MONO_CAPTION)
            .color(t.text_secondary),
        )
        .child(tip(
            el().key("preview-toggle-btn")
                .role("switch")
                .checked(s.config.preview_enabled)
                .label(if s.config.preview_enabled {
                    "Disable Previews"
                } else {
                    "Enable Previews"
                })
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(8.0)
                .py(2.0)
                .radius(4.0)
                .fill(if s.config.preview_enabled {
                    accent.alpha(0.16)
                } else {
                    t.control_track
                })
                .hover_fill(t.hover)
                .on_press(|s: &mut State| s.toggle_preview_enabled())
                .child(
                    row()
                        .items_center()
                        .gap(5.0)
                        .child(
                            icon(
                                if s.config.preview_enabled {
                                    &ICON_EYE
                                } else {
                                    &ICON_EYE_OFF
                                },
                                13.0,
                            )
                            .color(if s.config.preview_enabled {
                                accent
                            } else {
                                t.text_secondary
                            }),
                        )
                        .child(
                            text(if s.config.preview_enabled {
                                "Preview: On"
                            } else {
                                "Preview: Off"
                            })
                            .font(type_::MONO_CAPTION)
                            .color(if s.config.preview_enabled {
                                accent
                            } else {
                                t.text_secondary
                            }),
                        ),
                ),
            tips,
            "Toggle output and asset media previews on or off (persisted in application settings)",
        ));

    col()
        .key("preview-top-pane")
        .grow(s.preview_queue_split_frac)
        .w_full()
        .min_h(120.0)
        .fill(t.bg)
        .child(header)
        .child(hairline(t.separator))
        .child(body)
        .child(hairline(t.separator))
        .child(preview_footer)
}

fn working_queue_pane(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let ok_color = tok::accent(4, s.config.dark_mode);
    let warn_color = tok::accent(3, s.config.dark_mode);
    let danger_color = tok::accent(2, s.config.dark_mode);

    let queued_count = s
        .active_project
        .as_ref()
        .map(|h| h.project.work_items.iter().filter(|w| w.queued).count())
        .unwrap_or(0);

    let active_count = s
        .coordinator_queue
        .iter()
        .filter(|j| j.phase.is_active())
        .count();
    let has_finished =
        s.coordinator_queue.iter().any(|j| !j.phase.is_active()) || !s.work_item_reports.is_empty();

    let header_title = if active_count > 0 {
        format!("WORKING QUEUE ({active_count} active)")
    } else if let Some(srv) = &s.lan_server {
        format!("WORKING QUEUE · LAN :{}", srv.port)
    } else if !s.coordinator_queue.is_empty() {
        format!("WORKING QUEUE ({})", s.coordinator_queue.len())
    } else {
        "WORKING QUEUE".to_owned()
    };

    let run_or_cancel = if s.queue_running {
        tip(
            secondary_button("queue-cancel-btn", "Cancel", t, accent, |s: &mut State| {
                s.cancel_queue_run()
            }),
            tips,
            "Stop the currently running batch queue and free GPU memory",
        )
    } else {
        let label = if queued_count > 0 {
            format!("Run Queue ({queued_count})")
        } else {
            "Run Queue".to_owned()
        };
        tip(
            el().key("queue-run-btn")
                .role("button")
                .label("Run queued work items")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(10.0)
                .py(4.0)
                .radius(radius::SM)
                .center()
                .fill(accent)
                .hover_fill(accent.mix(Color::WHITE, 0.14))
                .press_fill(accent.mix(Color::BLACK, 0.14))
                .motion(motion::SNAPPY)
                .on_press(|s: &mut State| s.spawn_run_queue())
                .child(text(label).font(type_::MONO_CAPTION).color(t.knob)),
            tips,
            "Run all queued work items in dependency order (expands prompts via Local LLM first if enabled)",
        )
    };

    let mut header_actions = row().items_center().gap(6.0);
    if has_finished {
        header_actions = header_actions.child(tip(
            el().key("working-queue-clear-btn")
                .role("button")
                .label("Clear finished queue entries and error reports")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(7.0)
                .py(3.0)
                .radius(4.0)
                .fill(t.control_track)
                .hover_fill(t.hover)
                .on_press(|s: &mut State| s.clear_finished_queue_and_reports())
                .child(
                    text("Clear Done")
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary),
                ),
            tips,
            "Clear completed, failed, or cancelled jobs and any error reports from the queue monitor",
        ));
    }
    header_actions = header_actions.child(run_or_cancel);

    let header = row()
        .w_full()
        .px(12.0)
        .py(6.0)
        .justify_between()
        .items_center()
        .gap(8.0)
        .fill(t.card.alpha(0.7))
        .child(
            text(header_title)
                .shrink()
                .font(type_::SECTION)
                .color(if active_count > 0 {
                    accent
                } else {
                    t.text_secondary
                })
                .truncate(),
        )
        .child(header_actions);

    let mut list = col()
        .grow(1.0)
        .w_full()
        .min_h(0.0)
        .scroll(ScrollSpec::default())
        .px(12.0)
        .py(8.0)
        .gap(6.0);

    if s.coordinator_queue.is_empty() && s.work_item_reports.is_empty() {
        let empty_msg = if let Some(srv) = &s.lan_server {
            format!(
                "Listening for LAN clients on :{} — local runs and incoming remote jobs appear here.",
                srv.port
            )
        } else if queued_count > 0 {
            format!("{queued_count} work item(s) queued. Click Run Queue to start generation.")
        } else {
            "No active jobs. Queue work items on the left and click Run Queue.".to_owned()
        };
        list = list.child(
            text(empty_msg)
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        );
    } else {
        for (idx, job) in s.coordinator_queue.iter().rev().enumerate() {
            let owner_color = if job.owner.is_remote() {
                warn_color
            } else {
                accent
            };
            let phase_color = match job.phase {
                JobPhase::Running => accent,
                JobPhase::Queued => t.text_secondary,
                JobPhase::Completed => ok_color,
                JobPhase::Failed => danger_color,
                JobPhase::Cancelled => warn_color,
            };
            let progress_str = if job.phase == JobPhase::Running {
                let item_part = job
                    .active_item_name
                    .as_deref()
                    .map(|n| format!("{n}: "))
                    .unwrap_or_default();
                let step_part = if job.active_total > 0 {
                    format!(" ({}/{})", job.active_step, job.active_total)
                } else {
                    String::new()
                };
                format!("{item_part}{}{step_part}", job.active_message)
            } else {
                format!(
                    "{} · {}/{} items",
                    job.phase.label(),
                    job.completed_items,
                    job.total_items
                )
            };

            let mut top_row = row()
                .w_full()
                .items_center()
                .justify_between()
                .gap(6.0)
                .child(
                    row()
                        .shrink()
                        .items_center()
                        .gap(6.0)
                        .child(
                            el().px(5.0)
                                .py(1.0)
                                .radius(3.0)
                                .fill(owner_color.alpha(0.18))
                                .child(
                                    text(job.owner.badge())
                                        .font(type_::MONO_CAPTION)
                                        .color(owner_color),
                                ),
                        )
                        .child(
                            text(job.project_name.clone())
                                .shrink()
                                .font(type_::LABEL)
                                .color(t.text)
                                .truncate(),
                        ),
                );

            if job.phase.is_active() {
                let job_id_cancel = job.job_id.clone();
                top_row = top_row.child(tip(
                    el().key(format!("working-queue-cancel-{idx}"))
                        .role("button")
                        .label(format!("Cancel job {}", job.job_id))
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(6.0)
                        .py(1.0)
                        .radius(4.0)
                        .fill(danger_color.alpha(0.16))
                        .hover_fill(danger_color.alpha(0.32))
                        .on_press(move |s: &mut State| {
                            s.job_coordinator.cancel_job(&job_id_cancel);
                            s.coordinator_queue = s.job_coordinator.snapshot_queue();
                        })
                        .child(text("Cancel").font(type_::MONO_CAPTION).color(danger_color)),
                    tips,
                    "Cancel this queued or running job",
                ));
            }

            let job_card = col()
                .key(format!("working-queue-job-{idx}"))
                .w_full()
                .gap(2.0)
                .px(8.0)
                .py(5.0)
                .radius(radius::SM)
                .fill(t.card)
                .border(
                    1.0,
                    if job.phase == JobPhase::Running {
                        owner_color.alpha(0.55)
                    } else if job.phase == JobPhase::Failed {
                        danger_color.alpha(0.55)
                    } else {
                        t.card_border
                    },
                )
                .child(top_row)
                .child(
                    text(progress_str)
                        .w_full()
                        .font(type_::MONO_CAPTION)
                        .color(phase_color)
                        .truncate(),
                );
            list = list.child(job_card);
        }

        // Failed item error reports live inside the Working Queue so Clear Done cleans them up (#33).
        for (ridx, (wi_id, report)) in s.work_item_reports.iter().enumerate() {
            let id_view = wi_id.clone();
            let id_ctx = wi_id.clone();
            let rep_export = report.clone();
            let is_viewing =
                matches!(&s.preview, PreviewContent::Report(r) if r.work_item_id == *wi_id);

            let report_card = col()
                .key(format!("queue-error-report-{ridx}"))
                .w_full()
                .gap(4.0)
                .px(8.0)
                .py(6.0)
                .radius(radius::SM)
                .fill(if is_viewing {
                    danger_color.alpha(0.16)
                } else {
                    danger_color.alpha(0.08)
                })
                .border(1.0, danger_color.alpha(0.45))
                .on_secondary_press(move |s: &mut State, pos: PointerPress, _tx: &mut Tx| {
                    s.open_dropdown = None;
                    s.context_menu = Some(ContextMenuState {
                        target: ContextMenuTarget::ErrorReport {
                            work_item_id: id_ctx.clone(),
                        },
                        x: pos.x,
                        y: pos.y,
                    });
                })
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .items_center()
                        .gap(6.0)
                        .child(
                            text(format!("Error Report · {}", report.work_item_name))
                                .shrink()
                                .font(type_::LABEL)
                                .color(danger_color)
                                .truncate(),
                        )
                        .child(
                            row()
                                .items_center()
                                .gap(4.0)
                                .child(tip(
                                    el().key(format!("queue-error-view-{ridx}"))
                                        .role("button")
                                        .label("View error report")
                                        .focusable(true)
                                        .cursor(Cursor::Pointer)
                                        .px(6.0)
                                        .py(2.0)
                                        .radius(4.0)
                                        .fill(t.card)
                                        .hover_fill(t.hover)
                                        .border(1.0, t.card_border)
                                        .on_press(move |s: &mut State| {
                                            s.show_work_item_report(&id_view);
                                        })
                                        .child(
                                            text("View").font(type_::MONO_CAPTION).color(t.text),
                                        ),
                                    tips,
                                    "Open this error report in the Preview pane to read, select, or copy logs",
                                ))
                                .child(tip(
                                    el().key(format!("queue-error-export-{ridx}"))
                                        .role("button")
                                        .label("Export error report")
                                        .focusable(true)
                                        .cursor(Cursor::Pointer)
                                        .px(6.0)
                                        .py(2.0)
                                        .radius(4.0)
                                        .fill(t.card)
                                        .hover_fill(t.hover)
                                        .border(1.0, t.card_border)
                                        .on_press(move |s: &mut State, tx: &mut Tx| {
                                            s.export_error_report(rep_export.clone(), tx);
                                        })
                                        .child(
                                            text("Export").font(type_::MONO_CAPTION).color(accent),
                                        ),
                                    tips,
                                    "Export this error report to a text file (cleared automatically on Clear Done)",
                                )),
                        ),
                )
                .child(
                    text(report.summary.clone())
                        .w_full()
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary)
                        .truncate(),
                );
            list = list.child(report_card);
        }
    }

    let resource_bar = resource_monitor_bar(s, t, accent);

    col()
        .key("working-queue-bar")
        .grow(1.0 - s.preview_queue_split_frac)
        .w_full()
        .min_h(100.0)
        .fill(t.card.alpha(0.35))
        .child(header)
        .child(hairline(t.separator))
        .child(list)
        .child(hairline(t.separator))
        .child(resource_bar)
}

#[allow(clippy::too_many_arguments)]
fn resource_meter_pill(
    key: &'static str,
    label: &'static str,
    value_text: String,
    frac: f32,
    tooltip: String,
    tips: bool,
    dark: bool,
    t: Theme,
    accent: Color,
) -> El {
    let clamped = frac.clamp(0.0, 1.0);
    let bar_color = if clamped >= 0.90 {
        tok::accent(2, dark)
    } else if clamped >= 0.75 {
        tok::accent(3, dark)
    } else {
        accent
    };
    tip(
        row()
            .key(key)
            .items_center()
            .gap(5.0)
            .child(
                text(label)
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary),
            )
            .child(
                el().w(44.0)
                    .h(5.0)
                    .radius(2.5)
                    .fill(t.control_track)
                    .child(
                        el().w((44.0 * clamped).max(0.0))
                            .h(5.0)
                            .radius(2.5)
                            .fill(bar_color),
                    ),
            )
            .child(
                text(value_text)
                    .font(type_::MONO_CAPTION)
                    .color(t.text),
            ),
        tips,
        tooltip,
    )
}

fn resource_monitor_bar(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let dark = s.config.dark_mode;
    let u = &s.system_usage;

    let cpu_frac = (u.cpu_pct / 100.0).clamp(0.0, 1.0);
    let cpu_str = if u.sampled {
        format!("{:.0}%", u.cpu_pct)
    } else {
        "—".to_owned()
    };

    let (ram_frac, ram_str, ram_tip) = if u.ram_total_mb > 0 {
        let used_gb = u.ram_used_mb as f32 / 1024.0;
        let total_gb = u.ram_total_mb as f32 / 1024.0;
        (
            (u.ram_used_mb as f32 / u.ram_total_mb as f32).clamp(0.0, 1.0),
            format!("{used_gb:.1}/{total_gb:.0}G"),
            format!("System RAM: {used_gb:.1} GB used of {total_gb:.1} GB total"),
        )
    } else {
        (0.0, "—".to_owned(), "System RAM usage (sampling...)".to_owned())
    };

    let mut bar = row()
        .key("queue-resource-monitor")
        .w_full()
        .flex_wrap()
        .px(10.0)
        .py(5.0)
        .justify_between()
        .items_center()
        .gap(10.0)
        .fill(t.card.alpha(0.75))
        .child(resource_meter_pill(
            "res-cpu",
            "CPU",
            cpu_str,
            cpu_frac,
            format!("Host CPU utilization: {:.1}%", u.cpu_pct),
            tips,
            dark,
            t,
            accent,
        ))
        .child(resource_meter_pill(
            "res-ram",
            "RAM",
            ram_str,
            ram_frac,
            ram_tip,
            tips,
            dark,
            t,
            accent,
        ));

    if let Some(gpu_pct) = u.gpu_util_pct {
        bar = bar.child(resource_meter_pill(
            "res-gpu",
            "GPU",
            format!("{gpu_pct:.0}%"),
            gpu_pct / 100.0,
            format!("GPU compute utilization: {gpu_pct:.0}%"),
            tips,
            dark,
            t,
            accent,
        ));
    }

    if let (Some(v_used), Some(v_total)) = (u.vram_used_mb, u.vram_total_mb)
        && v_total > 0
    {
        let used_gb = v_used as f32 / 1024.0;
        let total_gb = v_total as f32 / 1024.0;
        bar = bar.child(resource_meter_pill(
            "res-vram",
            "VRAM",
            format!("{used_gb:.1}/{total_gb:.0}G"),
            (v_used as f32 / v_total as f32).clamp(0.0, 1.0),
            format!("GPU VRAM: {used_gb:.1} GB used of {total_gb:.1} GB total"),
            tips,
            dark,
            t,
            accent,
        ));
    }

    bar
}
