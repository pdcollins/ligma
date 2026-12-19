//! Preview panel: rendered images, video metadata cards, pending upstream placeholders,
//! and read-only failure/execution reports.

use std::path::Path;

use rune::tok::{self, Theme, radius, type_};
use rune::{
    Color, Cursor, El, PointerPress, ScrollSpec, SurfaceFit, Tx, col, el, hairline, row, text,
    text_input,
};

use crate::hf::cache;
use crate::ui::widgets::tip;
use crate::workspace::PreviewContent;
use crate::{ContextMenuState, ContextMenuTarget, LigmaDragItem, State};

pub(crate) fn preview_panel_view(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let subtitle = match &s.preview {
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

    let body = match &s.preview {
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
            let is_renaming = s.renaming_output_rel_path.as_deref() == Some(rel_path.as_str());

            let mut body_col = col()
                .key("preview-image-body")
                .grow(1.0)
                .w_full()
                .min_h(0.0)
                .padding(16.0)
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
                                .grow(1.0)
                                .min_w(100.0)
                                .px(6.0)
                                .py(3.0)
                                .radius(4.0)
                                .fill(t.bg)
                                .border(1.0, t.card_border)
                                .color(t.text)
                                .on_edit(|s: &mut State| &mut s.rename_output_edit),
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
                "Drag image onto any work item to use as an input · Right-click to rename, show in file browser, export, or restore work item(s)",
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
            tip(
                col()
                    .key("preview-video-body")
                    .grow(1.0)
                    .w_full()
                    .min_h(0.0)
                    .padding(24.0)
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
                            .child(text("Video Output Ready").font(type_::LABEL).color(t.text))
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
                                text("Right-click to show in file browser or export")
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text_secondary),
                            ),
                    ),
                tips,
                "Right-click to show file in file browser, export to a chosen location, or restore the work item(s) that produced it",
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
                                    text(format!("{} — {}", report.work_item_name, report.stage))
                                        .shrink()
                                        .font(type_::LABEL)
                                        .color(t.text)
                                        .truncate(),
                                ),
                        )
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
                                    s.status_text = "Copied error report to clipboard".to_owned();
                                })
                                .child(
                                    text("Copy Log")
                                        .font(type_::MONO_CAPTION)
                                        .color(t.text),
                                ),
                            tips,
                            "Copy the full error summary and traceback/stderr log to your clipboard",
                        )),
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
                            text(if report.details.trim().is_empty() {
                                "(No additional stderr or traceback captured.)".to_owned()
                            } else {
                                report.details.clone()
                            })
                            .key("preview-report-details")
                            .font(type_::MONO_CAPTION)
                            .color(t.text)
                            .wrap(),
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
            .child(
                text("Output preview")
                    .font(type_::LABEL)
                    .color(t.text_secondary),
            )
            .child(
                text("Generated images, videos, and read-only failure reports will appear here.")
                    .font(type_::BODY)
                    .color(t.text_secondary)
                    .wrap(),
            ),
    };

    col()
        .key("preview-panel")
        .grow(1.0 - s.workspace_split_frac)
        .h_full()
        .min_w(160.0)
        .min_h(0.0)
        .fill(t.bg)
        .child(header)
        .child(hairline(t.separator))
        .child(body)
}
