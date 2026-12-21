//! Right-hand panel: Output Preview (with persistent Enable/Disable toggle and selectable
//! Error Reports) on top, separated by a draggable horizontal splitter from the relocated
//! Working Queue & Run Queue monitor on the bottom.

use std::path::Path;

use rune::tok::{self, Theme, motion, radius, type_};
use rune::{
    Color, Cursor, Drag, El, KeyEvent, Phase, Player, PlayerState, PointerPress, ScrollSpec,
    SurfaceFit, Tx, WheelEvent, col, el, hairline, icon, row, text, text_input,
};

use crate::config::QueueBehavior;
use crate::hf::cache;
use crate::icons::{
    ICON_EYE, ICON_EYE_OFF, ICON_LOOP, ICON_MUSIC, ICON_PAUSE, ICON_PLAY, ICON_REFRESH,
    ICON_VOLUME, ICON_VOLUME_LOW, ICON_VOLUME_MUTE, ICON_ZOOM_IN, ICON_ZOOM_OUT,
};
use crate::network::JobPhase;
use crate::queue::WorkItemRunState;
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

fn preview_rename_bar(s: &State, rel_path: &str, t: Theme, accent: Color) -> El {
    let rel_blur = rel_path.to_owned();
    row()
        .key("preview-rename-bar")
        .w_full()
        .items_center()
        .gap(6.0)
        .padding(6.0)
        .radius(radius::SM)
        .fill(t.card)
        .border(1.0, accent)
        .preserve_focus_on_press(true)
        .on_focus_within_change(move |s: &mut State, within: bool, _tx: &mut Tx| {
            if !within
                && s.renaming_output_rel_path.as_deref() == Some(rel_blur.as_str())
                && s.renaming_output_source == Some(RenameOutputSource::PreviewBar)
            {
                s.cancel_rename_output();
            }
        })
        .child(
            text("Rename:")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary),
        )
        .child(
            text_input(&s.rename_output_edit, type_::MONO_CAPTION)
                .key("preview-rename-input")
                .label("Rename output file")
                .single_line()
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
                .on_input_key(|s: &mut State, ev: &KeyEvent, tx: &mut Tx| {
                    s.handle_rename_input_key(ev, tx)
                })
                .on_submit(|s: &mut State, _tx: &mut Tx| s.commit_rename_output()),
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
        )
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
            PreviewContent::Audio {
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
                        s.cancel_active_rename();
                        s.open_dropdown = None;
                        s.context_menu = Some(ContextMenuState {
                            target: ContextMenuTarget::Output {
                                rel_path: rel_ctx.clone(),
                                output_record_id: rec_ctx.clone(),
                                source: RenameOutputSource::PreviewBar,
                            },
                            x: pos.x,
                            y: pos.y,
                        });
                    });

                if is_renaming {
                    body_col = body_col.child(preview_rename_bar(s, rel_path, t, accent));
                }

                let zoom = s.preview_zoom;
                let (pan_x, pan_y) = s.preview_pan;
                let zoomed_in = zoom > 1.01;
                let mut img_surface = el()
                    .key("preview-image-surface")
                    .w_full()
                    .h_full()
                    .pixels_fit(image.pixels(), SurfaceFit::Fit);
                if zoomed_in {
                    img_surface = img_surface
                        .transform_matrix([zoom, 0.0, 0.0, zoom, pan_x, pan_y]);
                }

                let mut frame = el()
                    .key("preview-image-frame")
                    .grow(1.0)
                    .w_full()
                    .min_h(0.0)
                    .radius(radius::MD)
                    .clip_rounded(radius::MD)
                    .fill(t.card)
                    .border(1.0, t.card_border)
                    .cursor(if zoomed_in {
                        Cursor::Move
                    } else {
                        Cursor::Grab
                    })
                    .role("img")
                    .label(format!("Preview of {rel_path}"))
                    .on_layout_tx(|s: &mut State, rect: [f32; 4], tx: &mut Tx| {
                        tx.live_only();
                        if rect[2] > 1.0 && rect[3] > 1.0 {
                            s.preview_viewport_size = (rect[2], rect[3]);
                        }
                    })
                    .on_wheel(|s: &mut State, ev: WheelEvent, _tx: &mut Tx| {
                        let step = if ev.dy < 0.0 {
                            0.25
                        } else if ev.dy > 0.0 {
                            -0.25
                        } else {
                            0.0
                        };
                        if step != 0.0 {
                            s.adjust_preview_zoom(step);
                            true
                        } else {
                            false
                        }
                    })
                    .child(img_surface);

                if zoomed_in {
                    frame = frame.on_drag(|s: &mut State, drag: &mut Drag, _tx: &mut Tx| {
                        match drag.phase {
                            Phase::Down => s.preview_pan_start = s.preview_pan,
                            Phase::Move | Phase::Up => {
                                s.set_preview_pan(
                                    s.preview_pan_start.0 + drag.dx,
                                    s.preview_pan_start.1 + drag.dy,
                                );
                            }
                        }
                    });
                } else {
                    frame = frame
                        .drag_payload(drag_payload)
                        .drag_preview_label(format!("Image: {fname}"));
                }

                tip(
                    body_col.child(frame),
                    tips,
                    if zoomed_in {
                        "Drag to pan zoomed preview · Mouse wheel to zoom · Click Reset to return to 100% fit"
                    } else {
                        "Mouse wheel to zoom · Drag image onto any work item to use as an input · Right-click for actions"
                    },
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
                let is_this_video = s.media_player_path.as_deref() == Some(rel_path.as_str());
                let player_opt = if is_this_video {
                    s.media_player.as_ref()
                } else {
                    None
                };
                let player_state = player_opt.map(Player::state);

                let is_renaming =
                    s.renaming_output_rel_path.as_deref() == Some(rel_path.as_str())
                        && s.renaming_output_source == Some(RenameOutputSource::PreviewBar);

                let mut body_col = col()
                    .key("preview-video-body")
                    .grow(1.0)
                    .w_full()
                    .min_h(0.0)
                    .padding(14.0)
                    .gap(8.0)
                    .on_secondary_press(move |s: &mut State, pos: PointerPress, _tx: &mut Tx| {
                        s.cancel_active_rename();
                        s.open_dropdown = None;
                        s.context_menu = Some(ContextMenuState {
                            target: ContextMenuTarget::Output {
                                rel_path: rel_ctx.clone(),
                                output_record_id: rec_ctx.clone(),
                                source: RenameOutputSource::PreviewBar,
                            },
                            x: pos.x,
                            y: pos.y,
                        });
                    });

                if is_renaming {
                    body_col = body_col.child(preview_rename_bar(s, rel_path, t, accent));
                }

                let failed_msg = match player_state.as_ref() {
                    Some(PlayerState::Failed(msg)) => Some(msg.clone()),
                    _ => None,
                };

                if let Some(player) = player_opt
                    && failed_msg.is_none()
                {
                    let zoom = s.preview_zoom;
                    let (pan_x, pan_y) = s.preview_pan;
                    let zoomed_in = zoom > 1.01;
                    let mut vid_surface = el()
                        .key("preview-video-surface")
                        .w_full()
                        .h_full()
                        .video(player, SurfaceFit::Fit);
                    if zoomed_in {
                        vid_surface = vid_surface
                            .transform_matrix([zoom, 0.0, 0.0, zoom, pan_x, pan_y]);
                    }

                    let mut frame_el = el()
                        .key("preview-video-frame")
                        .grow(1.0)
                        .w_full()
                        .min_h(0.0)
                        .radius(radius::MD)
                        .clip_rounded(radius::MD)
                        .fill(t.card)
                        .border(1.0, t.card_border)
                        .cursor(if zoomed_in {
                            Cursor::Move
                        } else {
                            Cursor::Grab
                        })
                        .role("img")
                        .label(format!("Video preview of {rel_path}"))
                        .on_layout_tx(|s: &mut State, rect: [f32; 4], tx: &mut Tx| {
                            tx.live_only();
                            if rect[2] > 1.0 && rect[3] > 1.0 {
                                s.preview_viewport_size = (rect[2], rect[3]);
                            }
                        })
                        .on_wheel(|s: &mut State, ev: WheelEvent, _tx: &mut Tx| {
                            let step = if ev.dy < 0.0 {
                                0.25
                            } else if ev.dy > 0.0 {
                                -0.25
                            } else {
                                0.0
                            };
                            if step != 0.0 {
                                s.adjust_preview_zoom(step);
                                true
                            } else {
                                false
                            }
                        })
                        .child(vid_surface);

                    if zoomed_in {
                        frame_el = frame_el.on_drag(|s: &mut State, drag: &mut Drag, _tx: &mut Tx| {
                            match drag.phase {
                                Phase::Down => s.preview_pan_start = s.preview_pan,
                                Phase::Move | Phase::Up => {
                                    s.set_preview_pan(
                                        s.preview_pan_start.0 + drag.dx,
                                        s.preview_pan_start.1 + drag.dy,
                                    );
                                }
                            }
                        });
                    } else {
                        frame_el = frame_el
                            .drag_payload(drag_payload)
                            .drag_preview_label(format!("Video: {fname}"));
                    }

                    body_col = body_col
                        .child(frame_el)
                        .child(media_transport_bar(s, Some(player), true, t, accent));
                    tip(
                        body_col,
                        tips,
                        if zoomed_in {
                            "Drag to pan zoomed video · Mouse wheel to zoom · Click Reset to return to 100% fit"
                        } else {
                            "Mouse wheel to zoom · Drag video onto a work item to chain · Right-click for actions"
                        },
                    )
                } else {
                    let title = if failed_msg.is_some() {
                        "Native Video Playback Unavailable"
                    } else {
                        "Video Output Ready"
                    };
                    let status_msg = if let Some(err) = failed_msg {
                        if cfg!(target_os = "linux") {
                            format!(
                                "Could not decode this MP4 natively ({err}). Ensure GStreamer runtime plugins (gstreamer, gst-plugins-base, gst-plugins-good, gst-plugins-bad, gst-libav) are installed, or open in your system player."
                            )
                        } else {
                            format!(
                                "Could not decode this video in the built-in player ({err}). Open it in your system player or verify the MP4 codec (H.264/AAC)."
                            )
                        }
                    } else {
                        "Drag onto a Concat/Video work item · Right-click to export or show in file browser".to_owned()
                    };
                    let card = col()
                        .grow(1.0)
                        .w_full()
                        .min_h(0.0)
                        .center()
                        .child(
                            col()
                                .max_w(440.0)
                                .padding(16.0)
                                .gap(6.0)
                                .radius(radius::MD)
                                .fill(t.card)
                                .border(1.0, accent.alpha(0.5))
                                .cursor(Cursor::Grab)
                                .drag_payload(drag_payload)
                                .drag_preview_label(format!("Video: {fname}"))
                                .child(text(title).font(type_::LABEL).color(t.text).wrap())
                                .child(
                                    text(rel_path.clone())
                                        .font(type_::MONO_CAPTION)
                                        .color(accent)
                                        .wrap(),
                                )
                                .child(
                                    text(format!("File size: {}", cache::format_bytes(*bytes_len)))
                                        .font(type_::MONO_CAPTION)
                                        .color(t.text_secondary),
                                )
                                .child(
                                    text(status_msg)
                                        .font(type_::MONO_CAPTION)
                                        .color(t.text_secondary)
                                        .wrap(),
                                )
                                .child(
                                    row().pt(4.0).child(secondary_button(
                                        "preview-open-system-player-btn",
                                        "Open in System Player",
                                        t,
                                        accent,
                                        |s| s.open_current_preview_in_system_player(),
                                    )),
                                ),
                        );
                    body_col = body_col.child(card);
                    tip(
                        body_col,
                        tips,
                        "Drag video onto a work item to chain as clip · Right-click to show in file browser, export, or restore",
                    )
                }
            }
            PreviewContent::Audio {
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
                let is_this_audio = s.media_player_path.as_deref() == Some(rel_path.as_str());
                let player_opt = if is_this_audio {
                    s.media_player.as_ref()
                } else {
                    None
                };
                let audio_failed_msg = match player_opt.map(Player::state) {
                    Some(PlayerState::Failed(msg)) => Some(msg),
                    _ => None,
                };

                let card = col()
                    .grow(1.0)
                    .w_full()
                    .min_h(0.0)
                    .center()
                    .child(
                        col()
                            .padding(18.0)
                            .gap(8.0)
                            .radius(radius::MD)
                            .fill(t.card)
                            .border(1.0, accent.alpha(0.45))
                            .cursor(Cursor::Grab)
                            .drag_payload(drag_payload)
                            .drag_preview_label(format!("Audio: {fname}"))
                            .child(
                                row()
                                    .items_center()
                                    .gap(8.0)
                                    .child(icon(&ICON_MUSIC, 20.0).color(accent))
                                    .child(text(fname).font(type_::LABEL).color(t.text)),
                            )
                            .child(
                                text(format!(
                                    "{rel_path} · {}",
                                    cache::format_bytes(*bytes_len)
                                ))
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary),
                            )
                            .child(
                                text(if let Some(err) = audio_failed_msg {
                                    format!("Could not decode this audio format natively ({err}). Open it in your system player.")
                                } else {
                                    "Click Play below to listen · Drag onto a video or audio work item to attach as a reference".to_owned()
                                })
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary)
                                .wrap(),
                            )
                            .child(
                                row().pt(2.0).child(secondary_button(
                                    "preview-open-system-player-btn",
                                    "Open in System Player",
                                    t,
                                    accent,
                                    |s| s.open_current_preview_in_system_player(),
                                )),
                            ),
                    );

                let is_renaming =
                    s.renaming_output_rel_path.as_deref() == Some(rel_path.as_str())
                        && s.renaming_output_source == Some(RenameOutputSource::PreviewBar);
                let mut audio_body = col()
                    .key("preview-audio-body")
                    .grow(1.0)
                    .w_full()
                    .min_h(0.0)
                    .padding(14.0)
                    .gap(8.0)
                    .on_secondary_press(move |s: &mut State, pos: PointerPress, _tx: &mut Tx| {
                        s.cancel_active_rename();
                        s.open_dropdown = None;
                        s.context_menu = Some(ContextMenuState {
                            target: ContextMenuTarget::Output {
                                rel_path: rel_ctx.clone(),
                                output_record_id: rec_ctx.clone(),
                                source: RenameOutputSource::PreviewBar,
                            },
                            x: pos.x,
                            y: pos.y,
                        });
                    });
                if is_renaming {
                    audio_body = audio_body.child(preview_rename_bar(s, rel_path, t, accent));
                }
                audio_body = audio_body
                    .child(card)
                    .child(media_transport_bar(s, player_opt, false, t, accent));

                tip(
                    audio_body,
                    tips,
                    "Drag audio onto a video work item's Audio References · Right-click for file actions",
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

    let zoom_enabled = s.config.preview_enabled
        && matches!(
            &s.preview,
            PreviewContent::Image { .. } | PreviewContent::Video { .. }
        );
    let zoom_frac = ((s.preview_zoom - 1.0) / 5.0).clamp(0.0, 1.0);
    let zoom_track_w = 76.0_f32;
    let mut zoom_slider = el()
        .key("preview-zoom-slider")
        .w(zoom_track_w)
        .h(18.0)
        .cursor(if zoom_enabled {
            Cursor::Pointer
        } else {
            Cursor::Default
        })
        .opacity(if zoom_enabled { 1.0 } else { 0.4 })
        .child(
            el().w(zoom_track_w)
                .h(4.0)
                .absolute(0.0, 7.0)
                .radius(2.0)
                .fill(t.control_track)
                .child(
                    el().w((zoom_track_w * zoom_frac).max(0.0))
                        .h(4.0)
                        .radius(2.0)
                        .fill(accent),
                ),
        )
        .child(
            el().size(11.0, 11.0)
                .radius(5.5)
                .fill(t.knob)
                .border(1.5, accent)
                .absolute(
                    (zoom_frac * (zoom_track_w - 11.0)).clamp(0.0, zoom_track_w - 11.0),
                    3.5,
                ),
        );
    if zoom_enabled {
        zoom_slider = zoom_slider.on_drag(move |s: &mut State, drag: &mut Drag, _tx: &mut Tx| {
            match drag.phase {
                Phase::Down => drag.data = zoom_frac,
                Phase::Move | Phase::Up => {
                    let next_frac = (drag.data + drag.dx / zoom_track_w).clamp(0.0, 1.0);
                    s.set_preview_zoom(1.0 + next_frac * 5.0);
                }
            }
        });
    }

    let mut zoom_out_btn = el()
        .key("preview-zoom-out-btn")
        .role("button")
        .label("Zoom out preview")
        .focusable(zoom_enabled)
        .cursor(if zoom_enabled {
            Cursor::Pointer
        } else {
            Cursor::Default
        })
        .size(20.0, 20.0)
        .radius(4.0)
        .center()
        .opacity(if zoom_enabled && s.preview_zoom > 1.01 {
            1.0
        } else {
            0.4
        })
        .child(icon(&ICON_ZOOM_OUT, 13.0).color(t.text));
    if zoom_enabled {
        zoom_out_btn = zoom_out_btn
            .hover_fill(t.hover)
            .on_press(|s: &mut State| s.adjust_preview_zoom(-0.25));
    }

    let mut zoom_in_btn = el()
        .key("preview-zoom-in-btn")
        .role("button")
        .label("Zoom in preview")
        .focusable(zoom_enabled)
        .cursor(if zoom_enabled {
            Cursor::Pointer
        } else {
            Cursor::Default
        })
        .size(20.0, 20.0)
        .radius(4.0)
        .center()
        .opacity(if zoom_enabled && s.preview_zoom < 5.99 {
            1.0
        } else {
            0.4
        })
        .child(icon(&ICON_ZOOM_IN, 13.0).color(t.text));
    if zoom_enabled {
        zoom_in_btn = zoom_in_btn
            .hover_fill(t.hover)
            .on_press(|s: &mut State| s.adjust_preview_zoom(0.25));
    }

    let zoom_modified =
        s.preview_zoom > 1.01 || s.preview_pan.0.abs() > 0.5 || s.preview_pan.1.abs() > 0.5;
    let mut zoom_reset_btn = el()
        .key("preview-zoom-reset-btn")
        .role("button")
        .label("Reset preview zoom and pan")
        .focusable(zoom_enabled)
        .cursor(if zoom_enabled {
            Cursor::Pointer
        } else {
            Cursor::Default
        })
        .size(20.0, 20.0)
        .radius(4.0)
        .center()
        .opacity(if zoom_enabled && zoom_modified {
            1.0
        } else {
            0.45
        })
        .child(icon(&ICON_REFRESH, 12.0).color(t.text));
    if zoom_enabled {
        zoom_reset_btn = zoom_reset_btn
            .hover_fill(t.hover)
            .on_press(|s: &mut State| s.reset_preview_view());
    }

    let vdiv = || el().w(1.0).h(14.0).fill(t.separator);

    let compact_footer =
        s.active_menu.is_some() || s.window_size.0 * (1.0 - s.workspace_split_frac) < 420.0;
    let footer_hint = if !s.config.preview_enabled {
        "Media previews paused".to_owned()
    } else if s.preview_zoom > 1.01 {
        format!("Pan mode · {}%", (s.preview_zoom * 100.0).round() as u32)
    } else {
        "Fit · Drag to work item".to_owned()
    };

    let mut preview_footer = row()
        .key("preview-footer-bar")
        .w_full()
        .h(30.0)
        .px(10.0)
        .items_center()
        .gap(8.0)
        .fill(t.card.alpha(0.5));
    if compact_footer {
        preview_footer = preview_footer.justify_center();
    } else {
        preview_footer = preview_footer.justify_between().child(
            text(footer_hint)
                .shrink()
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .truncate(),
        );
    }
    let preview_footer = preview_footer
        .child(
            row()
                .items_center()
                .gap(6.0)
                .child(tip(
                    zoom_out_btn,
                    tips,
                    "Zoom out preview (caps at 100% fit-to-frame)",
                ))
                .child(tip(
                    zoom_slider,
                    tips,
                    "Drag to zoom preview between 100% and 600% (or scroll mouse wheel on preview)",
                ))
                .child(tip(zoom_in_btn, tips, "Zoom in preview by 25%"))
                .child(
                    text(format!("{}%", (s.preview_zoom * 100.0).round() as u32))
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary),
                )
                .child(vdiv())
                .child(tip(
                    zoom_reset_btn,
                    tips,
                    "Reset preview zoom and pan back to default 100% fit view",
                ))
                .child(vdiv())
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
                )),
        );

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

    let queued_items: &[crate::project::QueuedWorkItem] = s
        .active_project
        .as_ref()
        .map(|h| h.project.queued_items.as_slice())
        .unwrap_or(&[]);
    let queued_count = queued_items.len();

    let active_count = s
        .coordinator_queue
        .iter()
        .chain(s.remote_queue.iter())
        .filter(|j| j.phase.is_active())
        .count()
        + usize::from(s.on_demand_gpu_task.is_some());
    let total_queue_jobs = s.coordinator_queue.len() + s.remote_queue.len();
    let has_failed_items = !s.failed_queue_snapshots.is_empty()
        || s.work_item_states
            .values()
            .any(|st| matches!(st, WorkItemRunState::Failed { .. }));
    let has_finished = s
        .coordinator_queue
        .iter()
        .chain(s.remote_queue.iter())
        .any(|j| !j.phase.is_active())
        || !s.work_item_reports.is_empty();

    let header_title = if active_count > 0 && queued_count > 0 {
        format!("QUEUE ({active_count} active · {queued_count} queued)")
    } else if active_count > 0 {
        format!("QUEUE ({active_count} active)")
    } else if let Some(srv) = &s.lan_server {
        if queued_count > 0 {
            format!("QUEUE ({queued_count} queued) · LAN :{}", srv.port)
        } else {
            format!("QUEUE · LAN :{}", srv.port)
        }
    } else if queued_count > 0 {
        format!("QUEUE ({queued_count} queued)")
    } else if total_queue_jobs > 0 {
        format!("QUEUE ({total_queue_jobs})")
    } else {
        "WORKING QUEUE".to_owned()
    };

    let run_btn = |label: String, tooltip: &'static str| {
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
            tooltip,
        )
    };

    let mut header_actions = row().items_center().gap(6.0);
    if has_failed_items && !s.is_gpu_busy() {
        header_actions = header_actions.child(tip(
            secondary_button(
                "working-queue-retry-failed-btn",
                "Retry Failed",
                t,
                accent,
                |s: &mut State| s.spawn_retry_failed_work_items(),
            ),
            tips,
            "Re-run only the failed work items in this project",
        ));
    }
    if has_finished {
        header_actions = header_actions.child(tip(
            secondary_button(
                "working-queue-clear-btn",
                "Clear Done",
                t,
                accent,
                |s: &mut State| s.clear_finished_queue_and_reports(),
            ),
            tips,
            "Clear completed, failed, or cancelled jobs and any error reports from the queue monitor",
        ));
    }
    if s.queue_running {
        // When targeting a LAN server, allow streaming another prepared batch right behind
        // active remote jobs without waiting for Batch 1 to finish.
        if s.can_submit_remote_batch() && queued_count > 0 {
            header_actions = header_actions.child(run_btn(
                format!("Run Queue ({queued_count})"),
                "Stream the queued items to the connected LAN server right behind active remote job(s)",
            ));
        }
        header_actions = header_actions.child(tip(
            secondary_button("queue-cancel-btn", "Cancel", t, accent, |s: &mut State| {
                s.cancel_queue_run()
            }),
            tips,
            "Stop active batch run(s) and free GPU memory",
        ));
    } else if s.on_demand_gpu_task.is_some() {
        header_actions = header_actions.child(tip(
            secondary_button(
                "queue-cancel-ondemand-btn",
                "Cancel GPU Task",
                t,
                accent,
                |s: &mut State| s.cancel_on_demand_gpu_task(),
            ),
            tips,
            "Cancel the currently running Vision LLM / Prompt Expansion GPU task",
        ));
    } else {
        let label = if queued_count > 0 {
            format!("Run Queue ({queued_count})")
        } else {
            "Run Queue".to_owned()
        };
        header_actions = header_actions.child(run_btn(
            label,
            "Run all queued work items in dependency order (Vision I2T -> Local LLM expansion -> diffusion)",
        ));
    }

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

    if let Some(task_label) = &s.on_demand_gpu_task {
        list = list.child(
            row()
                .key("working-queue-ondemand-task")
                .w_full()
                .justify_between()
                .items_center()
                .gap(8.0)
                .px(8.0)
                .py(5.0)
                .radius(radius::SM)
                .fill(t.card)
                .border(1.0, accent.alpha(0.55))
                .child(
                    row()
                        .grow(1.0)
                        .min_w(0.0)
                        .items_center()
                        .gap(6.0)
                        .child(
                            el().px(5.0)
                                .py(1.0)
                                .radius(3.0)
                                .fill(accent.alpha(0.18))
                                .child(text("LLM").font(type_::MONO_CAPTION).color(accent)),
                        )
                        .child(
                            text(task_label.clone())
                                .shrink()
                                .min_w(0.0)
                                .font(type_::MONO_CAPTION)
                                .color(t.text)
                                .truncate(),
                        ),
                ),
        );
    }

    let has_jobs_or_reports = !s.coordinator_queue.is_empty()
        || !s.remote_queue.is_empty()
        || !s.work_item_reports.is_empty()
        || s.on_demand_gpu_task.is_some();

    if !has_jobs_or_reports && queued_items.is_empty() {
        let empty_msg = if let Some(srv) = &s.lan_server {
            format!(
                "Listening for LAN clients on :{} — local runs, queued snapshots, and incoming remote jobs appear here.",
                srv.port
            )
        } else {
            "No active or queued items. Click + on any work item to add an immutable snapshot to the queue.".to_owned()
        };
        list = list.child(
            text(empty_msg)
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        );
    } else {
        let all_jobs: Vec<(bool, &crate::network::QueuedJobSummary)> = s
            .remote_queue
            .iter()
            .rev()
            .map(|j| (true, j))
            .chain(s.coordinator_queue.iter().rev().map(|j| (false, j)))
            .collect();

        for (idx, (is_client_remote, job)) in all_jobs.into_iter().enumerate() {
            let owner_color = if job.owner.is_remote() {
                warn_color
            } else {
                accent
            };
            let is_partial = job.phase == JobPhase::Completed && job.failed_items > 0;
            let phase_color = match job.phase {
                JobPhase::Running => accent,
                JobPhase::Queued => t.text_secondary,
                JobPhase::Completed if is_partial => warn_color,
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
                    let ratio = format!("{}/{}", job.active_step, job.active_total);
                    if job.active_message.contains(&ratio) {
                        String::new()
                    } else {
                        format!(" ({ratio})")
                    }
                } else {
                    String::new()
                };
                format!("{item_part}{}{step_part}", job.active_message)
            } else if is_partial {
                format!(
                    "Partial · {}/{} ({} failed)",
                    job.completed_items, job.total_items, job.failed_items
                )
            } else {
                format!(
                    "{} · {}/{} items",
                    job.phase.label(),
                    job.completed_items,
                    job.total_items
                )
            };
            let owner_badge = job.owner.badge(is_client_remote);

            let top_row = row()
                .w_full()
                .items_center()
                .gap(6.0)
                .child(
                    el().px(5.0)
                        .py(1.0)
                        .radius(3.0)
                        .fill(owner_color.alpha(0.18))
                        .child(
                            text(owner_badge)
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
                );

            let info_col = col().grow(1.0).min_w(0.0).gap(2.0).child(top_row).child(
                text(progress_str)
                    .w_full()
                    .font(type_::MONO_CAPTION)
                    .color(phase_color)
                    .truncate(),
            );

            let mut job_card = row()
                .key(format!("working-queue-job-{idx}"))
                .w_full()
                .justify_between()
                .items_center()
                .gap(8.0)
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
                .child(info_col);

            if job.phase.is_active() {
                let job_id_cancel = job.job_id.clone();
                job_card = job_card.child(tip(
                    el().key(format!("working-queue-cancel-{idx}"))
                        .role("button")
                        .label(format!("Cancel job {}", job.job_id))
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(7.0)
                        .py(3.0)
                        .radius(4.0)
                        .fill(danger_color.alpha(0.16))
                        .hover_fill(danger_color.alpha(0.32))
                        .on_press(move |s: &mut State| {
                            if is_client_remote {
                                if s.active_remote_jobs
                                    .iter()
                                    .any(|j| j.runner_id == job_id_cancel)
                                {
                                    s.cancel_remote_job(&job_id_cancel);
                                } else {
                                    s.cancel_queue_run();
                                }
                            } else {
                                s.job_coordinator.cancel_job(&job_id_cancel);
                                s.coordinator_queue = s.job_coordinator.snapshot_queue();
                            }
                        })
                        .child(text("Cancel").font(type_::MONO_CAPTION).color(danger_color)),
                    tips,
                    "Cancel this queued or running job",
                ));
            }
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

        if !queued_items.is_empty() {
            let mode_badge = if s.queue_running {
                match s.config.queue_behavior {
                    QueueBehavior::Batching => Some((
                        "waits for Run Queue",
                        t.text_secondary,
                        "Batching mode (default): these items wait until you click Run Queue again so models can be grouped for pipeline reuse. Change in Settings -> Queue Behavior.",
                    )),
                    QueueBehavior::Continuous => Some((
                        "auto-starts next",
                        accent,
                        "Continuous mode: these items will automatically start generating as soon as the current run finishes. Note: pipelines are not reused across the boundary between runs.",
                    )),
                }
            } else {
                None
            };

            let mut section_hdr = row()
                .key("queue-pending-header")
                .w_full()
                .justify_between()
                .items_center()
                .gap(6.0)
                .pt(if has_jobs_or_reports { 4.0 } else { 0.0 })
                .child(
                    text(format!("QUEUED ITEMS ({queued_count})"))
                        .font(type_::SECTION)
                        .color(t.text_secondary),
                );
            if let Some((badge_text, badge_col, badge_tip)) = mode_badge {
                section_hdr = section_hdr.child(tip(
                    el().px(5.0)
                        .py(1.0)
                        .radius(3.0)
                        .fill(badge_col.alpha(0.14))
                        .child(text(badge_text).font(type_::MONO_CAPTION).color(badge_col)),
                    tips,
                    badge_tip,
                ));
            }
            list = list.child(section_hdr);

            for (q_idx, q_item) in queued_items.iter().enumerate() {
                let remove_id = q_item.id.clone();
                let subtitle = q_item.summary_subtitle();
                let detail_tip = q_item.detail_tooltip();
                let waiting_upstream = s
                    .deferred_lan_queue_ids
                    .contains(&q_item.id)
                    .then(|| s.in_flight_upstream_name(q_item))
                    .flatten();

                let mut title_row = row()
                    .w_full()
                    .items_center()
                    .gap(5.0)
                    .child(
                        text(format!("#{}", q_idx + 1))
                            .font(type_::MONO_CAPTION)
                            .color(t.text_secondary),
                    )
                    .child(
                        el().px(4.0)
                            .py(1.0)
                            .radius(3.0)
                            .fill(t.control_track)
                            .child(
                                text(q_item.item.kind.badge())
                                    .font(type_::MONO_CAPTION)
                                    .color(accent),
                            ),
                    )
                    .child(
                        text(q_item.item.name.clone())
                            .shrink()
                            .min_w(0.0)
                            .font(type_::LABEL)
                            .color(t.text)
                            .truncate(),
                    );
                if let Some(up_name) = waiting_upstream {
                    title_row = title_row.child(tip(
                        el().px(5.0)
                            .py(1.0)
                            .radius(3.0)
                            .fill(warn_color.alpha(0.16))
                            .child(
                                text(format!("waiting for {up_name}"))
                                    .font(type_::MONO_CAPTION)
                                    .color(warn_color),
                            ),
                        tips,
                        format!(
                            "Chained to in-flight '{up_name}' — will automatically bundle and stream to the LAN server as soon as '{up_name}' finishes and downloads"
                        ),
                    ));
                }

                let info = col().grow(1.0).min_w(0.0).gap(2.0).child(title_row).child(
                    text(subtitle)
                        .w_full()
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary)
                        .truncate(),
                );

                let remove_btn = tip(
                    el().key(format!("queue-pending-remove-{q_idx}"))
                        .role("button")
                        .label(format!("Remove {} from queue", q_item.item.name))
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .size(22.0, 22.0)
                        .radius(4.0)
                        .center()
                        .fill(t.control_track)
                        .hover_fill(danger_color.alpha(0.25))
                        .press_fill(danger_color.alpha(0.45))
                        .on_press(move |s: &mut State| s.remove_queued_item(&remove_id))
                        .child(text("-").font(type_::LABEL).color(t.text_secondary)),
                    tips,
                    "Remove this immutable snapshot from the queue",
                );

                let pending_row = row()
                    .key(format!("queue-pending-item-{q_idx}"))
                    .w_full()
                    .justify_between()
                    .items_center()
                    .gap(8.0)
                    .px(8.0)
                    .py(5.0)
                    .radius(radius::SM)
                    .fill(t.card)
                    .border(1.0, t.card_border)
                    .child(tip(info, tips, detail_tip))
                    .child(remove_btn);
                list = list.child(pending_row);
            }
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
    label_w: f32,
    value_text: String,
    value_w: f32,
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
            .px(6.0)
            .py(2.0)
            .radius(4.0)
            .fill(t.bg.alpha(0.45))
            .border(1.0, t.card_border.alpha(0.6))
            .child(
                el().w(label_w).child(
                    text(label)
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary),
                ),
            )
            .child(
                el().w(32.0).h(5.0).radius(2.5).fill(t.control_track).child(
                    el().w((32.0 * clamped).max(0.0))
                        .h(5.0)
                        .radius(2.5)
                        .fill(bar_color),
                ),
            )
            .child(
                el().w(value_w)
                    .justify_end()
                    .child(text(value_text).font(type_::MONO_CAPTION).color(t.text)),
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
        (
            0.0,
            "—".to_owned(),
            "System RAM usage (sampling...)".to_owned(),
        )
    };

    let local_scope = if s.selected_remote_server().is_some() {
        " (Local host)"
    } else {
        ""
    };
    let row_top = row()
        .w_full()
        .justify_between()
        .items_center()
        .gap(6.0)
        .child(resource_meter_pill(
            "res-cpu",
            "CPU",
            28.0,
            cpu_str,
            36.0,
            cpu_frac,
            format!("Host CPU utilization{local_scope}: {:.1}%", u.cpu_pct),
            tips,
            dark,
            t,
            accent,
        ))
        .child(resource_meter_pill(
            "res-ram",
            "RAM",
            32.0,
            ram_str,
            68.0,
            ram_frac,
            format!("{ram_tip}{local_scope}"),
            tips,
            dark,
            t,
            accent,
        ));

    let mut bar = col()
        .key("queue-resource-monitor")
        .w_full()
        .px(8.0)
        .py(4.0)
        .gap(4.0)
        .fill(t.card.alpha(0.75))
        .child(row_top);

    let has_gpu = u.gpu_util_pct.is_some();
    let has_vram = matches!((u.vram_used_mb, u.vram_total_mb), (Some(_), Some(vt)) if vt > 0);
    if has_gpu || has_vram {
        let mut row_bottom = row().w_full().justify_between().items_center().gap(6.0);
        if let Some(gpu_pct) = u.gpu_util_pct {
            row_bottom = row_bottom.child(resource_meter_pill(
                "res-gpu",
                "GPU",
                28.0,
                format!("{gpu_pct:.0}%"),
                36.0,
                gpu_pct / 100.0,
                format!("GPU compute utilization{local_scope}: {gpu_pct:.0}%"),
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
            row_bottom = row_bottom.child(resource_meter_pill(
                "res-vram",
                "VRAM",
                32.0,
                format!("{used_gb:.1}/{total_gb:.0}G"),
                68.0,
                (v_used as f32 / v_total as f32).clamp(0.0, 1.0),
                format!("GPU VRAM{local_scope}: {used_gb:.1} GB used of {total_gb:.1} GB total"),
                tips,
                dark,
                t,
                accent,
            ));
        }
        bar = bar.child(row_bottom);
    }

    if s.selected_remote_server().is_some() {
        bar = bar.child(
            text("Local machine telemetry (remote server executes queued jobs)")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .truncate(),
        );
    }

    bar
}

fn format_media_time(seconds: f64) -> String {
    if !seconds.is_finite() || seconds < 0.0 {
        return "--:--".to_owned();
    }
    let total = seconds.round() as u64;
    let mins = total / 60;
    let secs = total % 60;
    format!("{mins}:{secs:02}")
}

fn media_transport_bar(
    s: &State,
    player_opt: Option<&Player>,
    is_video: bool,
    t: Theme,
    accent: Color,
) -> El {
    let tips = s.config.enable_tooltips;
    let playing = player_opt.is_some_and(Player::is_playing);
    let dur_opt = player_opt
        .and_then(Player::duration)
        .filter(|d| d.is_finite() && *d > 0.0);
    let cur_sec = player_opt
        .map(Player::time)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(0.0);
    let raw_frac = match (s.media_scrubbing_frac, dur_opt) {
        (Some(f), _) => f.clamp(0.0, 1.0),
        (None, Some(d)) => (cur_sec / d) as f32,
        (None, None) => 0.0,
    }
    .clamp(0.0, 1.0);
    let display_cur = match (s.media_scrubbing_frac, dur_opt) {
        (Some(f), Some(d)) => f64::from(f) * d,
        _ => cur_sec,
    };
    let time_label = match dur_opt {
        Some(d) => format!(
            "{} / {}",
            format_media_time(display_cur),
            format_media_time(d)
        ),
        None => format!("{} / --:--", format_media_time(display_cur)),
    };

    let track_w = s.media_scrub_w.max(80.0);
    let has_media = player_opt.is_some();
    let mut scrub_track = el()
        .key("preview-video-scrub")
        .role("slider")
        .label("Seek playback position")
        .grow(1.0)
        .min_w(80.0)
        .h(16.0)
        .cursor(if has_media {
            Cursor::Pointer
        } else {
            Cursor::Default
        })
        .on_layout_tx(|s: &mut State, rect: [f32; 4], tx: &mut Tx| {
            tx.live_only();
            if rect[2] > 20.0 {
                s.media_scrub_w = rect[2];
            }
        })
        .child(
            el().w_full()
                .h(4.0)
                .absolute(0.0, 6.0)
                .radius(2.0)
                .fill(t.control_track)
                .child(
                    el().w((track_w * raw_frac).clamp(0.0, track_w))
                        .h(4.0)
                        .radius(2.0)
                        .fill(accent),
                ),
        )
        .child(
            el().size(12.0, 12.0)
                .radius(6.0)
                .fill(t.knob)
                .border(1.5, accent)
                .absolute(
                    (raw_frac * (track_w - 12.0)).clamp(0.0, (track_w - 12.0).max(0.0)),
                    2.0,
                ),
        );
    if has_media {
        scrub_track = scrub_track.on_drag(|s: &mut State, drag: &mut Drag, _tx: &mut Tx| {
            let frac = (drag.x / drag.w.max(1.0)).clamp(0.0, 1.0);
            match drag.phase {
                Phase::Down | Phase::Move => s.seek_media_fraction(frac, false),
                Phase::Up => s.seek_media_fraction(frac, true),
            }
        });
    }

    let play_btn = tip(
        el().key("preview-video-play-btn")
            .role("button")
            .label(if playing {
                "Pause preview"
            } else {
                "Play preview"
            })
            .focusable(true)
            .cursor(Cursor::Pointer)
            .size(24.0, 24.0)
            .radius(4.0)
            .center()
            .fill(accent.alpha(0.18))
            .hover_fill(accent.alpha(0.28))
            .on_press(|s: &mut State| s.toggle_media_playback())
            .child(icon(if playing { &ICON_PAUSE } else { &ICON_PLAY }, 13.0).color(accent)),
        tips,
        "Play or pause playback",
    );

    let looping = s.config.preview_video_loop;
    let loop_btn = tip(
        el().key("preview-video-loop-btn")
            .role("button")
            .label(if looping {
                "Disable playback loop"
            } else {
                "Enable playback loop"
            })
            .focusable(true)
            .cursor(Cursor::Pointer)
            .px(6.0)
            .h(24.0)
            .radius(4.0)
            .fill(if looping {
                accent.alpha(0.2)
            } else {
                t.control_track
            })
            .hover_fill(if looping { accent.alpha(0.3) } else { t.hover })
            .border(
                1.0,
                if looping {
                    accent.alpha(0.55)
                } else {
                    t.card_border
                },
            )
            .on_press(|s: &mut State| s.toggle_media_loop())
            .child(
                row()
                    .items_center()
                    .gap(4.0)
                    .child(icon(&ICON_LOOP, 12.0).color(if looping {
                        accent
                    } else {
                        t.text_secondary
                    }))
                    .child(
                        text(if looping { "Loop" } else { "Once" })
                            .font(type_::MONO_CAPTION)
                            .color(if looping { accent } else { t.text_secondary }),
                    ),
            ),
        tips,
        if looping {
            "Looping ON — click to play once and stop at the end"
        } else {
            "Looping OFF — click to loop playback continuously"
        },
    );

    let left_controls = row()
        .items_center()
        .gap(6.0)
        .child(play_btn)
        .child(loop_btn);

    let vol_pct = s.config.preview_audio_volume_pct.min(100);
    let is_muted = s.config.preview_audio_muted || vol_pct == 0;
    let eff_vol_frac = if is_muted {
        0.0
    } else {
        f32::from(vol_pct) / 100.0
    };
    let vol_icon = if is_muted {
        &ICON_VOLUME_MUTE
    } else if vol_pct <= 50 {
        &ICON_VOLUME_LOW
    } else {
        &ICON_VOLUME
    };
    let no_sound_track = is_video && player_opt.and_then(Player::has_sound) == Some(false);
    let vol_track_w = 68.0_f32;

    let vol_slider = el()
        .key("preview-video-volume")
        .role("slider")
        .label("Audio volume")
        .w(vol_track_w)
        .h(16.0)
        .cursor(Cursor::Pointer)
        .on_drag(|s: &mut State, drag: &mut Drag, _tx: &mut Tx| {
            let frac = (drag.x / drag.w.max(1.0)).clamp(0.0, 1.0);
            s.set_media_volume_pct((frac * 100.0).round() as u8);
            if matches!(drag.phase, Phase::Up) {
                s.spawn_save_config();
            }
        })
        .child(
            el().w(vol_track_w)
                .h(4.0)
                .absolute(0.0, 6.0)
                .radius(2.0)
                .fill(t.control_track)
                .child(
                    el().w((vol_track_w * eff_vol_frac).max(0.0))
                        .h(4.0)
                        .radius(2.0)
                        .fill(if is_muted { t.text_secondary } else { accent }),
                ),
        )
        .child(
            el().size(11.0, 11.0)
                .radius(5.5)
                .fill(t.knob)
                .border(1.5, if is_muted { t.text_secondary } else { accent })
                .absolute(
                    (eff_vol_frac * (vol_track_w - 11.0)).clamp(0.0, vol_track_w - 11.0),
                    2.5,
                ),
        );

    let mute_btn = tip(
        el().key("preview-video-mute-btn")
            .role("button")
            .label(if is_muted {
                "Unmute preview audio"
            } else {
                "Mute preview audio"
            })
            .focusable(true)
            .cursor(Cursor::Pointer)
            .size(22.0, 22.0)
            .radius(4.0)
            .center()
            .hover_fill(t.hover)
            .on_press(|s: &mut State| s.toggle_media_mute())
            .child(icon(vol_icon, 13.0).color(if is_muted { t.text_secondary } else { t.text })),
        tips,
        if is_muted {
            "Unmute preview audio"
        } else {
            "Mute preview audio"
        },
    );

    let mut right_audio =
        row()
            .items_center()
            .gap(5.0)
            .opacity(if no_sound_track { 0.45 } else { 1.0 });
    if no_sound_track {
        right_audio = right_audio.child(
            text("Silent")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary),
        );
    }
    right_audio = right_audio
        .child(mute_btn)
        .child(tip(
            vol_slider,
            tips,
            "Drag to adjust preview playback volume (0% to 100%)",
        ))
        .child(
            text(if is_muted {
                "0%".to_owned()
            } else {
                format!("{vol_pct}%")
            })
            .key("preview-video-volume-label")
            .w(32.0)
            .font(type_::MONO_CAPTION)
            .color(t.text_secondary),
        );

    col()
        .key("preview-video-controls")
        .w_full()
        .px(10.0)
        .py(6.0)
        .gap(5.0)
        .radius(radius::SM)
        .fill(t.card)
        .border(1.0, t.card_border)
        .child(
            row()
                .w_full()
                .items_center()
                .gap(8.0)
                .child(scrub_track)
                .child(
                    text(time_label)
                        .key("preview-video-time")
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary),
                ),
        )
        .child(
            row()
                .w_full()
                .items_center()
                .justify_between()
                .gap(8.0)
                .child(left_controls)
                .child(right_audio),
        )
}
