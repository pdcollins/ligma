//! Right-hand panel: Output Preview (with persistent Enable/Disable toggle and selectable
//! Error Reports) on top, separated by a draggable horizontal splitter from the relocated
//! Working Queue & Run Queue monitor on the bottom.

use std::collections::BTreeSet;
use std::path::Path;

use rune::tok::{self, Theme, motion, radius, type_};
use rune::{
    Color, Cursor, Drag, El, KeyEvent, Phase, Player, PlayerState, PointerPress, ScrollSpec,
    SurfaceFit, Tx, WheelEvent, col, el, hairline, icon, row, text, text_input,
};

use crate::config::QueueBehavior;
use crate::hf::cache;
use crate::icons::{
    ICON_EYE, ICON_EYE_OFF, ICON_FOLDER, ICON_LOOP, ICON_MUSIC, ICON_PAUSE, ICON_PLAY,
    ICON_REFRESH, ICON_VOLUME, ICON_VOLUME_LOW, ICON_VOLUME_MUTE, ICON_ZOOM_IN, ICON_ZOOM_OUT,
};
use crate::network::{JobPhase, QueuedJobItemSummary, QueuedJobSummary};
use crate::queue::WorkItemRunState;
use crate::ui::widgets::{secondary_button, secondary_button_tx, tip};
use crate::workspace::PreviewContent;
use crate::{
    ActiveRenameTarget, ContextMenuState, ContextMenuTarget, LigmaDragItem, RenameOutputSource,
    State,
};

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

fn preview_is_asset_path(s: &State, rel_path: &str) -> bool {
    let Some(h) = &s.active_project else {
        return rel_path.starts_with("assets/");
    };
    if h.project.output_record_by_path(rel_path).is_some() {
        return false;
    }
    let prefix = format!("{}/", h.project.assets_dir.trim_end_matches('/'));
    rel_path.starts_with(&prefix)
}

fn preview_display_name(s: &State, rel_path: &str) -> String {
    if let Some(h) = &s.active_project {
        if preview_is_asset_path(s, rel_path) {
            return h.project.asset_display_name(rel_path);
        }
        return h.project.output_display_name_for_path(rel_path);
    }
    Path::new(rel_path)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(rel_path)
        .to_owned()
}

fn is_preview_renaming(s: &State, rel_path: &str) -> bool {
    matches!(
        &s.active_rename,
        Some(ActiveRenameTarget::Output {
            rel_path: r,
            source: RenameOutputSource::PreviewBar,
            ..
        }) if r == rel_path
    ) || matches!(
        &s.active_rename,
        Some(ActiveRenameTarget::Asset {
            rel_path: r,
            from_preview: true,
        }) if r == rel_path
    )
}

fn preview_rename_bar(s: &State, rel_path: &str, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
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
            if !within && is_preview_renaming(s, &rel_blur) {
                s.cancel_active_rename();
            }
        })
        .child(
            text("Rename:")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary),
        )
        .child(
            text_input(&s.rename_edit, type_::MONO_CAPTION)
                .key("preview-rename-input")
                .label("Rename media item")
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
                .on_edit(|s: &mut State| &mut s.rename_edit)
                .on_input_key(|s: &mut State, ev: &KeyEvent, tx: &mut Tx| {
                    s.handle_rename_input_key(ev, tx)
                })
                .on_submit(|s: &mut State, _tx: &mut Tx| s.commit_active_rename()),
        )
        .child(tip(
            el().key("preview-rename-save")
                .role("button")
                .label("Confirm rename")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(8.0)
                .py(3.0)
                .radius(4.0)
                .fill(accent)
                .on_press(|s: &mut State| s.commit_active_rename())
                .child(text("Save").font(type_::MONO_CAPTION).color(t.knob)),
            tips,
            "Confirm new name (Enter)",
        ))
        .child(tip(
            el().key("preview-rename-cancel")
                .role("button")
                .label("Cancel rename")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(6.0)
                .py(3.0)
                .radius(4.0)
                .fill(t.control_track)
                .on_press(|s: &mut State| s.cancel_active_rename())
                .child(
                    text("Esc")
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary),
                ),
            tips,
            "Cancel rename (Esc)",
        ))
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
            } => Some(format!(
                "{} · {}",
                preview_display_name(s, rel_path),
                cache::format_bytes(*bytes_len)
            )),
            PreviewContent::Video {
                rel_path,
                bytes_len,
            } => Some(format!(
                "{} · {}",
                preview_display_name(s, rel_path),
                cache::format_bytes(*bytes_len)
            )),
            PreviewContent::Audio {
                rel_path,
                bytes_len,
            } => Some(format!(
                "{} · {}",
                preview_display_name(s, rel_path),
                cache::format_bytes(*bytes_len)
            )),
            PreviewContent::Lora {
                rel_path,
                bytes_len,
                ..
            } => Some(format!(
                "{} · {}",
                preview_display_name(s, rel_path),
                cache::format_bytes(*bytes_len)
            )),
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
                .max_w_full()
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
                let is_asset = preview_is_asset_path(s, rel_path);
                let rec_ctx = s
                    .active_project
                    .as_ref()
                    .and_then(|h| h.project.output_record_by_path(rel_path))
                    .map(|r| r.id.clone());
                let fname = preview_display_name(s, rel_path);
                let drag_payload = if !is_asset {
                    LigmaDragItem::Output {
                        output_id: rec_ctx.clone(),
                        rel_path: rel_path.clone(),
                    }
                } else {
                    LigmaDragItem::Asset {
                        rel_path: rel_path.clone(),
                    }
                };
                let is_renaming = is_preview_renaming(s, rel_path);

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
                            target: if is_asset {
                                ContextMenuTarget::Asset {
                                    rel_path: rel_ctx.clone(),
                                    from_preview: true,
                                }
                            } else {
                                ContextMenuTarget::Output {
                                    rel_path: rel_ctx.clone(),
                                    output_record_id: rec_ctx.clone(),
                                    source: RenameOutputSource::PreviewBar,
                                }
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
                let is_asset = preview_is_asset_path(s, rel_path);
                let rec_ctx = s
                    .active_project
                    .as_ref()
                    .and_then(|h| h.project.output_record_by_path(rel_path))
                    .map(|r| r.id.clone());
                let fname = preview_display_name(s, rel_path);
                let drag_payload = if !is_asset {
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

                let is_renaming = is_preview_renaming(s, rel_path);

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
                            target: if is_asset {
                                ContextMenuTarget::Asset {
                                    rel_path: rel_ctx.clone(),
                                    from_preview: true,
                                }
                            } else {
                                ContextMenuTarget::Output {
                                    rel_path: rel_ctx.clone(),
                                    output_record_id: rec_ctx.clone(),
                                    source: RenameOutputSource::PreviewBar,
                                }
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
                                    row()
                                        .pt(4.0)
                                        .gap(8.0)
                                        .child(tip(
                                            secondary_button(
                                                "preview-retry-video-btn",
                                                "Retry Preview",
                                                t,
                                                accent,
                                                |s| s.retry_current_media_preview(),
                                            ),
                                            tips,
                                            "Reload the built-in video player for this file",
                                        ))
                                        .child(tip(
                                            secondary_button(
                                                "preview-open-system-player-btn",
                                                "Open in System Player",
                                                t,
                                                accent,
                                                |s| s.open_current_preview_in_system_player(),
                                            ),
                                            tips,
                                            "Open this video in your OS default media player",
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
                let is_asset = preview_is_asset_path(s, rel_path);
                let rec_ctx = s
                    .active_project
                    .as_ref()
                    .and_then(|h| h.project.output_record_by_path(rel_path))
                    .map(|r| r.id.clone());
                let fname = preview_display_name(s, rel_path);
                let drag_payload = if !is_asset {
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
                            .max_w(440.0)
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
                                    .w_full()
                                    .items_center()
                                    .gap(8.0)
                                    .child(icon(&ICON_MUSIC, 20.0).color(accent))
                                    .child(
                                        text(fname)
                                            .shrink()
                                            .min_w(0.0)
                                            .font(type_::LABEL)
                                            .color(t.text)
                                            .truncate(),
                                    ),
                            )
                            .child(
                                text(format!(
                                    "{rel_path} · {}",
                                    cache::format_bytes(*bytes_len)
                                ))
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary)
                                .truncate(),
                            )
                            .child(
                                text(if let Some(err) = audio_failed_msg.as_ref() {
                                    format!("Could not decode this audio format natively ({err}). Retry or open it in your system player.")
                                } else {
                                    "Click Play below to listen · Drag onto a video or audio work item to attach as a reference".to_owned()
                                })
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary)
                                .wrap(),
                            )
                            .child({
                                let mut actions = row().pt(2.0).gap(8.0);
                                if audio_failed_msg.is_some() {
                                    actions = actions.child(tip(
                                        secondary_button(
                                            "preview-retry-audio-btn",
                                            "Retry Preview",
                                            t,
                                            accent,
                                            |s| s.retry_current_media_preview(),
                                        ),
                                        tips,
                                        "Reload the built-in audio player for this file",
                                    ));
                                }
                                actions.child(tip(
                                    secondary_button(
                                        "preview-open-system-player-btn",
                                        "Open in System Player",
                                        t,
                                        accent,
                                        |s| s.open_current_preview_in_system_player(),
                                    ),
                                    tips,
                                    "Open this audio file in your OS default media player",
                                ))
                            }),
                    );

                let is_renaming = is_preview_renaming(s, rel_path);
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
                            target: if is_asset {
                                ContextMenuTarget::Asset {
                                    rel_path: rel_ctx.clone(),
                                    from_preview: true,
                                }
                            } else {
                                ContextMenuTarget::Output {
                                    rel_path: rel_ctx.clone(),
                                    output_record_id: rec_ctx.clone(),
                                    source: RenameOutputSource::PreviewBar,
                                }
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
                                    .min_w(0.0)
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
                        .max_w_full()
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary)
                        .wrap(),
                ),
            PreviewContent::Lora {
                rel_path,
                bytes_len: _,
                summary,
                preview_image,
                preview_image_rel,
            } => {
                let rel_use = rel_path.clone();
                let rel_reveal = rel_path.clone();
                let rel_export = rel_path.clone();
                let mut card = col()
                    .key("preview-lora-card")
                    .grow(1.0)
                    .w_full()
                    .min_h(0.0)
                    .scroll(ScrollSpec::default())
                    .padding(16.0)
                    .gap(12.0)
                    .child(
                        row()
                            .w_full()
                            .items_center()
                            .justify_between()
                            .gap(8.0)
                            .child(
                                col()
                                    .shrink()
                                    .min_w(0.0)
                                    .gap(2.0)
                                    .child(
                                        text(preview_display_name(s, rel_path))
                                            .font(type_::TITLE)
                                            .color(t.text)
                                            .truncate(),
                                    )
                                    .child(
                                        text(rel_path.clone())
                                            .font(type_::MONO_CAPTION)
                                            .color(t.text_secondary)
                                            .truncate(),
                                    ),
                            )
                            .child(
                                row()
                                    .items_center()
                                    .gap(6.0)
                                    .child(tip(
                                        el().key("preview-lora-use-in-image")
                                            .role("button")
                                            .label("Use trained LoRA in new Image work item")
                                            .focusable(true)
                                            .cursor(Cursor::Pointer)
                                            .px(10.0)
                                            .py(5.0)
                                            .radius(radius::SM)
                                            .fill(accent)
                                            .hover_fill(accent.alpha(0.88))
                                            .on_press(move |s: &mut State| {
                                                s.create_image_work_item_for_lora(rel_use.clone());
                                            })
                                            .child(
                                                text("Use in New Image...")
                                                    .font(type_::LABEL)
                                                    .color(Color::WHITE),
                                            ),
                                        tips,
                                        "Create a new Image work item pre-configured with this LoRA and its trigger phrase",
                                    ))
                                    .child(secondary_button_tx(
                                        "preview-lora-export",
                                        "Export",
                                        t,
                                        accent,
                                        move |s: &mut State, tx| {
                                            s.open_export_file_dialog(rel_export.clone(), tx)
                                        },
                                    ))
                                    .child(tip(
                                        el().key("preview-lora-reveal")
                                            .role("button")
                                            .label("Reveal LoRA in file browser")
                                            .focusable(true)
                                            .cursor(Cursor::Pointer)
                                            .px(8.0)
                                            .py(5.0)
                                            .radius(radius::SM)
                                            .fill(t.control_track)
                                            .hover_fill(t.hover)
                                            .on_press(move |s: &mut State| {
                                                s.spawn_reveal_in_file_browser(rel_reveal.clone());
                                            })
                                            .child(
                                                text("Reveal")
                                                    .font(type_::MONO_CAPTION)
                                                    .color(t.text),
                                            ),
                                        tips,
                                        "Show this .safetensors file in Finder / File Explorer",
                                    )),
                            ),
                    );

                let mut meta_box = col()
                    .w_full()
                    .padding(10.0)
                    .gap(6.0)
                    .radius(radius::MD)
                    .fill(t.card.alpha(0.65))
                    .border(1.0, t.card_border);
                let add_meta_row = |box_el: El, k: &str, v: String, accent_val: bool| -> El {
                    box_el.child(
                        row()
                            .w_full()
                            .items_center()
                            .justify_between()
                            .gap(8.0)
                            .child(text(k).w(120.0).font(type_::LABEL).color(t.text_secondary))
                            .child(
                                text(v)
                                    .grow(1.0)
                                    .min_w(0.0)
                                    .font(type_::MONO_CAPTION)
                                    .color(if accent_val { accent } else { t.text })
                                    .truncate(),
                            ),
                    )
                };
                if let Some(sum) = summary {
                    meta_box = add_meta_row(meta_box, "Target Model", sum.target_label.clone(), true);
                    if let Some(ref bm) = sum.base_model {
                        meta_box = add_meta_row(meta_box, "Trained On", bm.clone(), false);
                    }
                    if let Some(ref trig) = sum.trigger_word {
                        meta_box = add_meta_row(meta_box, "Trigger Phrase", trig.clone(), true);
                    }
                    if let (Some(r), Some(a)) = (sum.rank, sum.alpha) {
                        meta_box = add_meta_row(
                            meta_box,
                            "Rank / Alpha",
                            format!("r={r} · α={a}"),
                            false,
                        );
                    }
                    if let Some(ref p) = sum.preset {
                        meta_box = add_meta_row(meta_box, "Preset", p.clone(), false);
                    }
                    if let Some(st) = sum.steps {
                        let loss_str = sum
                            .final_loss
                            .as_deref()
                            .map(|l| format!("{st} steps · final loss {l}"))
                            .unwrap_or_else(|| format!("{st} steps"));
                        meta_box = add_meta_row(meta_box, "Training", loss_str, false);
                    }
                } else {
                    meta_box = add_meta_row(
                        meta_box,
                        "Format",
                        "LoRA Adapter (.safetensors)".to_owned(),
                        false,
                    );
                }
                card = card.child(meta_box);

                if let Some(img) = preview_image {
                    let cap_label = preview_image_rel
                        .as_deref()
                        .map(|p| format!("Validation Sample ({p})"))
                        .unwrap_or_else(|| "Validation Sample".to_owned());
                    card = card.child(
                        col()
                            .w_full()
                            .gap(6.0)
                            .child(text(cap_label).font(type_::SECTION).color(t.text_secondary))
                            .child(
                                el().w_full()
                                    .h(280.0)
                                    .radius(radius::MD)
                                    .clip_rounded(radius::MD)
                                    .fill(t.card.alpha(0.4))
                                    .border(1.0, t.card_border)
                                    .center()
                                    .child(
                                        el().w_full()
                                            .h_full()
                                            .pixels_fit(img.pixels(), SurfaceFit::Fit),
                                    ),
                            ),
                    );
                }
                card
            }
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
                        .max_w_full()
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
    let compact_footer =
        s.active_menu.is_some() || s.window_size.0 * (1.0 - s.workspace_split_frac) < 420.0;
    let zoom_frac = ((s.preview_zoom - 1.0) / 5.0).clamp(0.0, 1.0);
    let zoom_track_w = if compact_footer { 54.0_f32 } else { 76.0_f32 };
    let mut zoom_slider = el()
        .key("preview-zoom-slider")
        .role("slider")
        .label("Preview zoom level")
        .a11y_value(format!("{:.0}%", s.preview_zoom * 100.0))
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
        .px(if compact_footer { 6.0 } else { 10.0 })
        .items_center()
        .gap(if compact_footer { 4.0 } else { 8.0 })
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
                .gap(if compact_footer { 4.0 } else { 6.0 })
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

fn format_elapsed_short(ms: u64) -> String {
    if ms < 1_000 {
        format!("{ms}ms")
    } else if ms < 60_000 {
        format!("{:.1}s", ms as f64 / 1000.0)
    } else {
        let secs = ms / 1000;
        format!("{}m {}s", secs / 60, secs % 60)
    }
}

fn synthetic_fallback_item(job: &QueuedJobSummary) -> QueuedJobItemSummary {
    let state = match job.phase {
        JobPhase::Queued => WorkItemRunState::Queued,
        JobPhase::Running => WorkItemRunState::Running {
            step: job.active_step,
            total: job.active_total,
            message: job.active_message.clone(),
        },
        JobPhase::Completed => WorkItemRunState::Completed,
        JobPhase::Failed => WorkItemRunState::Failed {
            message: job.active_message.clone(),
        },
        JobPhase::Cancelled => WorkItemRunState::Cancelled,
    };
    let name = job
        .active_item_name
        .clone()
        .unwrap_or_else(|| job.project_name.clone());
    let subtitle = if job.phase.is_active() {
        format!(
            "{} · {}/{} items",
            job.project_name, job.completed_items, job.total_items
        )
    } else if job.phase == JobPhase::Completed && job.failed_items > 0 {
        format!(
            "Partial · {}/{} ({} failed)",
            job.completed_items, job.total_items, job.failed_items
        )
    } else {
        format!(
            "{} · {}/{} items",
            job.project_name, job.completed_items, job.total_items
        )
    };
    QueuedJobItemSummary {
        item_id: job.job_id.clone(),
        source_work_item_id: None,
        is_variation: false,
        name,
        kind_badge: "JOB".to_owned(),
        subtitle,
        state,
        output_path: None,
        elapsed_ms: None,
        finish_seq: 0,
        dismissed: false,
    }
}

fn working_queue_pane(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let ok_color = tok::accent(4, s.config.dark_mode);
    let warn_color = tok::accent(3, s.config.dark_mode);
    let danger_color = tok::accent(2, s.config.dark_mode);

    let active_proj_name = s
        .active_project
        .as_ref()
        .map(|h| h.project.name.as_str())
        .unwrap_or("");
    let queued_items: &[crate::project::QueuedWorkItem] = s
        .active_project
        .as_ref()
        .map(|h| h.project.queued_items.as_slice())
        .unwrap_or(&[]);
    let staged_count = queued_items.len();

    struct ActiveRow {
        is_client_remote: bool,
        job_id: String,
        batch_has_other_items: bool,
        owner_badge: String,
        owner_color: Color,
        project_name: String,
        show_project_name: bool,
        item: QueuedJobItemSummary,
    }

    struct SubmittedBatchGroup {
        is_client_remote: bool,
        job_id: String,
        owner_badge: String,
        owner_color: Color,
        project_name: String,
        show_project_name: bool,
        is_running_job: bool,
        has_running_item: bool,
        items: Vec<QueuedJobItemSummary>,
    }

    struct CompletedRow {
        owner_badge: String,
        owner_color: Color,
        project_name: String,
        show_project_name: bool,
        can_preview: bool,
        report_key: Option<String>,
        item: QueuedJobItemSummary,
        order_idx: usize,
    }

    let mut in_progress_rows: Vec<ActiveRow> = Vec::new();
    let mut submitted_groups: Vec<SubmittedBatchGroup> = Vec::new();
    let mut completed_rows: Vec<CompletedRow> = Vec::new();
    let mut covered_report_keys: BTreeSet<String> = BTreeSet::new();

    let all_jobs: Vec<(bool, &QueuedJobSummary)> = s
        .remote_queue
        .iter()
        .map(|j| (true, j))
        .chain(s.coordinator_queue.iter().map(|j| (false, j)))
        .collect();

    for (is_client_remote, job) in all_jobs {
        let owner_color = if job.owner.is_remote() {
            warn_color
        } else {
            accent
        };
        let owner_badge = job.owner.badge(is_client_remote);
        let is_incoming_remote = !is_client_remote && job.owner.is_remote();
        let show_project_name = is_incoming_remote
            || (!active_proj_name.is_empty() && job.project_name != active_proj_name);
        let can_preview_job = !is_incoming_remote
            && !active_proj_name.is_empty()
            && job.project_name == active_proj_name;

        let fallback_slice;
        let items: &[QueuedJobItemSummary] = if job.items.is_empty() {
            fallback_slice = [synthetic_fallback_item(job)];
            &fallback_slice
        } else {
            &job.items
        };

        let mut job_has_running = false;
        let mut job_queued_items: Vec<QueuedJobItemSummary> = Vec::new();
        let batch_has_other_items = items
            .iter()
            .any(|it| matches!(it.state, WorkItemRunState::Queued | WorkItemRunState::Idle));

        for item in items {
            if item.dismissed {
                continue;
            }
            match &item.state {
                WorkItemRunState::Running { .. } => {
                    job_has_running = true;
                    in_progress_rows.push(ActiveRow {
                        is_client_remote,
                        job_id: job.job_id.clone(),
                        batch_has_other_items,
                        owner_badge: owner_badge.clone(),
                        owner_color,
                        project_name: job.project_name.clone(),
                        show_project_name,
                        item: item.clone(),
                    });
                }
                WorkItemRunState::Queued | WorkItemRunState::Idle => {
                    job_queued_items.push(item.clone());
                }
                WorkItemRunState::Completed
                | WorkItemRunState::Skipped
                | WorkItemRunState::Failed { .. }
                | WorkItemRunState::Cancelled => {
                    let report_key = if matches!(item.state, WorkItemRunState::Failed { .. }) {
                        if s.work_item_reports.contains_key(&item.item_id) {
                            covered_report_keys.insert(item.item_id.clone());
                            Some(item.item_id.clone())
                        } else if let Some(src_id) = s.active_queue_source_map.get(&item.item_id)
                            && s.work_item_reports.contains_key(src_id)
                        {
                            covered_report_keys.insert(src_id.clone());
                            Some(src_id.clone())
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let order_idx = completed_rows.len();
                    completed_rows.push(CompletedRow {
                        owner_badge: owner_badge.clone(),
                        owner_color,
                        project_name: job.project_name.clone(),
                        show_project_name,
                        can_preview: can_preview_job
                            && matches!(
                                item.state,
                                WorkItemRunState::Completed | WorkItemRunState::Skipped
                            )
                            && item.output_path.is_some(),
                        report_key,
                        item: item.clone(),
                        order_idx,
                    });
                }
            }
        }

        if !job_queued_items.is_empty() {
            submitted_groups.push(SubmittedBatchGroup {
                is_client_remote,
                job_id: job.job_id.clone(),
                owner_badge,
                owner_color,
                project_name: job.project_name.clone(),
                show_project_name,
                is_running_job: job.phase == JobPhase::Running,
                has_running_item: job_has_running,
                items: job_queued_items,
            });
        }
    }

    // Any orphan error reports not represented by a failed row above still surface in COMPLETED
    // so users can always View/Export them and Clear Done cleans them up (#33).
    for (wi_id, report) in &s.work_item_reports {
        if covered_report_keys.contains(wi_id) {
            continue;
        }
        let order_idx = completed_rows.len();
        completed_rows.push(CompletedRow {
            owner_badge: "ERROR".to_owned(),
            owner_color: danger_color,
            project_name: active_proj_name.to_owned(),
            show_project_name: false,
            can_preview: false,
            report_key: Some(wi_id.clone()),
            item: QueuedJobItemSummary {
                item_id: wi_id.clone(),
                source_work_item_id: Some(wi_id.clone()),
                is_variation: false,
                name: report.work_item_name.clone(),
                kind_badge: "ERR".to_owned(),
                subtitle: report.summary.clone(),
                state: WorkItemRunState::Failed {
                    message: report.summary.clone(),
                },
                output_path: None,
                elapsed_ms: None,
                finish_seq: u64::MAX.saturating_sub(order_idx as u64),
                dismissed: false,
            },
            order_idx,
        });
    }

    // Most recently completed items first at the top of the COMPLETED section.
    completed_rows.sort_by(|a, b| {
        b.item
            .finish_seq
            .cmp(&a.item.finish_seq)
            .then_with(|| b.order_idx.cmp(&a.order_idx))
    });

    let active_count = in_progress_rows.len() + usize::from(s.on_demand_gpu_task.is_some());
    let submitted_queued_count: usize = submitted_groups.iter().map(|g| g.items.len()).sum();
    let total_queued_count = submitted_queued_count + staged_count;
    let completed_count = completed_rows.len();
    let mut done_ok_count = 0usize;
    let mut failed_rows_count = 0usize;
    let mut cancelled_rows_count = 0usize;
    for r in &completed_rows {
        match &r.item.state {
            WorkItemRunState::Failed { .. } => failed_rows_count += 1,
            WorkItemRunState::Cancelled => cancelled_rows_count += 1,
            _ => done_ok_count += 1,
        }
    }

    let has_failed_items = !s.failed_queue_snapshots.is_empty()
        || failed_rows_count > 0
        || s.work_item_states
            .values()
            .any(|st| matches!(st, WorkItemRunState::Failed { .. }));
    let has_finished = completed_count > 0
        || !s.work_item_reports.is_empty()
        || s.coordinator_queue
            .iter()
            .chain(s.remote_queue.iter())
            .any(|j| !j.phase.is_active());

    let mut count_parts: Vec<String> = Vec::new();
    if active_count > 0 {
        count_parts.push(format!("{active_count} active"));
    }
    if total_queued_count > 0 {
        count_parts.push(format!("{total_queued_count} queued"));
    }
    if done_ok_count > 0 {
        count_parts.push(format!("{done_ok_count} done"));
    }
    if failed_rows_count > 0 {
        count_parts.push(format!("{failed_rows_count} failed"));
    }
    if cancelled_rows_count > 0 {
        count_parts.push(format!("{cancelled_rows_count} cancelled"));
    }

    let header_title = if !count_parts.is_empty() {
        let joined = count_parts.join(" · ");
        if let Some(srv) = &s.lan_server
            && active_count == 0
        {
            format!("QUEUE ({joined}) · LAN :{}", srv.port)
        } else {
            format!("QUEUE ({joined})")
        }
    } else if let Some(srv) = &s.lan_server {
        format!("QUEUE · LAN :{}", srv.port)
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
                .px(12.0)
                .py(6.0)
                .radius(radius::SM)
                .center()
                .fill(accent)
                .hover_fill(accent.mix(Color::WHITE, 0.14))
                .press_fill(accent.mix(Color::BLACK, 0.14))
                .motion(motion::SNAPPY)
                .on_press(|s: &mut State| s.spawn_run_queue())
                .child(text(label).font(type_::LABEL).color(t.knob)),
            tips,
            tooltip,
        )
    };

    let queue_folder_open = s.open_dropdown.as_deref() == Some("queue-output-folder");
    let queue_folder_active: Option<(String, String)> = s.active_project.as_ref().and_then(|h| {
        let fid = h.project.queue_output_folder_id.as_deref()?;
        let folder = h.project.outputs_tree.folder(fid)?;
        Some((folder.id.clone(), folder.name.clone()))
    });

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
            "Clear completed, failed, or cancelled items and error reports from the queue monitor",
        ));
    }
    if s.active_project.is_some() {
        let folder_label = queue_folder_active
            .as_ref()
            .map(|(_, name)| name.clone())
            .unwrap_or_else(|| "Outputs".to_owned());
        let folder_selected = queue_folder_active.is_some();
        let folder_tip = if let Some((_, name)) = &queue_folder_active {
            format!(
                "Batch outputs will be placed directly into folder '{name}'. Click to change or create a new root folder before running."
            )
        } else {
            "Choose a root-level Outputs folder (or create a new one) to receive generated outputs from the next queue run.".to_owned()
        };
        let chevron = if queue_folder_open { "▴" } else { "▾" };
        header_actions = header_actions.child(tip(
            row()
                .key("queue-output-folder-btn")
                .role("button")
                .label(format!("Queue output folder: {folder_label}"))
                .focusable(true)
                .cursor(Cursor::Pointer)
                .items_center()
                .gap(5.0)
                .px(8.0)
                .py(5.0)
                .radius(radius::SM)
                .fill(if queue_folder_open || folder_selected {
                    accent.alpha(0.14)
                } else {
                    t.control_track
                })
                .hover_fill(if folder_selected {
                    accent.alpha(0.22)
                } else {
                    t.hover
                })
                .border(
                    1.0,
                    if queue_folder_open || folder_selected {
                        accent.alpha(0.55)
                    } else {
                        t.card_border
                    },
                )
                .on_press(|s: &mut State| {
                    if s.open_dropdown.as_deref() == Some("queue-output-folder") {
                        s.open_dropdown = None;
                        s.cancel_queue_new_folder();
                    } else {
                        s.context_menu = None;
                        s.cancel_queue_new_folder();
                        s.open_dropdown = Some("queue-output-folder".to_owned());
                    }
                })
                .child(icon(&ICON_FOLDER, 12.0).color(if folder_selected {
                    accent
                } else {
                    t.text_secondary
                }))
                .child(
                    text(folder_label)
                        .max_w(112.0)
                        .font(type_::MONO_CAPTION)
                        .color(if folder_selected { accent } else { t.text })
                        .truncate(),
                )
                .child(
                    text(chevron)
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary),
                ),
            tips,
            folder_tip,
        ));
    }
    if s.queue_running {
        // When targeting a LAN server, allow streaming another prepared batch right behind
        // active remote jobs without waiting for Batch 1 to finish.
        if s.can_submit_remote_batch() && staged_count > 0 {
            header_actions = header_actions.child(run_btn(
                format!("Run Queue ({staged_count})"),
                "Stream the queued items to the connected LAN server right behind active remote job(s)",
            ));
        }
        header_actions = header_actions.child(tip(
            secondary_button(
                "queue-cancel-btn",
                "Cancel",
                t,
                tok::accent(2, s.config.dark_mode),
                |s: &mut State| s.cancel_queue_run(),
            ),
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
        let label = if staged_count > 0 {
            format!("Run Queue ({staged_count})")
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
        .flex_wrap()
        .px(12.0)
        .py(6.0)
        .justify_between()
        .items_center()
        .gap(8.0)
        .fill(t.card.alpha(0.7))
        .child(
            text(header_title)
                .shrink()
                .min_w(0.0)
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

    let has_any_section = active_count > 0 || total_queued_count > 0 || completed_count > 0;
    if !has_any_section {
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
        let mut rendered_section = false;

        // ── SECTION 1: IN PROGRESS ───────────────────────────────────────────
        if active_count > 0 {
            rendered_section = true;
            list = list.child(
                row()
                    .key("queue-section-active")
                    .w_full()
                    .justify_between()
                    .items_center()
                    .gap(6.0)
                    .child(
                        text(format!("IN PROGRESS ({active_count})"))
                            .font(type_::SECTION)
                            .color(accent),
                    ),
            );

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

            for (idx, active) in in_progress_rows.into_iter().enumerate() {
                let (step, total, msg) = match &active.item.state {
                    WorkItemRunState::Running {
                        step,
                        total,
                        message,
                    } => (*step, *total, message.clone()),
                    _ => (0, 0, "Running...".to_owned()),
                };
                let step_part = if total > 0 {
                    let ratio = format!("{step}/{total}");
                    if msg.contains(&ratio) {
                        String::new()
                    } else {
                        format!(" ({ratio})")
                    }
                } else {
                    String::new()
                };
                let proj_prefix = if active.show_project_name {
                    format!("{} · ", active.project_name)
                } else {
                    String::new()
                };
                let status_line = if active.item.subtitle.is_empty() {
                    format!("{proj_prefix}{msg}{step_part}")
                } else {
                    format!("{proj_prefix}{msg}{step_part} · {}", active.item.subtitle)
                };

                let title_row = row()
                    .w_full()
                    .items_center()
                    .gap(5.0)
                    .child(
                        el().px(4.0)
                            .py(1.0)
                            .radius(3.0)
                            .fill(t.control_track)
                            .child(
                                text(active.item.kind_badge.clone())
                                    .font(type_::MONO_CAPTION)
                                    .color(accent),
                            ),
                    )
                    .child(
                        text(active.item.name.clone())
                            .grow(1.0)
                            .min_w(0.0)
                            .font(type_::LABEL)
                            .color(t.text)
                            .truncate(),
                    )
                    .child(
                        el().px(5.0)
                            .py(1.0)
                            .radius(3.0)
                            .fill(active.owner_color.alpha(0.18))
                            .child(
                                text(active.owner_badge.clone())
                                    .font(type_::MONO_CAPTION)
                                    .color(active.owner_color),
                            ),
                    );

                let mut info_col = col().grow(1.0).min_w(0.0).gap(3.0).child(title_row).child(
                    text(status_line)
                        .w_full()
                        .font(type_::MONO_CAPTION)
                        .color(accent)
                        .truncate(),
                );

                if total > 0 {
                    let frac = (step as f32 / total as f32).clamp(0.0, 1.0);
                    let mut bar = row()
                        .w_full()
                        .h(3.0)
                        .radius(2.0)
                        .clip_rounded(2.0)
                        .fill(t.control_track);
                    if frac > 0.001 {
                        bar = bar.child(el().grow(frac).h_full().fill(active.owner_color));
                    }
                    if frac < 0.999 {
                        bar = bar.child(el().grow(1.0 - frac).h_full());
                    }
                    info_col = info_col.child(bar);
                }

                let job_id_cancel = active.job_id.clone();
                let is_client_remote = active.is_client_remote;
                let cancel_btn = tip(
                    el().key(format!("queue-active-cancel-{idx}"))
                        .role("button")
                        .label(format!("Cancel job {}", active.job_id))
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(if active.batch_has_other_items {
                            6.0
                        } else {
                            7.0
                        })
                        .py(if active.batch_has_other_items {
                            2.0
                        } else {
                            3.0
                        })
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
                        .child(
                            text(if active.batch_has_other_items {
                                "Stop All"
                            } else {
                                "Cancel"
                            })
                            .font(type_::MONO_CAPTION)
                            .color(danger_color),
                        ),
                    tips,
                    if active.batch_has_other_items {
                        "Cancel this entire active batch run"
                    } else {
                        "Stop this active item and free GPU/system memory"
                    },
                );

                let action_controls = if active.batch_has_other_items {
                    let kill_job_id = active.job_id.clone();
                    let kill_item_id = active.item.item_id.clone();
                    let kill_btn = tip(
                        el().key(format!("queue-active-kill-item-{idx}"))
                            .role("button")
                            .label(format!("Kill item {}", active.item.name))
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .px(6.0)
                            .py(2.0)
                            .radius(4.0)
                            .fill(warn_color.alpha(0.18))
                            .hover_fill(warn_color.alpha(0.34))
                            .on_press(move |s: &mut State| {
                                s.cancel_queue_item(&kill_job_id, &kill_item_id, is_client_remote);
                            })
                            .child(
                                text("Kill Item")
                                    .font(type_::MONO_CAPTION)
                                    .color(warn_color),
                            ),
                        tips,
                        "Immediately kill this in-flight item to reclaim RAM/VRAM and continue the remaining items in this batch",
                    );
                    col().items_end().gap(3.0).child(kill_btn).child(cancel_btn)
                } else {
                    cancel_btn
                };

                list = list.child(
                    row()
                        .key(format!("queue-active-item-{idx}"))
                        .w_full()
                        .justify_between()
                        .items_center()
                        .gap(8.0)
                        .px(8.0)
                        .py(6.0)
                        .radius(radius::SM)
                        .fill(t.card)
                        .border(1.0, active.owner_color.alpha(0.60))
                        .child(info_col)
                        .child(action_controls),
                );
            }
        }

        // ── SECTION 2: QUEUED ────────────────────────────────────────────────
        if total_queued_count > 0 {
            if rendered_section {
                list = list.child(el().w_full().py(2.0).child(hairline(t.separator)));
            }
            rendered_section = true;

            let mode_badge = if s.queue_running {
                match s.config.queue_behavior {
                    QueueBehavior::Batching => Some((
                        "waits for Run Queue",
                        t.text_secondary,
                        "Batching mode (default): staged items wait until you click Run Queue again so models can be grouped for pipeline reuse. Change in Settings -> Queue Behavior.",
                    )),
                    QueueBehavior::Continuous => Some((
                        "auto-starts next",
                        accent,
                        "Continuous mode: staged items automatically start generating as soon as the current run finishes (or stream immediately to a LAN server). Note: pipelines are not reused across run boundaries.",
                    )),
                }
            } else {
                None
            };

            let mut queued_hdr = row()
                .key("queue-section-queued")
                .w_full()
                .justify_between()
                .items_center()
                .gap(6.0)
                .child(
                    text(format!("QUEUED ({total_queued_count})"))
                        .font(type_::SECTION)
                        .color(t.text_secondary),
                );
            // If only staged items exist while running, attach the mode badge right on the section header.
            if submitted_groups.is_empty()
                && let Some((badge_text, badge_col, badge_tip)) = mode_badge
            {
                queued_hdr = queued_hdr.child(tip(
                    el().px(5.0)
                        .py(1.0)
                        .radius(3.0)
                        .fill(badge_col.alpha(0.14))
                        .child(text(badge_text).font(type_::MONO_CAPTION).color(badge_col)),
                    tips,
                    badge_tip,
                ));
            }
            list = list.child(queued_hdr);

            // Sub-group A: Already-submitted / in-flight items waiting inside active or queued batches.
            let mut flat_sub_idx = 0usize;
            for (g_idx, group) in submitted_groups.into_iter().enumerate() {
                let remaining = group.items.len();
                let group_label = if group.is_running_job || group.has_running_item {
                    format!("Active Run · {remaining} remaining")
                } else {
                    format!("Submitted Batch · {remaining} waiting")
                };
                let mut sub_hdr = row()
                    .key(format!("queue-submitted-group-{g_idx}"))
                    .w_full()
                    .justify_between()
                    .items_center()
                    .gap(6.0)
                    .child(
                        row()
                            .grow(1.0)
                            .min_w(0.0)
                            .items_center()
                            .gap(5.0)
                            .child(
                                el().px(5.0)
                                    .py(1.0)
                                    .radius(3.0)
                                    .fill(group.owner_color.alpha(0.16))
                                    .child(
                                        text(group.owner_badge.clone())
                                            .font(type_::MONO_CAPTION)
                                            .color(group.owner_color),
                                    ),
                            )
                            .child(
                                text(if group.show_project_name {
                                    format!("{} · {group_label}", group.project_name)
                                } else {
                                    group_label
                                })
                                .shrink()
                                .min_w(0.0)
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary)
                                .truncate(),
                            ),
                    );
                if !group.has_running_item {
                    let cancel_job_id = group.job_id.clone();
                    let is_client_remote = group.is_client_remote;
                    sub_hdr = sub_hdr.child(tip(
                        el().key(format!("queue-submitted-cancel-{g_idx}"))
                            .role("button")
                            .label(format!("Cancel queued batch {}", group.job_id))
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .px(6.0)
                            .py(2.0)
                            .radius(4.0)
                            .fill(danger_color.alpha(0.14))
                            .hover_fill(danger_color.alpha(0.28))
                            .on_press(move |s: &mut State| {
                                if is_client_remote {
                                    if s.active_remote_jobs
                                        .iter()
                                        .any(|j| j.runner_id == cancel_job_id)
                                    {
                                        s.cancel_remote_job(&cancel_job_id);
                                    } else {
                                        s.cancel_queue_run();
                                    }
                                } else {
                                    s.job_coordinator.cancel_job(&cancel_job_id);
                                    s.coordinator_queue = s.job_coordinator.snapshot_queue();
                                }
                            })
                            .child(text("Cancel").font(type_::MONO_CAPTION).color(danger_color)),
                        tips,
                        "Cancel this submitted batch before it starts",
                    ));
                }
                list = list.child(sub_hdr);

                let group_job_id_items = group.job_id.clone();
                let group_is_remote = group.is_client_remote;
                for item in group.items {
                    let idx_now = flat_sub_idx;
                    flat_sub_idx += 1;
                    let tip_text = format!(
                        "{} [{}]\n{}\nStatus: Waiting in submitted run ({})",
                        item.name, item.kind_badge, item.subtitle, group.owner_badge
                    );
                    let info = col()
                        .grow(1.0)
                        .min_w(0.0)
                        .gap(2.0)
                        .child(
                            row()
                                .w_full()
                                .items_center()
                                .gap(5.0)
                                .child(
                                    el().px(4.0)
                                        .py(1.0)
                                        .radius(3.0)
                                        .fill(t.control_track)
                                        .child(
                                            text(item.kind_badge.clone())
                                                .font(type_::MONO_CAPTION)
                                                .color(accent),
                                        ),
                                )
                                .child(
                                    text(item.name.clone())
                                        .shrink()
                                        .min_w(0.0)
                                        .font(type_::LABEL)
                                        .color(t.text)
                                        .truncate(),
                                ),
                        )
                        .child(
                            text(item.subtitle.clone())
                                .w_full()
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary)
                                .truncate(),
                        );

                    let waiting_pill = el()
                        .px(5.0)
                        .py(1.0)
                        .radius(3.0)
                        .fill(t.control_track)
                        .child(
                            text("Waiting")
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary),
                        );

                    let skip_job_id = group_job_id_items.clone();
                    let skip_item_id = item.item_id.clone();
                    let skip_btn = tip(
                        el().key(format!("queue-submitted-item-cancel-{idx_now}"))
                            .role("button")
                            .label(format!("Cancel waiting item {}", item.name))
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .px(5.0)
                            .py(1.0)
                            .radius(3.0)
                            .fill(danger_color.alpha(0.14))
                            .hover_fill(danger_color.alpha(0.30))
                            .on_press(move |s: &mut State| {
                                s.cancel_queue_item(&skip_job_id, &skip_item_id, group_is_remote);
                            })
                            .child(text("x").font(type_::MONO_CAPTION).color(danger_color)),
                        tips,
                        "Cancel this waiting item without stopping the rest of the batch",
                    );

                    list = list.child(
                        row()
                            .key(format!("queue-submitted-item-{idx_now}"))
                            .w_full()
                            .justify_between()
                            .items_center()
                            .gap(8.0)
                            .px(8.0)
                            .py(5.0)
                            .radius(radius::SM)
                            .fill(t.card.alpha(0.85))
                            .border(1.0, t.card_border)
                            .child(tip(info, tips, tip_text))
                            .child(
                                row()
                                    .items_center()
                                    .gap(4.0)
                                    .child(waiting_pill)
                                    .child(skip_btn),
                            ),
                    );
                }
            }

            // Sub-group B: Staged next-batch items (`project.queued_items`, individually removable).
            if !queued_items.is_empty() {
                if submitted_queued_count > 0 {
                    list = list.child(
                        el().w_full()
                            .py(1.0)
                            .child(hairline(t.separator.alpha(0.6))),
                    );
                    let mut next_hdr = row()
                        .key("queue-pending-header")
                        .w_full()
                        .justify_between()
                        .items_center()
                        .gap(6.0)
                        .child(
                            text(format!("Next Batch ({staged_count})"))
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary),
                        );
                    if let Some((badge_text, badge_col, badge_tip)) = mode_badge {
                        next_hdr = next_hdr.child(tip(
                            el().px(5.0)
                                .py(1.0)
                                .radius(3.0)
                                .fill(badge_col.alpha(0.14))
                                .child(text(badge_text).font(type_::MONO_CAPTION).color(badge_col)),
                            tips,
                            badge_tip,
                        ));
                    }
                    list = list.child(next_hdr);
                }

                for (q_idx, q_item) in queued_items.iter().enumerate() {
                    let remove_id = q_item.id.clone();
                    let display_name = if let Some((v_idx, v_total)) = q_item.variation_index {
                        format!("{} (var {v_idx}/{v_total})", q_item.item.name)
                    } else {
                        q_item.item.name.clone()
                    };
                    let subtitle = q_item.item.queue_summary_subtitle();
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
                                    text(q_item.item.badge())
                                        .font(type_::MONO_CAPTION)
                                        .color(accent),
                                ),
                        )
                        .child(
                            text(display_name)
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

        // ── SECTION 3: COMPLETED ─────────────────────────────────────────────
        if completed_count > 0 {
            if rendered_section {
                list = list.child(el().w_full().py(2.0).child(hairline(t.separator)));
            }

            let completed_section_title = if failed_rows_count == 0 && cancelled_rows_count == 0 {
                format!("COMPLETED ({completed_count})")
            } else if done_ok_count == 0 && cancelled_rows_count == 0 {
                format!("FAILED ({failed_rows_count})")
            } else if done_ok_count == 0 && failed_rows_count == 0 {
                format!("CANCELLED ({cancelled_rows_count})")
            } else {
                let mut parts = Vec::new();
                if done_ok_count > 0 {
                    parts.push(format!("COMPLETED ({done_ok_count})"));
                }
                if failed_rows_count > 0 {
                    parts.push(format!("{failed_rows_count} failed"));
                }
                if cancelled_rows_count > 0 {
                    parts.push(format!("{cancelled_rows_count} cancelled"));
                }
                parts.join(" · ")
            };

            list = list.child(
                row()
                    .key("queue-section-completed")
                    .w_full()
                    .justify_between()
                    .items_center()
                    .gap(6.0)
                    .child(text(completed_section_title).font(type_::SECTION).color(
                        if done_ok_count == 0 && failed_rows_count > 0 {
                            danger_color
                        } else {
                            t.text_secondary
                        },
                    )),
            );

            for (c_idx, done) in completed_rows.into_iter().enumerate() {
                let (badge_label, badge_color, border_color) = match &done.item.state {
                    WorkItemRunState::Completed => ("Done", ok_color, t.card_border.alpha(0.75)),
                    WorkItemRunState::Skipped => {
                        ("Skipped", t.text_secondary, t.card_border.alpha(0.75))
                    }
                    WorkItemRunState::Failed { .. } => {
                        ("Failed", danger_color, danger_color.alpha(0.45))
                    }
                    WorkItemRunState::Cancelled => {
                        ("Cancelled", warn_color, warn_color.alpha(0.40))
                    }
                    _ => ("Done", ok_color, t.card_border.alpha(0.75)),
                };

                let detail_base = match &done.item.state {
                    WorkItemRunState::Failed { message } if !message.is_empty() => message.clone(),
                    _ => {
                        if let Some(ms) = done.item.elapsed_ms {
                            let elapsed = format_elapsed_short(ms);
                            if done.item.subtitle.is_empty() {
                                elapsed
                            } else {
                                format!("{elapsed} · {}", done.item.subtitle)
                            }
                        } else {
                            done.item.subtitle.clone()
                        }
                    }
                };
                let detail_line = if done.show_project_name {
                    if detail_base.is_empty() {
                        done.project_name.clone()
                    } else {
                        format!("{} · {detail_base}", done.project_name)
                    }
                } else {
                    detail_base
                };

                let mut title_row = row()
                    .w_full()
                    .items_center()
                    .gap(5.0)
                    .child(
                        el().px(4.0)
                            .py(1.0)
                            .radius(3.0)
                            .fill(t.control_track)
                            .child(
                                text(done.item.kind_badge.clone())
                                    .font(type_::MONO_CAPTION)
                                    .color(badge_color),
                            ),
                    )
                    .child(
                        text(done.item.name.clone())
                            .grow(1.0)
                            .min_w(0.0)
                            .font(type_::LABEL)
                            .color(
                                if matches!(done.item.state, WorkItemRunState::Failed { .. }) {
                                    danger_color
                                } else {
                                    t.text
                                },
                            )
                            .truncate(),
                    );
                if done.show_project_name {
                    title_row = title_row.child(
                        el().px(4.0)
                            .py(1.0)
                            .radius(3.0)
                            .fill(done.owner_color.alpha(0.14))
                            .child(
                                text(done.owner_badge.clone())
                                    .font(type_::MONO_CAPTION)
                                    .color(done.owner_color),
                            ),
                    );
                }

                let info_col = col().grow(1.0).min_w(0.0).gap(2.0).child(title_row).child(
                    text(detail_line)
                        .w_full()
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary)
                        .truncate(),
                );

                let mut right_actions = row().items_center().gap(4.0);
                if let Some(rep_key) = &done.report_key
                    && let Some(report) = s.work_item_reports.get(rep_key)
                {
                    let id_view = rep_key.clone();
                    let rep_export = report.clone();
                    right_actions = right_actions
                        .child(tip(
                            el().key(format!("queue-error-view-{c_idx}"))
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
                                .child(text("View").font(type_::MONO_CAPTION).color(t.text)),
                            tips,
                            "Open this error report in the Preview pane",
                        ))
                        .child(tip(
                            el().key(format!("queue-error-export-{c_idx}"))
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
                                .child(text("Export...").font(type_::MONO_CAPTION).color(accent)),
                            tips,
                            "Export this error report to a text file",
                        ));
                }
                right_actions = right_actions.child(
                    el().px(5.0)
                        .py(1.0)
                        .radius(3.0)
                        .fill(badge_color.alpha(0.14))
                        .child(
                            text(badge_label)
                                .font(type_::MONO_CAPTION)
                                .color(badge_color),
                        ),
                );

                let is_viewing_report = done.report_key.as_deref().is_some_and(
                    |rk| matches!(&s.preview, PreviewContent::Report(r) if r.work_item_id == rk),
                );
                let mut completed_card = row()
                    .key(format!("queue-completed-item-{c_idx}"))
                    .w_full()
                    .justify_between()
                    .items_center()
                    .gap(8.0)
                    .px(8.0)
                    .py(5.0)
                    .radius(radius::SM)
                    .fill(if is_viewing_report {
                        danger_color.alpha(0.16)
                    } else if matches!(done.item.state, WorkItemRunState::Failed { .. }) {
                        danger_color.alpha(0.08)
                    } else {
                        t.card.alpha(0.60)
                    })
                    .border(1.0, border_color)
                    .child(info_col)
                    .child(right_actions);

                if done.can_preview
                    && let Some(out_path) = done.item.output_path.clone()
                {
                    let tip_msg = format!("Click to preview {out_path}");
                    completed_card = tip(
                        completed_card
                            .cursor(Cursor::Pointer)
                            .hover_fill(t.hover)
                            .on_press(move |s: &mut State| s.spawn_load_preview(out_path.clone())),
                        tips,
                        tip_msg,
                    );
                } else if let Some(rep_key) = done.report_key {
                    completed_card = completed_card.on_secondary_press(
                        move |s: &mut State, pos: PointerPress, _tx: &mut Tx| {
                            s.open_dropdown = None;
                            s.context_menu = Some(ContextMenuState {
                                target: ContextMenuTarget::ErrorReport {
                                    work_item_id: rep_key.clone(),
                                },
                                x: pos.x,
                                y: pos.y,
                            });
                        },
                    );
                }
                list = list.child(completed_card);
            }
        }
    }

    let resource_bar = resource_monitor_bar(s, t, accent);

    let mut pane = col()
        .key("working-queue-bar")
        .grow(1.0 - s.preview_queue_split_frac)
        .w_full()
        .min_h(100.0)
        .fill(t.card.alpha(0.35))
        .child(header)
        .child(hairline(t.separator));

    if queue_folder_open && let Some(handle) = &s.active_project {
        let root_folders = handle.project.outputs_tree.root_folders();
        let active_fid = queue_folder_active.as_ref().map(|(id, _)| id.as_str());
        let is_root = active_fid.is_none();

        let mut opts_col = col()
            .w_full()
            .max_h(136.0)
            .min_h(0.0)
            .scroll(ScrollSpec::default())
            .gap(2.0)
            .child(
                row()
                    .key("queue-output-folder-opt-root")
                    .role("button")
                    .label("Outputs (Root)")
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .w_full()
                    .justify_between()
                    .items_center()
                    .px(8.0)
                    .py(4.0)
                    .radius(4.0)
                    .fill(if is_root {
                        accent.alpha(0.14)
                    } else {
                        t.bg.alpha(0.0)
                    })
                    .hover_fill(t.hover)
                    .on_press(|s: &mut State| s.set_queue_output_folder(None))
                    .child(
                        text("Outputs (Root)")
                            .font(type_::MONO_CAPTION)
                            .color(if is_root { accent } else { t.text }),
                    )
                    .child(
                        text(if is_root { "✓" } else { "" })
                            .font(type_::MONO_CAPTION)
                            .color(accent),
                    ),
            );

        for folder in root_folders {
            let fid = folder.id.clone();
            let is_sel = active_fid == Some(folder.id.as_str());
            opts_col = opts_col.child(
                row()
                    .key(format!("queue-output-folder-opt-{}", folder.id))
                    .role("button")
                    .label(format!("Output folder: {}", folder.name))
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .w_full()
                    .justify_between()
                    .items_center()
                    .gap(6.0)
                    .px(8.0)
                    .py(4.0)
                    .radius(4.0)
                    .fill(if is_sel {
                        accent.alpha(0.14)
                    } else {
                        t.bg.alpha(0.0)
                    })
                    .hover_fill(t.hover)
                    .on_press(move |s: &mut State| s.set_queue_output_folder(Some(fid.clone())))
                    .child(
                        row()
                            .grow(1.0)
                            .min_w(0.0)
                            .items_center()
                            .gap(5.0)
                            .child(icon(&ICON_FOLDER, 12.0).color(if is_sel {
                                accent
                            } else {
                                t.text_secondary
                            }))
                            .child(
                                text(folder.name.clone())
                                    .shrink()
                                    .min_w(0.0)
                                    .font(type_::MONO_CAPTION)
                                    .color(if is_sel { accent } else { t.text })
                                    .truncate(),
                            ),
                    )
                    .child(
                        text(if is_sel { "✓" } else { "" })
                            .font(type_::MONO_CAPTION)
                            .color(accent),
                    ),
            );
        }

        let new_folder_area = if s.queue_new_folder_creating {
            let mut nf = col().w_full().gap(4.0).child(
                row()
                    .w_full()
                    .items_center()
                    .gap(6.0)
                    .child(
                        text_input(&s.queue_new_folder_edit, type_::MONO_CAPTION)
                            .key("queue-output-new-folder-input")
                            .label("New output folder name")
                            .placeholder("New folder name...", t.text_secondary)
                            .single_line()
                            .autofocus()
                            .grow(1.0)
                            .min_w(80.0)
                            .color(t.text)
                            .padding(5.0)
                            .radius(4.0)
                            .fill(t.control_track)
                            .border(1.0, accent)
                            .on_edit(|s: &mut State| &mut s.queue_new_folder_edit)
                            .on_submit(|s: &mut State, _tx: &mut Tx| {
                                s.create_and_select_queue_output_folder();
                            }),
                    )
                    .child(
                        el().key("queue-output-new-folder-create")
                            .role("button")
                            .label("Create output folder")
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .px(8.0)
                            .py(5.0)
                            .radius(4.0)
                            .fill(accent)
                            .hover_fill(accent.mix(Color::WHITE, 0.14))
                            .on_press(|s: &mut State| {
                                s.create_and_select_queue_output_folder();
                            })
                            .child(text("Create").font(type_::MONO_CAPTION).color(t.knob)),
                    )
                    .child(
                        el().key("queue-output-new-folder-cancel")
                            .role("button")
                            .label("Cancel new folder")
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .px(6.0)
                            .py(5.0)
                            .radius(4.0)
                            .fill(t.control_track)
                            .hover_fill(t.hover)
                            .on_press(|s: &mut State| s.cancel_queue_new_folder())
                            .child(
                                text("Cancel")
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text_secondary),
                            ),
                    ),
            );
            if let Some(err) = &s.queue_new_folder_error {
                nf = nf.child(
                    text(err.clone())
                        .font(type_::MONO_CAPTION)
                        .color(danger_color)
                        .wrap(),
                );
            }
            nf
        } else {
            el().key("queue-output-folder-new-btn")
                .role("button")
                .label("Create new output folder")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .w_full()
                .px(8.0)
                .py(4.0)
                .radius(4.0)
                .hover_fill(accent.alpha(0.16))
                .on_press(|s: &mut State, tx: &mut Tx| s.begin_queue_new_folder_tx(tx))
                .child(
                    text("+ New Folder...")
                        .font(type_::MONO_CAPTION)
                        .color(accent),
                )
        };

        let dropdown_panel = col()
            .key("queue-output-folder-dropdown")
            .w_full()
            .px(10.0)
            .py(6.0)
            .gap(4.0)
            .fill(t.card)
            .child(
                row()
                    .w_full()
                    .justify_between()
                    .items_center()
                    .child(
                        text("OUTPUT DESTINATION FOLDER")
                            .font(type_::MONO_CAPTION)
                            .color(t.text_secondary),
                    )
                    .child(
                        el().key("queue-output-folder-close")
                            .role("button")
                            .label("Close output folder selector")
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .px(5.0)
                            .py(1.0)
                            .radius(3.0)
                            .hover_fill(t.hover)
                            .on_press(|s: &mut State| {
                                s.open_dropdown = None;
                                s.cancel_queue_new_folder();
                            })
                            .child(
                                text("Close")
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text_secondary),
                            ),
                    ),
            )
            .child(opts_col)
            .child(hairline(t.separator))
            .child(new_folder_area);

        pane = pane.child(dropdown_panel).child(hairline(t.separator));
    }

    pane.child(list)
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

    let unified_mem = s.hardware.as_ref().is_some_and(|h| h.unified_memory);
    let (ram_frac, ram_str, ram_tip) = if u.ram_total_mb > 0 {
        let used_gb = u.ram_used_mb as f32 / 1024.0;
        let total_gb = u.ram_total_mb as f32 / 1024.0;
        let ram_kind = if unified_mem {
            "Unified RAM"
        } else {
            "System RAM"
        };
        (
            (u.ram_used_mb as f32 / u.ram_total_mb as f32).clamp(0.0, 1.0),
            format!("{used_gb:.1}/{total_gb:.0}G"),
            format!("{ram_kind}: {used_gb:.1} GB used of {total_gb:.1} GB total"),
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
            38.0,
            ram_str,
            76.0,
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
            let (mem_label, mem_tip) = if unified_mem {
                (
                    "GMEM",
                    format!(
                        "Unified GPU memory{local_scope}: {used_gb:.1} GB in use of {total_gb:.0} GB Metal budget"
                    ),
                )
            } else {
                (
                    "VRAM",
                    format!(
                        "GPU VRAM{local_scope}: {used_gb:.1} GB used of {total_gb:.1} GB total"
                    ),
                )
            };
            row_bottom = row_bottom.child(resource_meter_pill(
                "res-vram",
                mem_label,
                38.0,
                format!("{used_gb:.1}/{total_gb:.0}G"),
                76.0,
                (v_used as f32 / v_total as f32).clamp(0.0, 1.0),
                mem_tip,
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
            .role("button")
            .checked(looping)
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
