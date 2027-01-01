use super::*;

pub(super) fn preview_top_pane(s: &State, t: Theme, accent: Color) -> El {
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
                    if !sum.secondary_triggers.is_empty() {
                        meta_box = add_meta_row(
                            meta_box,
                            "Concept Triggers",
                            sum.secondary_triggers.join(", "),
                            true,
                        );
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
