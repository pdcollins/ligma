use super::*;

fn format_media_time(seconds: f64) -> String {
    if !seconds.is_finite() || seconds < 0.0 {
        return "--:--".to_owned();
    }
    let total = seconds.round() as u64;
    let mins = total / 60;
    let secs = total % 60;
    format!("{mins}:{secs:02}")
}

pub(super) fn media_transport_bar(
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
