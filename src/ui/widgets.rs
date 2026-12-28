//! Reusable Rune UI widget primitives shared across ligma drawers and panels.

use rune::tok::{Theme, motion, radius, type_};
use rune::{
    Color, Cursor, Drag, El, Phase, ScrollSpec, TextEdit, Tx, col, el, row, text, text_input,
};

use crate::{State, workspace::ConfigEditMode};

/// Centralized semantic accent tokens so status/warning/danger styling stays consistent across
/// all panels and modals.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SemanticColors {
    pub accent: Color,
    pub ok: Color,
    pub warn: Color,
    pub danger: Color,
}

pub(crate) fn semantic_colors(dark: bool) -> SemanticColors {
    SemanticColors {
        accent: rune::tok::accent(0, dark),
        danger: rune::tok::accent(2, dark),
        warn: rune::tok::accent(3, dark),
        ok: rune::tok::accent(4, dark),
    }
}

pub(crate) fn tip(el: El, enabled: bool, msg: impl Into<String>) -> El {
    if enabled { el.help(msg) } else { el }
}

pub(crate) fn mode_segmented_toggle(
    key_prefix: &'static str,
    mode: ConfigEditMode,
    tips: bool,
    t: Theme,
    accent: Color,
    on_simple: fn(&mut State),
    on_advanced: fn(&mut State),
) -> El {
    let simple_active = mode == ConfigEditMode::Simple;
    row()
        .key(format!("{key_prefix}-mode-toggle"))
        .padding(2.0)
        .gap(2.0)
        .radius(radius::SM)
        .fill(t.control_track)
        .border(1.0, t.card_border)
        .child(tip(
            el().key(format!("{key_prefix}-mode-simple"))
                .role("button")
                .label("Simple mode")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(8.0)
                .py(2.0)
                .radius(4.0)
                .fill(if simple_active {
                    accent
                } else {
                    t.control_track.alpha(0.02)
                })
                .hover_fill(if simple_active {
                    accent.mix(Color::WHITE, 0.12)
                } else {
                    t.hover
                })
                .on_press(on_simple)
                .child(
                    text("Simple")
                        .font(type_::MONO_CAPTION)
                        .color(if simple_active {
                            t.knob
                        } else {
                            t.text_secondary
                        }),
                ),
            tips,
            "Simple form editor with dropdowns, toggles, and model-relevant fields",
        ))
        .child(tip(
            el().key(format!("{key_prefix}-mode-advanced"))
                .role("button")
                .label("Advanced JSON mode")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(8.0)
                .py(2.0)
                .radius(4.0)
                .fill(if !simple_active {
                    accent
                } else {
                    t.control_track.alpha(0.02)
                })
                .hover_fill(if !simple_active {
                    accent.mix(Color::WHITE, 0.12)
                } else {
                    t.hover
                })
                .on_press(on_advanced)
                .child(
                    text("Advanced")
                        .font(type_::MONO_CAPTION)
                        .color(if !simple_active {
                            t.knob
                        } else {
                            t.text_secondary
                        }),
                ),
            tips,
            "Advanced raw JSON editor exposing every configuration field",
        ))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn simple_field_row(
    key: &'static str,
    label_text: &'static str,
    tooltip: &'static str,
    edit: &TextEdit,
    placeholder: &'static str,
    tips: bool,
    t: Theme,
    on_edit: fn(&mut State) -> &mut TextEdit,
) -> El {
    tip(
        row()
            .w_full()
            .items_center()
            .justify_between()
            .gap(8.0)
            .child(
                text(label_text)
                    .w(108.0)
                    .font(type_::LABEL)
                    .color(t.text_secondary)
                    .truncate(),
            )
            .child(
                text_input(edit, type_::MONO_CAPTION)
                    .key(key)
                    .label(label_text)
                    .placeholder(placeholder, t.text_secondary)
                    .grow(1.0)
                    .min_w(60.0)
                    .px(8.0)
                    .py(5.0)
                    .radius(radius::SM)
                    .clip_rounded(radius::SM)
                    .fill(t.card)
                    .border(1.0, t.card_border)
                    .color(t.text)
                    .on_edit(on_edit),
            ),
        tips,
        tooltip,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn simple_toggle_row<F>(
    key: &'static str,
    knob_key: &'static str,
    label_text: &'static str,
    tooltip: impl Into<String>,
    checked: bool,
    tips: bool,
    t: Theme,
    accent: Color,
    on_press: F,
) -> El
where
    F: Fn(&mut State) + 'static,
{
    simple_toggle_row_enabled(
        key, knob_key, label_text, tooltip, checked, true, tips, t, accent, on_press,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn simple_toggle_row_enabled<F>(
    key: &'static str,
    knob_key: &'static str,
    label_text: &'static str,
    tooltip: impl Into<String>,
    checked: bool,
    enabled: bool,
    tips: bool,
    t: Theme,
    accent: Color,
    on_press: F,
) -> El
where
    F: Fn(&mut State) + 'static,
{
    let effective_checked = enabled && checked;
    let mut sw = el()
        .key(key)
        .role("switch")
        .label(label_text)
        .checked(effective_checked)
        .focusable(enabled)
        .cursor(if enabled {
            Cursor::Pointer
        } else {
            Cursor::Default
        })
        .size(40.0, 22.0)
        .radius(11.0)
        .fill(if effective_checked {
            accent
        } else {
            t.control_off
        })
        .motion(motion::SNAPPY)
        .child(
            el().key(knob_key)
                .size(18.0, 18.0)
                .radius(9.0)
                .fill(t.knob)
                .shadow(1.0, 3.0, t.knob_shadow)
                .absolute(if effective_checked { 20.0 } else { 2.0 }, 2.0)
                .motion(motion::SNAPPY),
        );
    if enabled {
        sw = sw
            .hover_fill(if effective_checked {
                accent.mix(Color::WHITE, 0.12)
            } else {
                t.control_off.mix(t.text, 0.12)
            })
            .on_press(on_press);
    }

    tip(
        row()
            .w_full()
            .items_center()
            .justify_between()
            .gap(8.0)
            .py(2.0)
            .opacity(if enabled { 1.0 } else { 0.45 })
            .aria_disabled(!enabled)
            .child(
                text(label_text)
                    .shrink()
                    .font(type_::LABEL)
                    .color(if enabled { t.text } else { t.text_secondary })
                    .truncate(),
            )
            .child(sw),
        tips,
        tooltip,
    )
}

pub(crate) fn section_header_with_help(
    title: impl Into<String>,
    kb_id: &'static str,
    help_tip: &'static str,
    tips: bool,
    t: Theme,
    accent: Color,
) -> El {
    let title_str: String = title.into();
    let slug: String = title_str
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    row()
        .w_full()
        .justify_between()
        .items_center()
        .gap(6.0)
        .child(
            text(title_str)
                .shrink()
                .font(type_::SECTION)
                .color(t.text_secondary)
                .truncate(),
        )
        .child(tip(
            el().key(format!("kb-jump-{kb_id}-{slug}"))
                .role("button")
                .label(format!("Open Knowledge Base: {kb_id}"))
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(5.0)
                .py(1.0)
                .radius(4.0)
                .fill(t.control_track)
                .hover_fill(accent.alpha(0.22))
                .on_press(move |s: &mut State| s.open_kb_article(kb_id))
                .child(text("?").font(type_::MONO_CAPTION).color(accent)),
            tips,
            help_tip,
        ))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn simple_dropdown<F>(
    dropdown_id: &str,
    label_text: &str,
    tooltip: &str,
    current_label: String,
    options: Vec<(String, String, String)>,
    is_open: bool,
    tips: bool,
    t: Theme,
    accent: Color,
    on_select: F,
) -> El
where
    F: Fn(&mut State, String) + Clone + 'static,
{
    let id_toggle = dropdown_id.to_owned();
    let trigger = tip(
        row()
            .w_full()
            .items_center()
            .justify_between()
            .gap(8.0)
            .child(
                text(label_text)
                    .w(108.0)
                    .font(type_::LABEL)
                    .color(t.text_secondary)
                    .truncate(),
            )
            .child(
                el().key(format!("dd-{dropdown_id}"))
                    .role("button")
                    .label(format!("{label_text}: {current_label}"))
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .grow(1.0)
                    .min_w(60.0)
                    .px(8.0)
                    .py(5.0)
                    .radius(radius::SM)
                    .fill(t.card)
                    .hover_fill(t.hover)
                    .border(1.0, if is_open { accent } else { t.card_border })
                    .on_press(move |s: &mut State| {
                        if s.open_dropdown.as_deref() == Some(id_toggle.as_str()) {
                            s.open_dropdown = None;
                        } else {
                            s.open_dropdown = Some(id_toggle.clone());
                        }
                    })
                    .child(
                        row()
                            .w_full()
                            .justify_between()
                            .items_center()
                            .gap(6.0)
                            .child(
                                text(current_label.clone())
                                    .shrink()
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text)
                                    .truncate(),
                            )
                            .child(
                                text(if is_open { "^" } else { "v" })
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text_secondary),
                            ),
                    ),
            ),
        tips,
        tooltip,
    );

    let mut wrapper = col().w_full().gap(4.0).child(trigger);
    if is_open {
        let mut menu = col()
            .key(format!("dd-menu-{dropdown_id}"))
            .w_full()
            .max_h(180.0)
            .min_h(0.0)
            .scroll(ScrollSpec::default())
            .padding(4.0)
            .gap(2.0)
            .radius(radius::SM)
            .fill(t.card)
            .border(1.0, accent.alpha(0.6));

        for (i, (val, display, opt_tip)) in options.into_iter().enumerate() {
            let selected = display == current_label || val == current_label;
            let cb = on_select.clone();
            let val_clone = val.clone();
            let item_el = el()
                .key(format!("dd-opt-{dropdown_id}-{i}"))
                .role("button")
                .label(display.clone())
                .focusable(true)
                .cursor(Cursor::Pointer)
                .w_full()
                .px(8.0)
                .py(5.0)
                .radius(4.0)
                .fill(if selected {
                    accent.alpha(0.18)
                } else {
                    t.control_track.alpha(0.02)
                })
                .hover_fill(t.hover)
                .on_press(move |s: &mut State| {
                    s.open_dropdown = None;
                    cb(s, val_clone.clone());
                })
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .items_center()
                        .gap(6.0)
                        .child(
                            text(display)
                                .shrink()
                                .font(type_::MONO_CAPTION)
                                .color(if selected { accent } else { t.text })
                                .truncate(),
                        )
                        .child(
                            text(if selected { "*" } else { "" })
                                .font(type_::MONO_CAPTION)
                                .color(accent),
                        ),
                );
            menu = menu.child(if opt_tip.is_empty() {
                item_el
            } else {
                tip(item_el, tips, opt_tip)
            });
        }
        wrapper = wrapper.child(menu);
    }
    wrapper
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn tree_row(
    key: &'static str,
    label: &'static str,
    meta: Option<&'static str>,
    selected: bool,
    indent: f32,
    t: Theme,
    accent: Color,
    on_press: fn(&mut State),
) -> El {
    let mut r = row()
        .key(key)
        .role("button")
        .label(label)
        .focusable(true)
        .cursor(Cursor::Pointer)
        .w_full()
        .justify_between()
        .items_center()
        .gap(6.0)
        .pl(8.0 + indent)
        .pr(8.0)
        .py(5.0)
        .radius(radius::SM)
        .fill(if selected { t.hover } else { t.bg.alpha(0.0) })
        .hover_fill(t.hover)
        .press_fill(t.press)
        .border(1.0, if selected { accent } else { t.bg.alpha(0.0) })
        .on_press(on_press)
        .child(
            text(label)
                .shrink()
                .font(type_::BODY)
                .color(if selected { t.text } else { t.text_secondary })
                .truncate(),
        );
    if let Some(m) = meta {
        r = r.child(text(m).font(type_::MONO_CAPTION).color(t.text_secondary));
    }
    r
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn tree_row_owned(
    key: String,
    label: String,
    meta: Option<String>,
    selected: bool,
    indent: f32,
    t: Theme,
    accent: Color,
    on_press: impl Fn(&mut State) + 'static,
) -> El {
    let mut r = row()
        .key(key)
        .role("button")
        .label(label.clone())
        .focusable(true)
        .cursor(Cursor::Pointer)
        .w_full()
        .justify_between()
        .items_center()
        .gap(6.0)
        .pl(8.0 + indent)
        .pr(8.0)
        .py(4.0)
        .radius(radius::SM)
        .fill(if selected { t.hover } else { t.bg.alpha(0.0) })
        .hover_fill(t.hover)
        .press_fill(t.press)
        .border(1.0, if selected { accent } else { t.bg.alpha(0.0) })
        .on_press(on_press)
        .child(
            text(label)
                .shrink()
                .font(type_::MONO_CAPTION)
                .color(if selected { t.text } else { t.text_secondary })
                .truncate(),
        );
    if let Some(m) = meta {
        r = r.child(text(m).font(type_::MONO_CAPTION).color(t.text_secondary));
    }
    r
}

pub(crate) fn compact_button(
    key: &'static str,
    label: &'static str,
    t: Theme,
    accent: Color,
    on_press: fn(&mut State),
) -> El {
    el().key(key)
        .role("button")
        .label(label)
        .focusable(true)
        .cursor(Cursor::Pointer)
        .px(8.0)
        .py(4.0)
        .radius(radius::SM)
        .center()
        .fill(t.control_track)
        .hover_fill(t.control_track.mix(t.text, 0.12))
        .press_fill(t.press)
        .border(1.0, t.card_border)
        .hover_border(accent.alpha(0.6))
        .motion(motion::SNAPPY)
        .on_press(on_press)
        .child(text(label).font(type_::MONO_CAPTION).color(t.text))
}

pub(crate) fn field_input(
    key: &'static str,
    edit: &TextEdit,
    placeholder: &'static str,
    t: Theme,
) -> El {
    text_input(edit, type_::BODY)
        .key(key)
        .label(placeholder)
        .single_line()
        .placeholder(placeholder, t.text_secondary)
        .w_full()
        .px(8.0)
        .py(6.0)
        .radius(radius::SM)
        .fill(t.card)
        .border(1.0, t.card_border)
        .color(t.text)
}

pub(crate) fn primary_button(
    key: &'static str,
    label: impl Into<String>,
    accent: Color,
    fg: Color,
    on_press: fn(&mut State),
) -> El {
    let label = label.into();
    el().key(key)
        .role("button")
        .label(label.clone())
        .focusable(true)
        .cursor(Cursor::Pointer)
        .px(12.0)
        .py(6.0)
        .radius(radius::SM)
        .clip_rounded(radius::SM)
        .center()
        .fill(accent)
        .hover_fill(accent.mix(Color::WHITE, 0.14))
        .press_fill(accent.mix(Color::BLACK, 0.14))
        .motion(motion::SNAPPY)
        .on_press(on_press)
        .child(text(label).shrink().font(type_::LABEL).color(fg).truncate())
}

pub(crate) fn secondary_button(
    key: &'static str,
    label: &'static str,
    t: Theme,
    accent: Color,
    on_press: fn(&mut State),
) -> El {
    el().key(key)
        .role("button")
        .label(label)
        .focusable(true)
        .cursor(Cursor::Pointer)
        .px(10.0)
        .py(6.0)
        .radius(radius::SM)
        .clip_rounded(radius::SM)
        .center()
        .fill(t.control_track)
        .hover_fill(t.control_track.mix(t.text, 0.12))
        .press_fill(t.press)
        .border(1.0, t.card_border)
        .hover_border(accent.alpha(0.6))
        .motion(motion::SNAPPY)
        .on_press(on_press)
        .child(
            text(label)
                .shrink()
                .font(type_::LABEL)
                .color(t.text)
                .truncate(),
        )
}

pub(crate) fn secondary_button_tx(
    key: &'static str,
    label: &'static str,
    t: Theme,
    accent: Color,
    on_press: impl Fn(&mut State, &mut Tx) + 'static,
) -> El {
    el().key(key)
        .role("button")
        .label(label)
        .focusable(true)
        .cursor(Cursor::Pointer)
        .px(10.0)
        .py(6.0)
        .radius(radius::SM)
        .clip_rounded(radius::SM)
        .center()
        .fill(t.control_track)
        .hover_fill(t.control_track.mix(t.text, 0.12))
        .press_fill(t.press)
        .border(1.0, t.card_border)
        .hover_border(accent.alpha(0.6))
        .motion(motion::SNAPPY)
        .on_press(on_press)
        .child(
            text(label)
                .shrink()
                .font(type_::LABEL)
                .color(t.text)
                .truncate(),
        )
}

pub(crate) fn panel_header(title: &'static str, t: Theme) -> El {
    panel_header_with_meta(title, None, t)
}

pub(crate) fn panel_header_with_meta(title: &'static str, meta: Option<String>, t: Theme) -> El {
    let mut r = row()
        .w_full()
        .h(32.0)
        .px(12.0)
        .justify_between()
        .items_center()
        .gap(8.0)
        .child(text(title).font(type_::SECTION).color(t.text_secondary));
    if let Some(m) = meta {
        r = r.child(
            text(m)
                .key(format!("panel-meta-{}", title.to_ascii_lowercase()))
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary),
        );
    }
    r
}

pub(crate) fn vertical_divider(color: Color) -> El {
    el().w(1.0).h_full().fill(color)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn simple_slider_row<FSet, FDef>(
    key: &str,
    label: &str,
    help: &str,
    value: f32,
    min: f32,
    max: f32,
    step: f32,
    is_int: bool,
    use_default: bool,
    out_of_range_override: bool,
    default_label: String,
    tips: bool,
    t: Theme,
    accent: Color,
    on_change: FSet,
    on_toggle_default: Option<FDef>,
) -> El
where
    FSet: Fn(&mut State, f32) + Clone + 'static,
    FDef: Fn(&mut State) + 'static,
{
    let track_w = 104.0f32;
    let span = (max - min).max(0.0001);
    let clamped = value.clamp(min, max);
    let frac = ((clamped - min) / span).clamp(0.0, 1.0);
    // Keep sliders unlocked even when currently at the model default so users can drag
    // directly at any time; only lock if Advanced mode set an out-of-range value (#3).
    let disabled = out_of_range_override;

    let display_val = if use_default {
        format!("{default_label} (def)")
    } else if is_int {
        format!("{}", value.round() as i64)
    } else if step < 0.099 {
        format!("{:.2}", (value * 100.0).round() / 100.0)
    } else {
        format!("{:.1}", (value * 10.0).round() / 10.0)
    };

    let effective_tip = if out_of_range_override {
        format!(
            "Disabled because this value ({display_val}) was overridden outside Simple mode's range ({min}–{max}) in Advanced mode. Click Use Default to reset and re-enable."
        )
    } else if use_default {
        format!(
            "At model default ({default_label}). Drag the slider or click −/+ to customize, or click Use Default anytime to reset. {help}"
        )
    } else {
        help.to_owned()
    };

    let snap_val = move |raw: f32| -> f32 {
        let c = raw.clamp(min, max);
        let stepped = min + ((c - min) / step).round() * step;
        if is_int {
            stepped.round().clamp(min, max)
        } else if step < 0.099 {
            (stepped * 100.0).round() / 100.0
        } else {
            (stepped * 10.0).round() / 10.0
        }
    };

    let on_drag_cb = on_change.clone();
    let on_dec_cb = on_change.clone();
    let on_inc_cb = on_change;

    let mut track = el()
        .key(format!("{key}-track"))
        .role("slider")
        .label(label)
        .a11y_value(display_val.clone())
        .w(track_w)
        .h(20.0)
        .items_center()
        .cursor(if disabled {
            Cursor::Default
        } else {
            Cursor::Pointer
        })
        .opacity(if disabled { 0.40 } else { 1.0 })
        .child(
            el().w(track_w)
                .h(5.0)
                .radius(2.5)
                .fill(t.control_track)
                .child(
                    el().w((track_w * frac).max(0.0))
                        .h(5.0)
                        .radius(2.5)
                        .fill(if disabled { t.text_secondary } else { accent }),
                ),
        )
        .child(
            el().key(format!("{key}-thumb"))
                .size(14.0, 14.0)
                .radius(7.0)
                .fill(if disabled { t.control_off } else { t.knob })
                .border(1.5, if disabled { t.card_border } else { accent })
                .absolute((frac * (track_w - 14.0)).clamp(0.0, track_w - 14.0), 3.0),
        );

    if !disabled {
        track =
            track.on_drag(
                move |s: &mut State, drag: &mut Drag, _tx: &mut Tx| match drag.phase {
                    Phase::Down => drag.data = frac,
                    Phase::Move | Phase::Up => {
                        let next_frac = (drag.data + drag.dx / track_w).clamp(0.0, 1.0);
                        let next_val = snap_val(min + next_frac * span);
                        on_drag_cb(s, next_val);
                    }
                },
            );
    }

    let mut dec_btn = el()
        .key(format!("{key}-dec"))
        .role("button")
        .label(format!("Decrease {label}"))
        .focusable(!disabled)
        .cursor(if disabled {
            Cursor::Default
        } else {
            Cursor::Pointer
        })
        .size(20.0, 20.0)
        .radius(4.0)
        .center()
        .fill(t.control_track)
        .opacity(if disabled { 0.35 } else { 1.0 })
        .child(text("-").font(type_::MONO_CAPTION).color(t.text));
    if !disabled {
        let next_dec = snap_val(clamped - step);
        dec_btn = dec_btn
            .hover_fill(t.hover)
            .on_press(move |s: &mut State| on_dec_cb(s, next_dec));
    }

    let mut inc_btn = el()
        .key(format!("{key}-inc"))
        .role("button")
        .label(format!("Increase {label}"))
        .focusable(!disabled)
        .cursor(if disabled {
            Cursor::Default
        } else {
            Cursor::Pointer
        })
        .size(20.0, 20.0)
        .radius(4.0)
        .center()
        .fill(t.control_track)
        .opacity(if disabled { 0.35 } else { 1.0 })
        .child(text("+").font(type_::MONO_CAPTION).color(t.text));
    if !disabled {
        let next_inc = snap_val(clamped + step);
        inc_btn = inc_btn
            .hover_fill(t.hover)
            .on_press(move |s: &mut State| on_inc_cb(s, next_inc));
    }

    let mut right_row = row()
        .shrink()
        .flex_wrap()
        .min_w(0.0)
        .max_w_full()
        .items_center()
        .gap(6.0)
        .child(dec_btn)
        .child(track)
        .child(inc_btn)
        .child(
            el().min_w(48.0).child(
                text(display_val)
                    .key(format!("{key}-val"))
                    .font(type_::MONO_CAPTION)
                    .color(if disabled { t.text_secondary } else { t.text }),
            ),
        );

    if let Some(toggle_cb) = on_toggle_default {
        right_row = right_row.child(
            el().key(format!("{key}-default"))
                .role("checkbox")
                .checked(use_default)
                .label(format!("Use default {label}"))
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(6.0)
                .py(2.0)
                .radius(4.0)
                .fill(if use_default {
                    accent.alpha(0.22)
                } else {
                    t.control_track
                })
                .hover_fill(t.hover)
                .border(
                    1.0,
                    if use_default {
                        accent.alpha(0.55)
                    } else {
                        t.card_border
                    },
                )
                .on_press(toggle_cb)
                .child(
                    text("Use Default")
                        .font(type_::MONO_CAPTION)
                        .color(if use_default {
                            accent
                        } else {
                            t.text_secondary
                        }),
                ),
        );
    }

    tip(
        row()
            .key(key)
            .w_full()
            .flex_wrap()
            .justify_between()
            .items_center()
            .gap(8.0)
            .child(
                text(label)
                    .w(120.0)
                    .font(type_::LABEL)
                    .color(if out_of_range_override {
                        t.text_secondary
                    } else {
                        t.text
                    }),
            )
            .child(right_row),
        tips,
        effective_tip,
    )
}

/// Shared labeled wrapping pill-selector row used across LoRA Training & Character Studio forms.
pub(crate) fn pill_row(
    label: &'static str,
    label_w: f32,
    tooltip: &'static str,
    pills: Vec<El>,
    tips: bool,
    t: Theme,
) -> El {
    let mut strip = row()
        .shrink()
        .min_w(0.0)
        .max_w_full()
        .items_center()
        .flex_wrap()
        .gap(5.0);
    for p in pills {
        strip = strip.child(p);
    }
    tip(
        row()
            .w_full()
            .flex_wrap()
            .justify_between()
            .items_center()
            .gap(8.0)
            .child(
                text(label)
                    .w(label_w)
                    .font(type_::LABEL)
                    .color(t.text_secondary)
                    .truncate(),
            )
            .child(strip),
        tips,
        tooltip,
    )
}

/// Shared selectable radio pill control for compact form option strips.
#[allow(clippy::too_many_arguments)]
pub(crate) fn radio_pill(
    key: String,
    label: String,
    tooltip: String,
    active: bool,
    tips: bool,
    t: Theme,
    accent: Color,
    on_press: impl Fn(&mut State) + 'static,
) -> El {
    tip(
        el().key(key)
            .role("radio")
            .checked(active)
            .label(label.clone())
            .focusable(true)
            .cursor(Cursor::Pointer)
            .px(8.0)
            .py(3.0)
            .radius(4.0)
            .fill(if active { accent } else { t.control_track })
            .hover_fill(if active {
                accent.mix(Color::WHITE, 0.10)
            } else {
                t.hover
            })
            .on_press(on_press)
            .child(text(label).font(type_::MONO_CAPTION).color(if active {
                t.knob
            } else {
                t.text
            })),
        tips,
        tooltip,
    )
}

/// Compact monospace badge chip with translucent background tint.
pub(crate) fn status_badge(label: impl Into<String>, fg: Color, bg: Color) -> El {
    el().px(5.0)
        .py(1.0)
        .radius(3.0)
        .fill(bg)
        .child(text(label.into()).font(type_::MONO_CAPTION).color(fg))
}

/// Compact enabled/disabled primary action button shared across Studio forms.
pub(crate) fn compact_primary_btn(
    key: &'static str,
    label: impl Into<String>,
    enabled: bool,
    t: Theme,
    accent: Color,
    on_press: impl Fn(&mut State) + 'static,
) -> El {
    let label = label.into();
    let base = el()
        .key(key)
        .role("button")
        .label(label.clone())
        .focusable(enabled)
        .aria_disabled(!enabled)
        .px(10.0)
        .py(5.0)
        .radius(radius::SM)
        .fill(if enabled { accent } else { t.control_track })
        .opacity(if enabled { 1.0 } else { 0.45 })
        .child(text(label).font(type_::LABEL).color(if enabled {
            t.knob
        } else {
            t.text_secondary
        }));
    if enabled {
        base.cursor(Cursor::Pointer)
            .hover_fill(accent.mix(Color::WHITE, 0.12))
            .on_press(on_press)
    } else {
        base
    }
}

/// Compact enabled/disabled secondary action button shared across Studio forms.
pub(crate) fn compact_secondary_btn(
    key: &'static str,
    label: impl Into<String>,
    enabled: bool,
    t: Theme,
    on_press: impl Fn(&mut State) + 'static,
) -> El {
    let label = label.into();
    let base = el()
        .key(key)
        .role("button")
        .label(label.clone())
        .focusable(enabled)
        .aria_disabled(!enabled)
        .px(9.0)
        .py(5.0)
        .radius(radius::SM)
        .fill(t.control_track)
        .border(1.0, t.card_border)
        .opacity(if enabled { 1.0 } else { 0.45 })
        .child(text(label).font(type_::LABEL).color(if enabled {
            t.text
        } else {
            t.text_secondary
        }));
    if enabled {
        base.cursor(Cursor::Pointer)
            .hover_fill(t.hover)
            .on_press(on_press)
    } else {
        base
    }
}
