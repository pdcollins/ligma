//! Reusable Rune UI widget primitives shared across ligma drawers and panels.

use rune::tok::{Theme, motion, radius, type_};
use rune::{Color, Cursor, El, ScrollSpec, TextEdit, Tx, col, el, row, text, text_input};

use crate::{State, workspace::ConfigEditMode};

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
    tooltip: &'static str,
    checked: bool,
    tips: bool,
    t: Theme,
    accent: Color,
    on_press: F,
) -> El
where
    F: Fn(&mut State) + 'static,
{
    tip(
        row()
            .w_full()
            .items_center()
            .justify_between()
            .gap(8.0)
            .py(2.0)
            .child(
                text(label_text)
                    .shrink()
                    .font(type_::LABEL)
                    .color(t.text)
                    .truncate(),
            )
            .child(
                el().key(key)
                    .role("switch")
                    .label(label_text)
                    .checked(checked)
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .size(40.0, 22.0)
                    .radius(11.0)
                    .fill(if checked { accent } else { t.control_off })
                    .hover_fill(if checked {
                        accent.mix(Color::WHITE, 0.12)
                    } else {
                        t.control_off.mix(t.text, 0.12)
                    })
                    .motion(motion::SNAPPY)
                    .on_press(on_press)
                    .child(
                        el().key(knob_key)
                            .size(18.0, 18.0)
                            .radius(9.0)
                            .fill(t.knob)
                            .shadow(1.0, 3.0, t.knob_shadow)
                            .absolute(if checked { 20.0 } else { 2.0 }, 2.0)
                            .motion(motion::SNAPPY),
                    ),
            ),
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
    row()
        .w_full()
        .justify_between()
        .items_center()
        .gap(6.0)
        .child(
            text(title.into())
                .shrink()
                .font(type_::SECTION)
                .color(t.text_secondary)
                .truncate(),
        )
        .child(tip(
            el().key(format!("kb-jump-{kb_id}"))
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
    dropdown_id: &'static str,
    label_text: &'static str,
    tooltip: &'static str,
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
    label: &'static str,
    accent: Color,
    fg: Color,
    on_press: fn(&mut State),
) -> El {
    el().key(key)
        .role("button")
        .label(label)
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
        .on_press(on_press)
        .child(text(label).font(type_::LABEL).color(fg))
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
        .center()
        .fill(t.control_track)
        .hover_fill(t.control_track.mix(t.text, 0.12))
        .press_fill(t.press)
        .border(1.0, t.card_border)
        .hover_border(accent.alpha(0.6))
        .motion(motion::SNAPPY)
        .on_press(on_press)
        .child(text(label).font(type_::LABEL).color(t.text))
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
        .center()
        .fill(t.control_track)
        .hover_fill(t.control_track.mix(t.text, 0.12))
        .press_fill(t.press)
        .border(1.0, t.card_border)
        .hover_border(accent.alpha(0.6))
        .motion(motion::SNAPPY)
        .on_press(on_press)
        .child(text(label).font(type_::LABEL).color(t.text))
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

pub(crate) fn toggle_switch(
    key: &'static str,
    knob_key: &'static str,
    label: &'static str,
    on: bool,
    t: Theme,
    accent: Color,
    on_press: fn(&mut State),
) -> El {
    let knob = el()
        .key(knob_key)
        .size(18.0, 18.0)
        .radius(9.0)
        .fill(t.knob)
        .absolute(if on { 18.0 } else { 2.0 }, 2.0);
    el().key(key)
        .role("switch")
        .label(label)
        .checked(on)
        .focusable(true)
        .cursor(Cursor::Pointer)
        .size(38.0, 22.0)
        .radius(11.0)
        .fill(if on { accent } else { t.control_off })
        .hover_fill(if on {
            accent.mix(Color::WHITE, 0.12)
        } else {
            t.control_off.mix(t.text, 0.12)
        })
        .motion(motion::SNAPPY)
        .on_press(on_press)
        .child(knob)
}
