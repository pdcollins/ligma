//! Modal dialogs and right-click context menu overlays.

mod confirm;
mod context_menu;
mod tour;
mod workflows;

pub(crate) use confirm::{
    attach_character_shot_modal, clear_outputs_confirm_modal, delete_asset_confirm_modal,
    delete_folder_confirm_modal, delete_multi_confirm_modal, delete_output_confirm_modal,
    delete_project_confirm_modal, delete_unlinked_outputs_confirm_modal,
    delete_work_item_confirm_modal, hf_delete_confirm_modal, hf_delete_variant_confirm_modal,
    model_change_confirm_modal, restore_output_modal, rewrite_character_shots_confirm_modal,
};
pub(crate) use context_menu::context_menu_overlay;
pub(crate) use tour::welcome_tour_modal;
pub(crate) use workflows::{generate_variations_modal, new_project_modal, preflight_warning_modal};

use rune::tok::{Theme, motion, radius, type_};
use rune::{Color, Cursor, El, col, el, hairline, row, text};

use crate::State;
use crate::ui::widgets::primary_button;

/// Full-viewport dimmed backdrop that centers a modal dialog card.
pub(super) fn modal_backdrop(key: &'static str, dialog: El) -> El {
    el().key(key)
        .absolute(0.0, 0.0)
        .w_full()
        .h_full()
        .center()
        .fill(Color::srgba_u8(0, 0, 0, 145))
        .child(dialog)
}

/// Standard modal dialog card surface with responsive width clamping and elevation shadow.
pub(super) fn modal_card(key: &'static str, max_w: f32, border_color: Color, t: Theme) -> El {
    col()
        .key(key)
        .w_full()
        .max_w(max_w)
        .padding(18.0)
        .gap(12.0)
        .radius(radius::LG)
        .fill(t.card)
        .border(1.0, border_color)
        .shadow(10.0, 28.0, t.shadow)
}

/// Accessible checkbox row used in confirmation and restore modals.
pub(super) fn modal_checkbox_row<F>(
    key: &'static str,
    checked: bool,
    label_text: &'static str,
    t: Theme,
    accent: Color,
    on_toggle: F,
) -> El
where
    F: Fn(&mut State) + 'static,
{
    row()
        .key(key)
        .role("checkbox")
        .checked(checked)
        .focusable(true)
        .label(label_text)
        .items_center()
        .gap(8.0)
        .cursor(Cursor::Pointer)
        .on_press(on_toggle)
        .child(
            el().size(16.0, 16.0)
                .radius(4.0)
                .center()
                .fill(if checked { accent } else { t.control_off })
                .border(1.0, t.card_border)
                .child(
                    text(if checked { "✓" } else { "" })
                        .font(type_::MONO_CAPTION)
                        .color(Color::WHITE),
                ),
        )
        .child(
            text(label_text)
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary),
        )
}

/// Standard modal footer displaying `"Esc to cancel"` opposite right-aligned action buttons.
pub(super) fn modal_footer_with_esc(right_actions: El, t: Theme) -> El {
    row()
        .w_full()
        .flex_wrap()
        .gap(8.0)
        .justify_between()
        .items_center()
        .child(
            text("Esc to cancel")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary),
        )
        .child(right_actions)
}

/// Consistent destructive confirmation action button.
pub(super) fn danger_button<F>(
    key: &'static str,
    label_text: impl Into<String>,
    a11y_label: &'static str,
    danger: Color,
    fg: Color,
    on_press: F,
) -> El
where
    F: Fn(&mut State) + 'static,
{
    el().key(key)
        .role("button")
        .label(a11y_label)
        .focusable(true)
        .cursor(Cursor::Pointer)
        .px(12.0)
        .py(6.0)
        .radius(radius::SM)
        .center()
        .fill(danger)
        .hover_fill(danger.mix(Color::WHITE, 0.14))
        .press_fill(danger.mix(Color::BLACK, 0.14))
        .motion(motion::SNAPPY)
        .on_press(on_press)
        .child(text(label_text.into()).font(type_::LABEL).color(fg))
}

pub(crate) fn notice_modal(title: &str, message: &str, t: Theme, accent: Color) -> El {
    let dialog = modal_card("notice-modal", 420.0, t.card_border, t)
        .child(text(title).font(type_::TITLE).color(t.text))
        .child(
            text(message)
                .font(type_::BODY)
                .color(t.text_secondary)
                .wrap(),
        )
        .child(hairline(t.separator))
        .child(modal_footer_with_esc(
            row().child(primary_button(
                "notice-ok",
                "OK",
                accent,
                Color::WHITE,
                |s: &mut State| {
                    s.notice_modal = None;
                },
            )),
            t,
        ));

    modal_backdrop("notice-modal-backdrop", dialog)
}
