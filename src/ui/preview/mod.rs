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

mod media;
mod preview_pane;
mod queue_panel;
mod resource_monitor;

use media::media_transport_bar;
use preview_pane::preview_top_pane;
use queue_panel::working_queue_pane;
use resource_monitor::resource_monitor_bar;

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
