//! Workspace panel: toolbar, unified Working Queue bar, split project tree,
//! Simple/Advanced System Config & Tuning forms, and multi-line text editor.

mod audio_form;
mod character_form;
mod concat_form;
mod editor;
mod lora_train_form;
mod post_process_form;
mod story_form;
mod system_form;
mod tree;
mod tuning_form;

use rune::tok::Theme;
use rune::{Color, Cursor, Drag, El, Phase, Tx, col, el, hairline};

use crate::hf::cache;
use crate::ui::widgets::panel_header_with_meta;
use crate::{MAX_SPLIT_FRAC, MIN_SPLIT_FRAC, State};
use editor::workspace_editor_view;
use tree::workspace_tree_view;

pub(crate) fn workspace_panel_view(s: &State, t: Theme, accent: Color) -> El {
    let tree_pane = workspace_tree_view(s, t, accent);
    let editor_pane = workspace_editor_view(s, t, accent);

    let workspace_size_label = s
        .active_project
        .as_ref()
        .filter(|_| s.project_files.project_total_bytes > 0)
        .map(|_| cache::format_bytes(s.project_files.project_total_bytes));

    col()
        .key("workspace-panel")
        .grow(s.workspace_split_frac)
        .h_full()
        .min_w(160.0)
        .min_h(0.0)
        .fill(t.bg)
        .on_layout_tx(|s: &mut State, rect: [f32; 4], tx: &mut Tx| {
            tx.live_only();
            if rect[3] > 1.0 {
                s.workspace_panel_h = rect[3];
            }
        })
        .child(panel_header_with_meta("Workspace", workspace_size_label, t))
        .child(hairline(t.separator))
        .child(
            col()
                .key("workspace-vertical-split")
                .grow(1.0)
                .w_full()
                .min_h(0.0)
                .child(tree_pane)
                .child(workspace_horizontal_handle(t, accent))
                .child(editor_pane),
        )
}

fn workspace_horizontal_handle(t: Theme, accent: Color) -> El {
    el().key("workspace-horizontal-handle")
        .label("Resize project tree and text editor")
        .w_full()
        .h(5.0)
        .center()
        .cursor(Cursor::ResizeRow)
        .fill(t.bg.alpha(0.0))
        .hover_fill(accent.alpha(0.28))
        .press_fill(accent.alpha(0.45))
        .on_drag(
            |s: &mut State, drag: &mut Drag, _tx: &mut Tx| match drag.phase {
                Phase::Down => drag.data = s.workspace_editor_split_frac,
                Phase::Move | Phase::Up => {
                    let denom = (s.workspace_panel_h - 68.0).max(200.0);
                    s.workspace_editor_split_frac =
                        (drag.data + drag.dy / denom).clamp(MIN_SPLIT_FRAC, MAX_SPLIT_FRAC);
                }
            },
        )
        .child(hairline(t.separator))
}
