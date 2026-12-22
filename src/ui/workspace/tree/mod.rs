//! Project file tree, work items tree, drag-and-drop, and inline context actions.

mod assets_outputs;
mod folders;
mod work_items;

use rune::tok::{Theme, radius, type_};
use rune::{Color, Cursor, El, KeyEvent, ScrollSpec, Tx, col, el, icon, row, text, text_input};

use crate::State;
use crate::hf::cache;
use crate::icons::ICON_FOLDER;
use crate::ui::widgets::{tip, tree_row, tree_row_owned};
use crate::workspace::{TreeNavNode, TreeSelection};

pub(super) struct InlineRenameKeys {
    pub row_key: String,
    pub input_key: String,
    pub ok_key: String,
    pub cancel_key: String,
}

pub(super) struct InlineRenameLabels {
    pub input_label: &'static str,
    pub ok_label: &'static str,
    pub ok_tooltip: &'static str,
}

pub(super) enum InlineRenameStyle {
    Embedded,
    CardRow {
        indent: f32,
        mono: bool,
        leading_folder_icon: bool,
    },
}

/// Shared inline rename bar used across WorkItem, WorkItemOutput, Folder, Asset, and Output rows.
#[allow(clippy::too_many_arguments)]
pub(super) fn inline_rename_row<M, C, K>(
    s: &State,
    keys: InlineRenameKeys,
    labels: InlineRenameLabels,
    style: InlineRenameStyle,
    tips: bool,
    t: Theme,
    accent: Color,
    is_still_target: M,
    on_commit: C,
    on_cancel: K,
) -> El
where
    M: Fn(&State) -> bool + 'static,
    C: Fn(&mut State) + Clone + 'static,
    K: Fn(&mut State) + Clone + 'static,
{
    let on_cancel_blur = on_cancel.clone();
    let on_commit_submit = on_commit.clone();
    let (container, input_font, input_min_w, input_border) = match style {
        InlineRenameStyle::Embedded => (
            row()
                .key(keys.row_key)
                .grow(1.0)
                .min_w(0.0)
                .items_center()
                .gap(4.0),
            type_::LABEL,
            40.0,
            accent,
        ),
        InlineRenameStyle::CardRow {
            indent,
            mono,
            leading_folder_icon,
        } => {
            let mut r = row()
                .key(keys.row_key)
                .w_full()
                .items_center()
                .gap(4.0)
                .pl(indent)
                .pr(4.0)
                .py(3.0)
                .radius(radius::SM)
                .fill(t.card)
                .border(1.0, accent);
            if leading_folder_icon {
                r = r.child(icon(&ICON_FOLDER, 13.0).color(accent));
            }
            (
                r,
                if mono {
                    type_::MONO_CAPTION
                } else {
                    type_::LABEL
                },
                60.0,
                t.card_border,
            )
        }
    };

    container
        .preserve_focus_on_press(true)
        .on_focus_within_change(move |s: &mut State, within: bool, _tx: &mut Tx| {
            if !within && is_still_target(s) {
                on_cancel_blur(s);
            }
        })
        .child(
            text_input(&s.rename_edit, input_font)
                .key(keys.input_key)
                .label(labels.input_label)
                .single_line()
                .autofocus()
                .grow(1.0)
                .min_w(input_min_w)
                .px(6.0)
                .py(2.0)
                .radius(4.0)
                .fill(t.bg)
                .border(1.0, input_border)
                .color(t.text)
                .on_edit(|s: &mut State| &mut s.rename_edit)
                .on_input_key(|s: &mut State, ev: &KeyEvent, tx: &mut Tx| {
                    s.handle_rename_input_key(ev, tx)
                })
                .on_submit(move |s: &mut State, _tx: &mut Tx| on_commit_submit(s)),
        )
        .child(tip(
            el().key(keys.ok_key)
                .role("button")
                .label(labels.ok_label)
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(5.0)
                .py(2.0)
                .radius(4.0)
                .fill(accent)
                .on_press(on_commit)
                .child(text("OK").font(type_::MONO_CAPTION).color(t.knob)),
            tips,
            labels.ok_tooltip,
        ))
        .child(tip(
            el().key(keys.cancel_key)
                .role("button")
                .label("Cancel rename")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(5.0)
                .py(2.0)
                .radius(4.0)
                .fill(t.control_track)
                .on_press(on_cancel)
                .child(text("x").font(type_::MONO_CAPTION).color(t.text_secondary)),
            tips,
            "Cancel rename (Esc)",
        ))
}

pub(super) fn workspace_tree_view(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let mut tree = col()
        .key("workspace-tree")
        .grow(s.workspace_editor_split_frac)
        .w_full()
        .min_h(110.0)
        .scroll(ScrollSpec::default())
        .scroll_margin(16.0)
        .on_key(|s: &mut State, ev: &KeyEvent, tx: &mut Tx| s.handle_workspace_tree_key(ev, tx))
        .padding(12.0)
        .gap(8.0);

    let Some(handle) = &s.active_project else {
        return tree.child(
            col()
                .w_full()
                .padding(14.0)
                .gap(6.0)
                .radius(radius::MD)
                .fill(t.card)
                .border(1.0, t.card_border)
                .child(text("No project open").font(type_::LABEL).color(t.text))
                .child(
                    text("Open or create a project from the Projects menu to manage work items, prompts, and System Config.")
                        .font(type_::BODY)
                        .color(t.text_secondary)
                        .wrap(),
                ),
        );
    };

    let sys_selected =
        s.is_tree_leaf_selected(&TreeNavNode::SystemConfig, &TreeSelection::SystemConfig);
    let sys_card = col()
        .key("section-system-config")
        .w_full()
        .padding(8.0)
        .gap(4.0)
        .radius(radius::MD)
        .fill(t.card.alpha(0.45))
        .border(1.0, t.card_border)
        .child(tip(
            tree_row(
                "tree-system-config",
                "System Config",
                None,
                sys_selected,
                0.0,
                t,
                accent,
                |s: &mut State| s.select_tree_node(TreeSelection::SystemConfig),
            ),
            tips,
            "Project-level hardware, Python runtime, VRAM offload, and Local LLM (llama-server) settings",
        ));
    tree = tree.child(sys_card);

    tree = tree.child(work_items::render_work_items_section(
        s, handle, tips, t, accent,
    ));

    if !s.project_files.prompts.is_empty() {
        tree = tree.child(
            row()
                .w_full()
                .justify_between()
                .items_center()
                .child(
                    text(format!("PROMPTS ({})", s.project_files.prompts.len()))
                        .font(type_::SECTION)
                        .color(t.text_secondary),
                )
                .child(
                    text(cache::format_bytes(s.project_files.prompts_bytes))
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary),
                ),
        );
        for (idx, rel) in s.project_files.prompts.iter().enumerate() {
            let rel_clone = rel.clone();
            tree = tree.child(tip(
                tree_row_owned(
                    format!("tree-prompt-file-{idx}"),
                    rel.clone(),
                    None,
                    s.is_tree_leaf_selected(
                        &TreeNavNode::PromptFile(rel.clone()),
                        &TreeSelection::PromptFile(rel.clone()),
                    ),
                    8.0,
                    t,
                    accent,
                    move |s: &mut State| {
                        s.select_tree_node(TreeSelection::PromptFile(rel_clone.clone()))
                    },
                ),
                tips,
                "Open and edit this prompt file from the project's prompts/ folder",
            ));
        }
    }

    tree = tree.child(assets_outputs::render_assets_section(
        s, handle, tips, t, accent,
    ));
    tree = tree.child(assets_outputs::render_outputs_section(
        s, handle, tips, t, accent,
    ));

    tree
}
