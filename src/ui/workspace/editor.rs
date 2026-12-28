//! Workspace editor pane routing Simple forms, prompt/JSON editors, and read-only previews.

use rune::tok::{self, Theme, radius, type_};
use rune::{Color, Cursor, El, ScrollSpec, col, el, hairline, row, text, text_input};

use crate::State;
use crate::ui::widgets::{mode_segmented_toggle, primary_button, tip};
use crate::workspace::{ConfigEditMode, TreeSelection};

use super::audio_form::simple_audio_tuning_view;
use super::system_form::simple_system_config_view;
use super::tuning_form::simple_tuning_view;

pub(super) fn workspace_editor_view(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let title = s
        .tree_selection
        .title(s.active_project.as_ref().map(|h| &h.project));
    let can_edit = !matches!(
        s.tree_selection,
        TreeSelection::None | TreeSelection::AssetFile(_) | TreeSelection::OutputFile(_)
    );
    let show_mode_toggle = s.tree_selection.supports_simple_mode() && s.active_project.is_some();

    let mut header = row()
        .key("editor-header")
        .w_full()
        .px(12.0)
        .py(6.0)
        .justify_between()
        .items_center()
        .gap(8.0)
        .child(
            text(title)
                .key("editor-title")
                .grow(1.0)
                .min_w(0.0)
                .font(type_::SECTION)
                .color(t.text_secondary)
                .truncate(),
        );
    if show_mode_toggle {
        header = header.child(mode_segmented_toggle(
            "editor",
            s.editor_config_mode,
            tips,
            t,
            accent,
            |s| s.set_editor_config_mode(ConfigEditMode::Simple),
            |s| s.set_editor_config_mode(ConfigEditMode::Advanced),
        ));
    }
    let is_advanced_json = show_mode_toggle && s.editor_config_mode == ConfigEditMode::Advanced;
    let is_readonly_expanded = matches!(
        s.tree_selection,
        TreeSelection::WorkItemExpandedPrompt(_)
            | TreeSelection::WorkItemExpandedNegativePrompt(_)
            | TreeSelection::WorkItemAudioExpandedPrompt(_)
            | TreeSelection::WorkItemAudioExpandedNegativePrompt(_)
    );
    let gpu_busy = s.is_gpu_busy();
    let vision_ready = s.active_project.as_ref().is_some_and(|h| {
        h.project.system.vision_llm.enabled
            && !h.project.system.vision_llm.model_id.trim().is_empty()
    });
    let text_llm_ready = s.active_project.as_ref().is_some_and(|h| {
        h.project.system.local_llm.enabled && !h.project.system.local_llm.model_id.trim().is_empty()
    });

    if let TreeSelection::WorkItemInput {
        work_item_id,
        input_idx,
    } = &s.tree_selection
    {
        let wi_gen = work_item_id.clone();
        let idx_gen = *input_idx;
        let can_gen = vision_ready && !gpu_busy;
        let gen_tip = if gpu_busy {
            "Disabled while another GPU task is running. Wait for it to finish or cancel it first."
        } else if !vision_ready {
            "Configure and enable Vision LLM (Image-to-Text) in System Config to generate reference descriptions."
        } else {
            "Analyze this reference image with the Vision LLM and populate the reference description (replaces existing text)"
        };
        let mut gen_btn = el()
            .key("editor-vision-generate-btn")
            .role("button")
            .label("Generate reference description")
            .focusable(can_gen)
            .cursor(if can_gen {
                Cursor::Pointer
            } else {
                Cursor::Default
            })
            .px(8.0)
            .py(3.0)
            .radius(4.0)
            .fill(if can_gen { accent } else { t.control_track })
            .opacity(if can_gen { 1.0 } else { 0.45 })
            .child(
                text("Generate")
                    .font(type_::MONO_CAPTION)
                    .color(if can_gen { t.knob } else { t.text_secondary }),
            );
        if can_gen {
            gen_btn = gen_btn.hover_fill(accent.mix(Color::WHITE, 0.14)).on_press(
                move |s: &mut State| {
                    s.spawn_describe_reference(wi_gen.clone(), idx_gen);
                },
            );
        }
        header = header.child(tip(gen_btn, tips, gen_tip));
    } else if let TreeSelection::WorkItemPrompt(wi_id)
    | TreeSelection::WorkItemNegative(wi_id)
    | TreeSelection::WorkItemExpandedPrompt(wi_id)
    | TreeSelection::WorkItemExpandedNegativePrompt(wi_id) = &s.tree_selection
    {
        let wi_exp = wi_id.clone();
        let can_exp = text_llm_ready && !gpu_busy;
        let exp_tip = if gpu_busy {
            "Disabled while another GPU task is running. Wait for it to finish or cancel it first."
        } else if !text_llm_ready {
            "Configure and enable Local LLM in System Config to expand prompts on demand."
        } else {
            "Run Local LLM prompt expansion now so you can review the Expanded Prompt before queuing"
        };
        let mut exp_btn = el()
            .key("editor-llm-expand-btn")
            .role("button")
            .label("Expand prompt now")
            .focusable(can_exp)
            .cursor(if can_exp {
                Cursor::Pointer
            } else {
                Cursor::Default
            })
            .px(8.0)
            .py(3.0)
            .radius(4.0)
            .fill(if can_exp { accent } else { t.control_track })
            .opacity(if can_exp { 1.0 } else { 0.45 })
            .child(
                text("Expand Now")
                    .font(type_::MONO_CAPTION)
                    .color(if can_exp { t.knob } else { t.text_secondary }),
            );
        if can_exp {
            exp_btn = exp_btn.hover_fill(accent.mix(Color::WHITE, 0.14)).on_press(
                move |s: &mut State| {
                    s.spawn_expand_single_prompt(wi_exp.clone());
                },
            );
        }
        header = header.child(tip(exp_btn, tips, exp_tip));
    } else if let TreeSelection::WorkItemAudioPrompt(wi_id)
    | TreeSelection::WorkItemAudioNegative(wi_id)
    | TreeSelection::WorkItemAudioExpandedPrompt(wi_id)
    | TreeSelection::WorkItemAudioExpandedNegativePrompt(wi_id) = &s.tree_selection
    {
        let wi_exp = wi_id.clone();
        let can_exp = text_llm_ready && !gpu_busy;
        let exp_tip = if gpu_busy {
            "Disabled while another GPU task is running. Wait for it to finish or cancel it first."
        } else if !text_llm_ready {
            "Configure and enable Local LLM in System Config to expand audio prompts on demand."
        } else {
            "Run Local LLM audio prompt expansion now using the packaged audio guide and parent video context"
        };
        let mut exp_btn = el()
            .key("editor-llm-expand-audio-btn")
            .role("button")
            .label("Expand audio prompt now")
            .focusable(can_exp)
            .cursor(if can_exp {
                Cursor::Pointer
            } else {
                Cursor::Default
            })
            .px(8.0)
            .py(3.0)
            .radius(4.0)
            .fill(if can_exp { accent } else { t.control_track })
            .opacity(if can_exp { 1.0 } else { 0.45 })
            .child(
                text("Expand Now")
                    .font(type_::MONO_CAPTION)
                    .color(if can_exp { t.knob } else { t.text_secondary }),
            );
        if can_exp {
            exp_btn = exp_btn.hover_fill(accent.mix(Color::WHITE, 0.14)).on_press(
                move |s: &mut State| {
                    s.spawn_expand_single_audio_prompt(wi_exp.clone());
                },
            );
        }
        header = header.child(tip(exp_btn, tips, exp_tip));
    }

    if is_advanced_json {
        header = header.child(tip(
            primary_button(
                "editor-apply-btn",
                "Apply JSON",
                accent,
                t.knob,
                |s: &mut State| s.apply_workspace_editor(),
            ),
            tips,
            if cfg!(target_os = "macos") {
                "Validate and apply edited JSON to project.json (Cmd+S)"
            } else {
                "Validate and apply edited JSON to project.json (Ctrl+S)"
            },
        ));
    } else if is_readonly_expanded {
        header = header.child(tip(
            text("Read-only (LLM output)")
                .key("expanded-readonly-badge")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary),
            tips,
            "Generated by Local LLM. Select and copy freely, or edit the base Prompt to change it.",
        ));
    } else if can_edit
        && (s.main_split_w <= 1.0 || s.main_split_w * s.workspace_split_frac >= 460.0)
    {
        header = header.child(tip(
            text(if cfg!(target_os = "macos") {
                "Autosaves · Cmd+S"
            } else {
                "Autosaves · Ctrl+S"
            })
            .key("tuning-autosave-badge")
            .font(type_::MONO_CAPTION)
            .color(t.text_secondary),
            tips,
            "Changes autosave automatically when editing or switching items. Press Cmd+S / Ctrl+S anytime to save immediately.",
        ));
    }

    let mut editor_pane = col()
        .key("workspace-editor")
        .grow(1.0 - s.workspace_editor_split_frac)
        .w_full()
        .min_h(120.0)
        .fill(t.bg)
        .child(header)
        .child(hairline(t.separator));

    if let Some(err) = &s.editor_error {
        editor_pane = editor_pane.child(
            row()
                .key("editor-error")
                .w_full()
                .px(12.0)
                .py(6.0)
                .fill(tok::accent(2, s.config.dark_mode).alpha(0.15))
                .child(
                    text(err.clone())
                        .grow(1.0)
                        .min_w(0.0)
                        .font(type_::MONO_CAPTION)
                        .color(tok::accent(2, s.config.dark_mode))
                        .wrap(),
                ),
        );
    }

    if show_mode_toggle && s.editor_config_mode == ConfigEditMode::Simple {
        match &s.tree_selection {
            TreeSelection::SystemConfig => {
                editor_pane = editor_pane.child(simple_system_config_view(s, t, accent));
            }
            TreeSelection::WorkItemConfig(id) => {
                editor_pane = editor_pane.child(simple_tuning_view(s, id, t, accent));
            }
            TreeSelection::WorkItemAudioConfig(id) => {
                editor_pane = editor_pane.child(simple_audio_tuning_view(s, id, t, accent));
            }
            _ => {}
        }
    } else if can_edit {
        let font = if s.tree_selection.is_json() {
            type_::MONO_CAPTION
        } else {
            type_::BODY
        };
        let placeholder_text = if is_readonly_expanded {
            "No expanded prompt generated yet. Enable Prompt Expansion and run the queue to populate."
        } else if matches!(
            s.tree_selection,
            TreeSelection::WorkItemInput { .. } | TreeSelection::WorkItemAudioInput { .. }
        ) {
            "Optional reference description. Prepended ahead of the main prompt for generation and LLM expansion..."
        } else if matches!(
            s.tree_selection,
            TreeSelection::WorkItemAudioPrompt(_) | TreeSelection::WorkItemAudioNegative(_)
        ) {
            "Describe Foley, ambient soundscape, music, or narration (leave blank to infer from parent video prompt)..."
        } else {
            "Edit prompt or JSON config..."
        };
        let mut editor_col = col()
            .grow(1.0)
            .w_full()
            .min_h(0.0)
            .scroll(ScrollSpec::default())
            .padding(10.0)
            .gap(8.0);
        if is_readonly_expanded {
            editor_col = editor_col.child(
                text(if cfg!(target_os = "macos") {
                    "Read-only LLM output — select & copy freely (Cmd+C). Update the base Prompt above to regenerate."
                } else {
                    "Read-only LLM output — select & copy freely (Ctrl+C). Update the base Prompt above to regenerate."
                })
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary)
                    .wrap(),
            );
        }
        let input_el = text_input(&s.editor_text, font)
            .key("workspace-text-editor")
            .label(if is_readonly_expanded {
                "Expanded prompt (read-only, selectable)"
            } else {
                "Workspace text editor"
            })
            .return_inserts_newline(true)
            .placeholder(placeholder_text, t.text_secondary)
            .w_full()
            .min_h(160.0)
            .padding(10.0)
            .radius(radius::SM)
            .fill(if is_readonly_expanded {
                t.card.alpha(0.6)
            } else {
                t.card
            })
            .border(1.0, t.card_border)
            .color(if is_readonly_expanded {
                t.text_secondary
            } else {
                t.text
            })
            .on_edit(|s: &mut State| &mut s.editor_text);

        editor_pane = editor_pane.child(editor_col.child(if is_readonly_expanded {
            tip(
                input_el,
                tips,
                "Read-only LLM output — you can select and copy text, but to make changes edit the base Prompt instead.",
            )
        } else {
            input_el
        }));
    } else {
        editor_pane = editor_pane.child(
            col()
                .grow(1.0)
                .w_full()
                .min_h(0.0)
                .padding(16.0)
                .center()
                .child(
                    text("Select a prompt, Tuning, or System Config in the tree above to edit.")
                        .max_w_full()
                        .font(type_::BODY)
                        .color(t.text_secondary)
                        .wrap(),
                ),
        );
    }

    editor_pane
}
