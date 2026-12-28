//! Dedicated Simple Tuning form for `+ Story` (`WorkItemKind::Story`) work items.
//!
//! Lets users author rich multi-paragraph prose (setting, genre, character traits, environments,
//! outfits, lighting, and emotional beats) and synthesize a 1:1 linked `WorkItemKind::CharacterDataset`
//! via Local LLM (or remote LAN server), with transparent gap-fallback reporting and an editable
//! Hero Portrait prompt.

use std::path::PathBuf;

use rune::tok::{Theme, radius, type_};
use rune::{
    Color, Cursor, El, PayloadHoverPhase, ScrollSpec, Tx, col, el, hairline, row, text, text_input,
};

use crate::project::{
    CharacterPackSize, InputRole, ProjectHandle, StoryConfig, StoryDomainChoice, StoryOutfitPolicy,
    WorkInput, WorkItem, WorkItemKind, is_image_path,
};
use crate::ui::widgets::{
    SemanticColors, pill_row as shared_pill_row, radio_pill, secondary_button_tx,
    section_header_with_help, semantic_colors, simple_slider_row, status_badge, tip,
};
use crate::workspace::TreeSelection;
use crate::{DragHoverTarget, LigmaDragItem, State};

const LABEL_W: f32 = 108.0;

fn story_primary_btn(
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

fn story_secondary_btn(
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

fn mutate_story_cfg(s: &mut State, item_id: &str, f: impl FnOnce(&mut StoryConfig)) {
    s.mutate_work_item_autosave(item_id, |wi| {
        f(&mut wi.tuning.story);
        wi.tuning.story.sanitize();
    });
}

fn resolve_work_input_preview_path(handle: &ProjectHandle, inp: &WorkInput) -> Option<String> {
    match inp {
        WorkInput::AssetFile { path, .. } => Some(path.clone()),
        WorkInput::OutputRef { output_id, .. } => handle
            .project
            .output_record_by_id(output_id)
            .map(|r| r.path.clone()),
        WorkInput::WorkItemOutput { work_item_id, .. } => handle
            .project
            .latest_output_for_work_item(work_item_id)
            .map(|r| r.path.clone()),
    }
}

fn render_chip_group(
    key: &'static str,
    title: &'static str,
    items: &[String],
    t: Theme,
    fg: Color,
    bg: Color,
) -> El {
    if items.is_empty() {
        return el();
    }
    let mut chips = row().flex_wrap().max_w_full().items_center().gap(4.0);
    for (idx, item) in items.iter().enumerate() {
        chips = chips.child(
            el().key(format!("{key}-chip-{idx}"))
                .px(6.0)
                .py(2.0)
                .radius(4.0)
                .fill(bg)
                .child(text(item.clone()).font(type_::MONO_CAPTION).color(fg)),
        );
    }
    col()
        .key(key)
        .w_full()
        .gap(4.0)
        .child(
            text(title)
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary),
        )
        .child(chips)
}

pub(super) fn simple_story_view(s: &State, item_id: &str, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let sem = semantic_colors(s.config.dark_mode);

    let Some(handle) = &s.active_project else {
        return col();
    };
    let Some(item) = handle.project.work_items.iter().find(|w| w.id == item_id) else {
        return col();
    };
    let cfg = &item.tuning.story;
    let id_base = item.id.clone();

    let local_llm_ready = handle.project.system.local_llm.enabled
        && !handle.project.system.local_llm.model_id.trim().is_empty();
    let remote_server_name = handle
        .project
        .system
        .execution_server_id
        .as_deref()
        .and_then(|sid| {
            s.config
                .remembered_servers
                .iter()
                .find(|srv| srv.id == sid)
                .map(|srv| srv.name.clone())
        });
    let gpu_busy = s.is_gpu_busy();
    let prose_words = s.simple_tuning.story_prose.text.split_whitespace().count();
    let has_prose = prose_words > 0;
    let can_synthesize = local_llm_ready && has_prose && !gpu_busy;

    let linked_char = cfg
        .linked_character_work_item_id
        .as_deref()
        .and_then(|cid| {
            handle
                .project
                .work_items
                .iter()
                .find(|w| w.id == cid && w.kind == WorkItemKind::CharacterDataset)
        });
    let linked_hero = cfg
        .linked_hero_image_work_item_id
        .as_deref()
        .and_then(|hid| {
            handle
                .project
                .work_items
                .iter()
                .find(|w| w.id == hid && w.kind == WorkItemKind::ImageGenerate)
        });

    let mut form = col()
        .key(format!("simple-story-scroll-{}", item.id))
        .grow(1.0)
        .w_full()
        .min_h(0.0)
        .scroll(ScrollSpec::default())
        .padding(12.0)
        .gap(10.0)
        .child(section_header_with_help(
            "STORY STUDIO (STORY)",
            "story-studio",
            "Open Knowledge Base: Story Director -> Character Dataset Studio",
            tips,
            t,
            accent,
        ));

    // 1. Local LLM status banner
    form = form.child(render_llm_status_card(
        handle,
        local_llm_ready,
        remote_server_name.as_deref(),
        tips,
        t,
        accent,
        sem,
    ));

    // 2. Multi-paragraph Story Prose editor
    let id_import = id_base.clone();
    let prose_card = col()
        .key("story-prose-card")
        .w_full()
        .gap(6.0)
        .child(
            row()
                .w_full()
                .flex_wrap()
                .justify_between()
                .items_center()
                .gap(6.0)
                .child(
                    text(format!("STORY PROSE ({prose_words} words)"))
                        .font(type_::SECTION)
                        .color(t.text_secondary),
                )
                .child(tip(
                    secondary_button_tx(
                        "story-import-prose",
                        "Import .txt/.md...",
                        t,
                        accent,
                        move |s, tx| s.open_story_prose_file_picker(id_import.clone(), tx),
                    ),
                    tips,
                    "Load multi-paragraph story prose from a UTF-8 .txt or .md file",
                )),
        )
        .child(
            text_input(&s.simple_tuning.story_prose, type_::BODY)
                .key("story-prose-input")
                .label("Story prose")
                .return_inserts_newline(true)
                .placeholder(
                    "Describe your story setting, genre, mood, character traits, environments, outfits, and key emotional moments across one or more paragraphs...\n\nExample: Horror manor setting -> fear, shock, anger, candlelit hallways. Wedding -> joy, laughter, warm sunlit vineyard. Corporate -> office focus, glass boardroom, tailored suits.",
                    t.text_secondary,
                )
                .w_full()
                .min_h(170.0)
                .padding(8.0)
                .radius(radius::SM)
                .fill(t.card)
                .border(1.0, t.card_border)
                .color(t.text)
                .on_edit(|s: &mut State| &mut s.simple_tuning.story_prose),
        );
    form = form.child(prose_card);

    // 3. Generation settings (pack size, visual style, outfit policy)
    let eff_pack = cfg.effective_pack_size();
    let pack_pills: Vec<El> = StoryConfig::STORY_PACK_SIZES
        .iter()
        .map(|&pack| {
            let id_p = id_base.clone();
            radio_pill(
                format!("story-pack-{}", pack.id()),
                pack.short_label().to_owned(),
                pack.tooltip().to_owned(),
                eff_pack == pack,
                tips,
                t,
                accent,
                move |s| {
                    mutate_story_cfg(s, &id_p, |c| c.pack_size = pack);
                },
            )
        })
        .collect();

    let domain_pills: Vec<El> = StoryDomainChoice::ALL
        .iter()
        .map(|&dom| {
            let id_d = id_base.clone();
            radio_pill(
                format!("story-domain-{}", dom.id()),
                dom.short_label().to_owned(),
                dom.tooltip().to_owned(),
                cfg.domain_choice == dom,
                tips,
                t,
                accent,
                move |s| {
                    mutate_story_cfg(s, &id_d, |c| c.domain_choice = dom);
                },
            )
        })
        .collect();

    let outfit_pills: Vec<El> = StoryOutfitPolicy::ALL
        .iter()
        .map(|&pol| {
            let id_o = id_base.clone();
            radio_pill(
                format!("story-outfit-{}", pol.id()),
                pol.short_label().to_owned(),
                pol.tooltip().to_owned(),
                cfg.outfit_policy == pol,
                tips,
                t,
                accent,
                move |s| {
                    mutate_story_cfg(s, &id_o, |c| c.outfit_policy = pol);
                },
            )
        })
        .collect();

    let id_custom_n = id_base.clone();
    let mut pack_section = col()
        .key("story-dataset-pack-section")
        .w_full()
        .gap(6.0)
        .child(shared_pill_row(
            "Dataset Pack",
            LABEL_W,
            "Number of Stage 2 training shots synthesized across varied angles, framing scales, expressions, lighting, and outfits (12/20/32 or Custom 8–64, plus 8 canonical Stage 1 studio anchors)",
            pack_pills,
            tips,
            t,
        ));
    if eff_pack == CharacterPackSize::Custom {
        let target_s2 = cfg.target_stage2_shot_count();
        let chunks = target_s2.div_ceil(8);
        let mut custom_card = col()
            .key("story-custom-shot-count-card")
            .w_full()
            .padding(8.0)
            .gap(6.0)
            .radius(radius::SM)
            .fill(t.card)
            .border(1.0, t.card_border)
            .child(simple_slider_row(
                "story-custom-shot-count",
                "Stage 2 Shots",
                "Number of story-tailored Stage 2 shots the Local LLM will synthesize in chunks of 8 (8–64, plus 8 canonical Stage 1 studio anchors).",
                target_s2 as f32,
                8.0,
                64.0,
                2.0,
                true,
                false,
                false,
                "40".to_owned(),
                tips,
                t,
                accent,
                move |s, v| {
                    let n = v.round().clamp(8.0, 64.0) as u32;
                    mutate_story_cfg(s, &id_custom_n, |c| c.custom_shot_count = n);
                },
                None::<fn(&mut State)>,
            ))
            .child(
                text(format!(
                    "Local LLM Pass 2 will synthesize {target_s2} story-tailored Stage 2 shots in {chunks} chunk(s) of 8, preserving yaw/framing diversity and anti-bleed captions."
                ))
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
            );
        if target_s2 > 48 {
            custom_card = custom_card.child(
                text("Advisory: Above ~48 synthetic shots, use stricter identity curation (higher Min Score / Best-of-K) and expect automatic LoRA step scaling (1600–2200 steps) to prevent likeness dilution.")
                    .key("story-custom-shot-count-advisory")
                    .font(type_::MONO_CAPTION)
                    .color(sem.warn)
                    .wrap(),
            );
        }
        pack_section = pack_section.child(custom_card);
    }

    form = form
        .child(hairline(t.separator))
        .child(
            text("CHARACTER GENERATION SETTINGS")
                .font(type_::SECTION)
                .color(t.text_secondary),
        )
        .child(pack_section)
        .child(shared_pill_row(
            "Visual Style",
            LABEL_W,
            "Infer visual style from story prose (Auto) or lock a specific rendering style",
            domain_pills,
            tips,
            t,
        ))
        .child(shared_pill_row(
            "Outfit Policy",
            LABEL_W,
            "Infer whether the character wears varied outfits or one signature costume (Auto), or force a policy",
            outfit_pills,
            tips,
            t,
        ));

    // 4. Optional Hero Reference dropzone
    form = form.child(render_optional_hero_card(
        s, handle, item, &id_base, tips, t, accent, sem,
    ));

    // 5. Primary Generate / Update Linked Character card (1:1)
    let id_gen = id_base.clone();
    let synth_tip = if !local_llm_ready {
        "Enable Local LLM and select a GGUF model in System Config first."
    } else if !has_prose {
        "Write or paste your story prose above before generating a Character."
    } else if gpu_busy {
        "Disabled while another GPU task is running. Wait for it to finish or cancel it first."
    } else if linked_char.is_some() {
        "Re-analyze the story prose with your Local LLM and refresh the linked Character's Stage 2 shots (preserving Stage 1 anchors and existing generated candidates)"
    } else {
        "Analyze the story prose with your Local LLM (2-pass pipeline) and create a Character work item with 8 Stage 1 studio anchors and story-tailored Stage 2 shots"
    };

    let mut action_btns = row().flex_wrap().items_center().gap(8.0).child(tip(
        story_primary_btn(
            "story-generate-char",
            if linked_char.is_some() {
                "Update Linked Character (LLM)"
            } else {
                "Generate Character from Story (LLM)"
            },
            can_synthesize,
            t,
            accent,
            move |s| s.spawn_synthesize_character_from_story(id_gen.clone()),
        ),
        tips,
        synth_tip,
    ));
    if let Some(cwi) = linked_char {
        let cid_open = cwi.id.clone();
        action_btns = action_btns.child(tip(
            story_secondary_btn(
                "story-open-linked-char",
                format!("Open Character: {} ->", cwi.name),
                true,
                t,
                move |s| {
                    s.expanded_items.insert(cid_open.clone());
                    s.select_tree_node(TreeSelection::WorkItemConfig(cid_open.clone()));
                },
            ),
            tips,
            "Jump to the 1:1 linked Character Consistency Studio work item",
        ));
    }

    let mut handoff_card = col()
        .key("story-handoff-card")
        .w_full()
        .padding(10.0)
        .gap(6.0)
        .radius(radius::MD)
        .fill(accent.alpha(0.10))
        .border(1.0, accent.alpha(0.45))
        .child(
            text("CHARACTER WORK ITEM SYNTHESIS")
                .font(type_::SECTION)
                .color(accent),
        )
        .child(
            text("Generates a 1:1 Character work item with 8 canonical Stage 1 anchors (front, 3/4 left & right, left & right profiles, full-body front & left/right profiles) and angle-balanced Stage 2 shots tailored to your story's tone, expressions, environments, and outfits. Any gaps automatically fall back to defaults.")
                .max_w_full()
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        )
        .child(action_btns);

    if let Some(summary) = &cfg.last_summary {
        let total = summary.synthesized_shots + summary.fallback_shots;
        let stat_line = if summary.fallback_shots > 0 {
            format!(
                "Last run: {}/{total} shots story-synthesized · {} default fallback(s) · LLM: {}",
                summary.synthesized_shots, summary.fallback_shots, summary.llm_model_id
            )
        } else {
            format!(
                "Last run: {}/{total} shots story-synthesized · LLM: {}",
                summary.synthesized_shots, summary.llm_model_id
            )
        };
        handoff_card = handoff_card.child(
            text(stat_line)
                .key("story-last-summary")
                .max_w_full()
                .font(type_::MONO_CAPTION)
                .color(if summary.fallback_shots > 0 {
                    sem.warn
                } else {
                    sem.ok
                })
                .wrap(),
        );
        if !summary.defaulted_fields.is_empty() {
            handoff_card = handoff_card.child(
                text(format!(
                    "Defaults used for gaps: {}",
                    summary.defaulted_fields.join(" · ")
                ))
                .key("story-defaulted-fields")
                .max_w_full()
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
            );
        }
    }
    form = form.child(handoff_card);

    // 6. Editable Hero Portrait Prompt Card (always open for user modification)
    let id_create_hero = id_base.clone();
    let has_hero_prompt = !s.simple_tuning.story_hero_prompt.text.trim().is_empty();
    let mut hero_prompt_btns = row().flex_wrap().items_center().gap(8.0).child(tip(
        story_secondary_btn(
            "story-create-hero-img",
            "+ Create Hero Image ->",
            has_hero_prompt,
            t,
            move |s| s.create_hero_image_from_story(id_create_hero.clone()),
        ),
        tips,
        "Create an editable + Image work item pre-filled with this Hero Portrait Prompt (auto-chains to your linked Character if no Hero image is attached yet)",
    ));
    if let Some(hwi) = linked_hero {
        let hid_open = hwi.id.clone();
        hero_prompt_btns = hero_prompt_btns.child(tip(
            story_secondary_btn(
                "story-open-hero-img",
                format!("Open Hero Image: {}", hwi.name),
                true,
                t,
                move |s| {
                    s.expanded_items.insert(hid_open.clone());
                    s.select_tree_node(TreeSelection::WorkItemPrompt(hid_open.clone()));
                },
            ),
            tips,
            "Open the linked Hero Image work item to edit its prompt/model or render it",
        ));
    }

    form = form
        .child(hairline(t.separator))
        .child(
            col()
                .key("story-hero-prompt-card")
                .w_full()
                .gap(6.0)
                .child(
                    text("HERO PORTRAIT PROMPT (EDITABLE)")
                        .font(type_::SECTION)
                        .color(t.text_secondary),
                )
                .child(
                    text("Drafted from your story so you can generate a Hero reference image from scratch, or edit it freely / create your own Hero image separately.")
                        .max_w_full()
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary)
                        .wrap(),
                )
                .child(
                    text_input(&s.simple_tuning.story_hero_prompt, type_::MONO_CAPTION)
                        .key("story-hero-prompt-input")
                        .label("Editable hero portrait prompt")
                        .return_inserts_newline(true)
                        .placeholder(
                            "Run Story synthesis to draft a neutral Hero portrait prompt, or write your own here...",
                            t.text_secondary,
                        )
                        .w_full()
                        .min_h(78.0)
                        .padding(8.0)
                        .radius(radius::SM)
                        .fill(t.card)
                        .border(1.0, t.card_border)
                        .color(t.text)
                        .on_edit(|s: &mut State| &mut s.simple_tuning.story_hero_prompt),
                )
                .child(hero_prompt_btns),
        );

    // 7. Extracted Story Bible preview (once synthesized)
    if let Some(profile) = &cfg.extracted_profile {
        let bible = col()
            .key("story-bible-card")
            .w_full()
            .padding(10.0)
            .gap(7.0)
            .radius(radius::SM)
            .fill(t.card.alpha(0.55))
            .border(1.0, t.card_border)
            .child(
                row()
                    .w_full()
                    .flex_wrap()
                    .justify_between()
                    .items_center()
                    .gap(6.0)
                    .child(
                        text("EXTRACTED STORY BIBLE")
                            .font(type_::SECTION)
                            .color(t.text_secondary),
                    )
                    .child(status_badge(
                        format!("{} {}", profile.trigger_word, profile.class_token),
                        accent,
                        accent.alpha(0.16),
                    )),
            )
            .child(
                text(format!(
                    "Character: {} · Setting: {}",
                    profile.character_name,
                    if profile.setting_summary.trim().is_empty() {
                        "(default)"
                    } else {
                        profile.setting_summary.trim()
                    }
                ))
                .max_w_full()
                .font(type_::MONO_CAPTION)
                .color(t.text)
                .wrap(),
            )
            .child(
                text(format!(
                    "Physical traits: {}",
                    if profile.immutable_traits.trim().is_empty() {
                        "(not specified in story — Hero reference defines appearance)"
                    } else {
                        profile.immutable_traits.trim()
                    }
                ))
                .max_w_full()
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
            )
            .child(render_chip_group(
                "story-bible-expressions",
                "Expressions (weighted to setting/mood)",
                &profile.expression_palette,
                t,
                accent,
                accent.alpha(0.14),
            ))
            .child(render_chip_group(
                "story-bible-environments",
                "Environments",
                &profile.environments,
                t,
                sem.ok,
                sem.ok.alpha(0.14),
            ))
            .child(render_chip_group(
                "story-bible-outfits",
                "Outfits",
                &profile.outfits,
                t,
                t.text,
                t.control_track,
            ))
            .child(render_chip_group(
                "story-bible-lighting",
                "Lighting Moods",
                &profile.lighting_moods,
                t,
                sem.warn,
                sem.warn.alpha(0.14),
            ))
            .child(render_chip_group(
                "story-bible-props",
                "Props & Narrative Actions",
                &profile.props_and_actions,
                t,
                t.text_secondary,
                t.control_track,
            ));

        form = form.child(hairline(t.separator)).child(bible);
    }

    col()
        .key("simple-story-config")
        .grow(1.0)
        .w_full()
        .min_h(0.0)
        .child(form)
}

fn render_llm_status_card(
    handle: &ProjectHandle,
    local_llm_ready: bool,
    remote_server_name: Option<&str>,
    tips: bool,
    t: Theme,
    accent: Color,
    sem: SemanticColors,
) -> El {
    let llm_model = handle.project.system.local_llm.model_id.trim();
    if local_llm_ready {
        let badge_text = match remote_server_name {
            Some(srv) => format!("LAN: {srv}"),
            None => "Local LLM Ready".to_owned(),
        };
        return tip(
            row()
                .key("story-llm-status")
                .w_full()
                .items_center()
                .justify_between()
                .gap(8.0)
                .child(
                    text("Story LLM")
                        .w(LABEL_W)
                        .font(type_::LABEL)
                        .color(t.text_secondary)
                        .truncate(),
                )
                .child(
                    row()
                        .grow(1.0)
                        .min_w(0.0)
                        .px(8.0)
                        .py(5.0)
                        .radius(radius::SM)
                        .fill(t.card.alpha(0.65))
                        .border(1.0, t.card_border)
                        .justify_between()
                        .items_center()
                        .gap(6.0)
                        .child(
                            text(llm_model.to_owned())
                                .shrink()
                                .min_w(0.0)
                                .font(type_::MONO_CAPTION)
                                .color(t.text)
                                .truncate(),
                        )
                        .child(status_badge(badge_text, sem.ok, sem.ok.alpha(0.18))),
                ),
            tips,
            "Configured in System Config -> Local LLM (automatically offloads when a LAN execution server is selected)",
        );
    }

    col()
        .key("story-llm-missing-warn")
        .w_full()
        .padding(8.0)
        .gap(6.0)
        .radius(radius::SM)
        .fill(sem.warn.alpha(0.12))
        .border(1.0, sem.warn.alpha(0.45))
        .child(
            text("Enable Local LLM and choose a cached GGUF model in System Config to synthesize Character shots from your Story.")
                .max_w_full()
                .font(type_::MONO_CAPTION)
                .color(t.text)
                .wrap(),
        )
        .child(
            row().items_center().gap(6.0).child(story_secondary_btn(
                "story-open-sys-config",
                "Open System Config",
                true,
                t,
                |s| {
                    s.select_tree_node(TreeSelection::SystemConfig);
                },
            )),
        )
        .child(el().h(0.0).fill(accent.alpha(0.0)))
}

#[allow(clippy::too_many_arguments)]
fn render_optional_hero_card(
    s: &State,
    handle: &ProjectHandle,
    item: &WorkItem,
    id_base: &str,
    tips: bool,
    t: Theme,
    accent: Color,
    sem: SemanticColors,
) -> El {
    let drop_target = DragHoverTarget::WorkItemRefs(item.id.clone());
    let drop_p = drop_target.clone();
    let drop_f = drop_target.clone();
    let hovered = s.drag_hover_target.as_ref() == Some(&drop_target);
    let id_drop_in = id_base.to_owned();
    let id_drop_os = id_base.to_owned();
    let id_browse = id_base.to_owned();
    let hero_count = item
        .inputs
        .iter()
        .filter(|i| matches!(i.role(), InputRole::Reference | InputRole::Anchor))
        .count();

    let mut card = col()
        .key("story-hero-dropzone")
        .w_full()
        .gap(6.0)
        .padding(if hovered { 9.0 } else { 7.0 })
        .radius(radius::SM)
        .fill(if hovered {
            accent.alpha(0.14)
        } else {
            t.card.alpha(0.45)
        })
        .border(1.0, if hovered { accent } else { t.card_border })
        .accepts_payload(|_: &State, payload| {
            payload
                .downcast_ref::<LigmaDragItem>()
                .is_some_and(|d| match d {
                    LigmaDragItem::Asset { rel_path } | LigmaDragItem::Output { rel_path, .. } => {
                        is_image_path(rel_path)
                    }
                    LigmaDragItem::MultiAssets { rel_paths } => {
                        rel_paths.iter().any(|p| is_image_path(p))
                    }
                    LigmaDragItem::MultiOutputs { items } => {
                        items.iter().any(|(_, p)| is_image_path(p))
                    }
                    LigmaDragItem::WorkItem { .. } => true,
                    LigmaDragItem::Folder { .. } => false,
                })
        })
        .on_payload_hover(move |s: &mut State, hover, _tx: &mut Tx| {
            if hover.phase() == PayloadHoverPhase::Leave {
                if s.drag_hover_target.as_ref() == Some(&drop_p) {
                    s.drag_hover_target = None;
                }
            } else {
                s.drag_hover_target = Some(drop_p.clone());
            }
        })
        .on_payload_drop_as(
            move |s: &mut State, dragged: &LigmaDragItem, _pt, _tx: &mut Tx| {
                s.attach_dropped_item_to_work_item(&id_drop_in, dragged);
            },
        )
        .on_drop_hover(move |s: &mut State, inside: bool, _tx: &mut Tx| {
            if inside {
                s.drag_hover_target = Some(drop_f.clone());
            } else if s.drag_hover_target.as_ref() == Some(&drop_f) {
                s.drag_hover_target = None;
            }
        })
        .on_drop_files(move |s: &mut State, files: &[PathBuf], _tx: &mut Tx| {
            s.drag_hover_target = None;
            if !files.is_empty() {
                s.spawn_import_reference_files(id_drop_os.clone(), files.to_vec());
            }
        })
        .child(
            row()
                .w_full()
                .flex_wrap()
                .justify_between()
                .items_center()
                .gap(6.0)
                .child(
                    text(format!("OPTIONAL HERO IMAGE ({hero_count} attached)"))
                        .shrink()
                        .min_w(0.0)
                        .font(type_::SECTION)
                        .color(t.text_secondary)
                        .truncate(),
                )
                .child(secondary_button_tx(
                    "story-browse-hero",
                    "+ Hero Image...",
                    t,
                    accent,
                    move |s, tx| s.open_reference_file_picker(id_browse.clone(), tx),
                )),
        );

    if hero_count == 0 {
        card = card.child(
            text("Optional: drag an existing character image here to carry it straight into your generated Character work item, or leave blank and use the editable Hero Portrait Prompt below.")
                .max_w_full()
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        );
    }

    for (inp_idx, inp) in item.inputs.iter().enumerate() {
        let name = match inp {
            WorkInput::AssetFile { path, .. } => {
                if crate::project::is_preserved_input_path(path) {
                    crate::project::display_name_for_input_path(path).to_owned()
                } else {
                    handle.project.asset_display_name(path)
                }
            }
            WorkInput::OutputRef { output_id, .. } => handle
                .project
                .output_record_by_id(output_id)
                .map(|r| handle.project.output_display_name(r))
                .unwrap_or_else(|| "missing output".to_owned()),
            WorkInput::WorkItemOutput { work_item_id, .. } => handle
                .project
                .work_items
                .iter()
                .find(|w| w.id == *work_item_id)
                .map(|w| format!("Upstream: {}", w.name))
                .unwrap_or_else(|| format!("Upstream: {work_item_id}")),
        };
        let preview_path = resolve_work_input_preview_path(handle, inp);
        let id_rm = id_base.to_owned();
        let preview_btn = el()
            .key(format!("story-hero-preview-{inp_idx}"))
            .role("button")
            .label(format!("Preview Hero {name}"))
            .focusable(preview_path.is_some())
            .cursor(if preview_path.is_some() {
                Cursor::Pointer
            } else {
                Cursor::Default
            })
            .grow(1.0)
            .min_w(0.0)
            .child(
                text(format!("[{}] {name}", inp.role().label()))
                    .shrink()
                    .min_w(0.0)
                    .font(type_::MONO_CAPTION)
                    .color(t.text)
                    .truncate(),
            );
        let preview_btn = if let Some(rel) = preview_path {
            preview_btn.on_press(move |s: &mut State| {
                s.spawn_load_preview(rel.clone());
            })
        } else {
            preview_btn
        };
        card = card.child(
            row()
                .key(format!("story-hero-item-{inp_idx}"))
                .w_full()
                .px(8.0)
                .py(4.0)
                .radius(radius::SM)
                .fill(t.bg.alpha(0.55))
                .border(1.0, t.card_border)
                .items_center()
                .justify_between()
                .gap(6.0)
                .child(tip(
                    preview_btn,
                    tips,
                    "Click to inspect this Hero reference in the Preview pane",
                ))
                .child(
                    el().key(format!("story-hero-rm-{inp_idx}"))
                        .role("button")
                        .label("Remove hero reference")
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .size(18.0, 18.0)
                        .radius(4.0)
                        .center()
                        .hover_fill(sem.danger.alpha(0.25))
                        .on_press(move |s: &mut State| {
                            s.mutate_work_item_autosave(&id_rm, |wi| {
                                wi.remove_input(inp_idx);
                            });
                            s.spawn_prune_provenance_and_rescan();
                        })
                        .child(text("x").font(type_::MONO_CAPTION).color(t.text_secondary)),
                ),
        );
    }

    card
}
