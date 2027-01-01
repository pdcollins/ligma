use rune::tok::{Theme, radius, type_};
use rune::{Color, Cursor, El, Tx, col, el, hairline, row, text, text_input};

use crate::State;
use crate::project::{
    CharacterDatasetConfig, CharacterDomainPreset, CharacterModelProfile, CharacterPackSize,
    CharacterScoringEngine, CharacterStage, ConceptVisibilityScope, ProjectHandle, WorkInput,
    WorkItem,
};
use crate::ui::widgets::{
    SemanticColors, compact_primary_btn as char_primary_btn,
    compact_secondary_btn as char_secondary_btn, radio_pill, simple_field_row, simple_slider_row,
    simple_toggle_row, status_badge, tip,
};

use super::{LABEL_W, mutate_char_cfg, pill_row};

#[allow(clippy::too_many_arguments)]
pub(super) fn render_identity_profile_section(
    mut form: El,
    s: &State,
    handle: &ProjectHandle,
    item: &WorkItem,
    cfg: &CharacterDatasetConfig,
    id_base: &str,
    eff_phrase: &str,
    model_profile: CharacterModelProfile,
    local_llm_ready: bool,
    gpu_busy: bool,
    tips: bool,
    t: Theme,
    accent: Color,
    sem: SemanticColors,
) -> El {
    let domain_pills: Vec<El> = CharacterDomainPreset::ALL
        .iter()
        .map(|&dom| {
            let id_d = id_base.to_owned();
            radio_pill(
                format!("char-domain-{}", dom.id()),
                dom.short_label().to_owned(),
                format!("{} — {}", dom.label(), dom.tooltip()),
                cfg.domain == dom,
                tips,
                t,
                accent,
                move |s| {
                    mutate_char_cfg(s, &id_d, |c| c.apply_domain_preset(dom));
                },
            )
        })
        .collect();

    let pack_pills: Vec<El> = CharacterPackSize::ALL
        .iter()
        .map(|&pack| {
            let id_p = id_base.to_owned();
            radio_pill(
                format!("char-pack-{}", pack.id()),
                pack.short_label().to_owned(),
                pack.tooltip().to_owned(),
                cfg.pack_size == pack,
                tips,
                t,
                accent,
                move |s| {
                    mutate_char_cfg(s, &id_p, |c| c.apply_pack_preset(pack));
                },
            )
        })
        .collect();

    let engine_pills: Vec<El> = CharacterScoringEngine::ALL
        .iter()
        .map(|&eng| {
            let id_e = id_base.to_owned();
            radio_pill(
                format!("char-score-eng-{}", eng.id()),
                eng.short_label().to_owned(),
                eng.tooltip().to_owned(),
                cfg.scoring_engine == eng,
                tips,
                t,
                accent,
                move |s| {
                    mutate_char_cfg(s, &id_e, |c| c.scoring_engine = eng);
                },
            )
        })
        .collect();

    let id_outfit = id_base.to_owned();
    let id_custom_n = id_base.to_owned();
    let id_build_n = id_base.to_owned();
    let id_k = id_base.to_owned();
    let id_thresh = id_base.to_owned();
    let id_autoscore = id_base.to_owned();

    let mut pack_section = col()
        .key("char-dataset-pack-section")
        .w_full()
        .gap(6.0)
        .child(pill_row(
            "Dataset Pack",
            "Preset Stage 2 shot list size (12/20/32) or Custom (8–64) with on-the-fly diverse procedural & LLM shot generation",
            pack_pills,
            tips,
            t,
        ));

    if cfg.pack_size == CharacterPackSize::Custom {
        let target_s2 = (cfg.custom_shot_count as usize).clamp(
            crate::project::character_presets::MIN_STAGE2_SHOT_COUNT_OVERRIDE,
            crate::project::character_presets::MAX_STAGE2_SHOT_COUNT_OVERRIDE,
        );
        let current_s2 = cfg.stage2_shot_count();
        let needs_build = current_s2 != target_s2;
        let id_custom_def = id_base.to_owned();
        let custom_out_of_range = !(crate::project::character_presets::MIN_STAGE2_SHOT_COUNT
            ..=crate::project::character_presets::MAX_STAGE2_SHOT_COUNT)
            .contains(&target_s2);
        let status_caption = if needs_build {
            format!(
                "Current list has {current_s2} Stage 2 shot(s). Click Resize to add/trim default slots without LLM, or click Rewrite All Shots (LLM)... below to author {target_s2} fresh themed shots."
            )
        } else {
            format!(
                "Shot list ready: 8 Stage 1 anchors + {current_s2} Stage 2 shots. Use Rewrite All Shots (LLM)... below to author fresh themed & concept-tailored shots."
            )
        };
        let mut status_row = row()
            .w_full()
            .flex_wrap()
            .items_center()
            .justify_between()
            .gap(8.0)
            .child(
                text(status_caption)
                    .grow(1.0)
                    .min_w(160.0)
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary)
                    .wrap(),
            );
        if needs_build {
            let resize_btn = char_secondary_btn(
                "char-build-custom-shots",
                format!("Resize to {target_s2} Slots (Defaults)"),
                true,
                t,
                move |s| {
                    mutate_char_cfg(s, &id_build_n, |c| {
                        c.rebuild_stage2_for_count(target_s2);
                    });
                    s.status_text = format!(
                        "Resized Stage 2 slot count to {target_s2} using default slots (no LLM rewrite; Stage 1 anchors and matching candidates preserved)."
                    );
                },
            );
            status_row = status_row.child(tip(
                resize_btn,
                tips,
                "Add or trim Stage 2 default slots to match the slider count without calling Local LLM (preserves Stage 1 anchors and matching shot IDs). Use Rewrite All Shots (LLM)... below for a full theme & concept rewrite.",
            ));
        }
        let mut custom_card = col()
            .key("char-custom-shot-count-card")
            .w_full()
            .padding(8.0)
            .gap(6.0)
            .radius(radius::SM)
            .fill(t.card)
            .border(
                1.0,
                if needs_build {
                    accent.alpha(0.55)
                } else {
                    t.card_border
                },
            )
            .child(simple_slider_row(
                "char-custom-shot-count",
                "Stage 2 Shots",
                "Target Stage 2 shot count (8–64 in Simple mode, up to 128 in Advanced JSON). Used directly by Rewrite All Shots (LLM)... or by Resize Slots (Defaults).",
                target_s2 as f32,
                8.0,
                64.0,
                2.0,
                true,
                target_s2 == 40 && !custom_out_of_range,
                custom_out_of_range,
                "40".to_owned(),
                tips,
                t,
                accent,
                move |s, v| {
                    let n = v.round().clamp(8.0, 64.0) as u32;
                    mutate_char_cfg(s, &id_custom_n, |c| c.custom_shot_count = n);
                },
                Some(move |s: &mut State| {
                    mutate_char_cfg(s, &id_custom_def, |c| c.custom_shot_count = 40);
                }),
            ))
            .child(status_row);
        if target_s2 > 48 {
            custom_card = custom_card.child(
                text("Advisory: Above ~48 synthetic shots, use stricter identity curation (higher Min Score / Best-of-K) and expect automatic LoRA step scaling (1600–2200 steps) to prevent likeness dilution.")
                    .key("char-custom-shot-count-advisory")
                    .font(type_::MONO_CAPTION)
                    .color(sem.warn)
                    .wrap(),
            );
        }
        pack_section = pack_section.child(custom_card);
    }

    let id_tailor = id_base.to_owned();
    let has_theme = !s.simple_tuning.char_theme_hint.text.trim().is_empty();
    let has_concepts = !cfg.concept_tags.is_empty();
    let can_tailor = local_llm_ready && (has_theme || has_concepts) && !gpu_busy;
    let target_s2_for_rewrite = match cfg.pack_size {
        CharacterPackSize::Compact12 => 12,
        CharacterPackSize::Standard20 => 20,
        CharacterPackSize::Comprehensive32 => 32,
        CharacterPackSize::Custom => (cfg.custom_shot_count as usize).clamp(
            crate::project::character_presets::MIN_STAGE2_SHOT_COUNT_OVERRIDE,
            crate::project::character_presets::MAX_STAGE2_SHOT_COUNT_OVERRIDE,
        ),
    };
    let rewrite_plan_hint = if !local_llm_ready {
        "Enable Local LLM in System Config to rewrite all Stage 2 shots from scratch.".to_owned()
    } else if !has_theme && !has_concepts {
        "Enter a Scene Theme above (or add a Signature Concept Tag) to rewrite all Stage 2 shots from scratch with Local LLM.".to_owned()
    } else if has_concepts {
        format!(
            "Authors {target_s2_for_rewrite} fresh Stage 2 shots from scratch tailored to your theme, traits & signature concepts (boosted Full-Body + Detail + contrast slots) after confirmation."
        )
    } else {
        format!(
            "Authors {target_s2_for_rewrite} fresh Stage 2 shots from scratch tailored to your theme & character traits (zero generic defaults) after confirmation."
        )
    };
    let tailor_tip = if !local_llm_ready {
        "Enable Local LLM in System Config to rewrite Stage 2 shots from scratch."
    } else if !has_theme && !has_concepts {
        "Enter a Scene Theme above or add a Signature Concept Tag before clicking Rewrite All Shots (LLM)..."
    } else if gpu_busy {
        "Disabled while another GPU task is running. Wait for it to finish or cancel it first."
    } else {
        "Opens a confirmation dialog, then uses Local LLM to author a completely fresh Stage 2 shot distribution from scratch tailored to your character, theme, and signature concept tags (no generic fallbacks)"
    };
    pack_section = pack_section
        .child(simple_field_row(
            "char-theme-hint",
            "Scene Theme (LLM)",
            "Optional genre or world theme (e.g. '1920s noir detective', 'cyberpunk courier', 'medieval ranger') — used by Rewrite All Shots (LLM)... to author brand-new Stage 2 scenes, lighting, and outfits from scratch",
            &s.simple_tuning.char_theme_hint,
            "e.g. cyberpunk neon courier, 1920s noir detective",
            tips,
            t,
            |s| &mut s.simple_tuning.char_theme_hint,
        ))
        .child(
            row()
                .w_full()
                .flex_wrap()
                .justify_between()
                .items_center()
                .gap(8.0)
                .child(
                    text(rewrite_plan_hint)
                        .shrink()
                        .min_w(0.0)
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary)
                        .wrap(),
                )
                .child(tip(
                    char_primary_btn(
                        "char-tailor-shots",
                        "Rewrite All Shots (LLM)...",
                        can_tailor,
                        t,
                        accent,
                        move |s| s.open_rewrite_character_shots_confirm(id_tailor.clone()),
                    ),
                    tips,
                    tailor_tip,
                )),
        );

    form = form
        .child(hairline(t.separator))
        .child(
            text("IDENTITY & DATASET PROFILE")
                .font(type_::SECTION)
                .color(t.text_secondary),
        )
        .child(simple_field_row(
            "char-name-input",
            "Character Name",
            "Human-friendly character name used for the dedicated Outputs subfolder and linked LoRA work item",
            &s.simple_tuning.char_name,
            "e.g. Mira Vance",
            tips,
            t,
            |s| &mut s.simple_tuning.char_name,
        ))
        .child(simple_field_row(
            "char-trigger-word",
            "Trigger Word",
            "Unique rare token (e.g. `mira9k`, `ohwx`) bound to this character in anti-bleed LoRA captions and final .safetensors metadata",
            &s.simple_tuning.char_trigger_word,
            "ohwx",
            tips,
            t,
            |s| &mut s.simple_tuning.char_trigger_word,
        ))
        .child(simple_field_row(
            "char-class-token",
            "Class Token",
            "Class noun paired with trigger word (e.g. `woman`, `man`, `person`, `character`)",
            &s.simple_tuning.char_class_token,
            "person",
            tips,
            t,
            |s| &mut s.simple_tuning.char_class_token,
        ))
        .child(
            row()
                .w_full()
                .items_center()
                .justify_between()
                .gap(8.0)
                .child(
                    text("LoRA Trigger Phrase")
                        .w(LABEL_W)
                        .font(type_::LABEL)
                        .color(t.text_secondary)
                        .truncate(),
                )
                .child(
                    text(if eff_phrase.is_empty() {
                        "(set a trigger word above)".to_owned()
                    } else {
                        eff_phrase.to_owned()
                    })
                    .grow(1.0)
                    .min_w(0.0)
                    .font(type_::MONO_CAPTION)
                    .color(if eff_phrase.is_empty() {
                        sem.warn
                    } else {
                        accent
                    })
                    .truncate(),
                ),
        )
        .child(simple_field_row(
            "char-identity-summary",
            "Immutable Traits",
            "Optional brief immutable identity traits (face shape, eye/hair color, build) — auto-filled by Analyze Hero (VLM)",
            &s.simple_tuning.char_identity_summary,
            "Optional — or click Analyze Hero (VLM)",
            tips,
            t,
            |s| &mut s.simple_tuning.char_identity_summary,
        ))
        .child(simple_field_row(
            "char-removable-traits",
            "Removable Hero Traits",
            "Hero photo clothing/background explicitly replaced in Stage 2 scenes so they don't bleed into the LoRA",
            &s.simple_tuning.char_removable_traits,
            "e.g. blue hoodie, white studio wall",
            tips,
            t,
            |s| &mut s.simple_tuning.char_removable_traits,
        ))
        .child(render_concept_tags_card(
            s,
            handle,
            cfg,
            id_base,
            tips,
            t,
            accent,
            sem,
        ))
        .child(render_model_tuning_card(
            s,
            item,
            cfg,
            id_base,
            model_profile,
            tips,
            t,
            accent,
            sem,
        ))
        .child(pill_row(
            "Domain Style",
            "Matches generation style and default outfit variation behavior to your character's medium",
            domain_pills,
            tips,
            t,
        ))
        .child(pack_section)
        .child(simple_toggle_row(
            "char-keep-outfit",
            "char-keep-outfit-knob",
            "Keep Signature Outfit",
            "Keep OFF for photorealistic LoRAs so clothing varies across shots and doesn't bake into the trigger word; turn ON for costumed or fictional characters",
            cfg.keep_signature_outfit,
            tips,
            t,
            accent,
            move |s| {
                mutate_char_cfg(s, &id_outfit, |c| {
                    c.keep_signature_outfit = !c.keep_signature_outfit;
                });
            },
        ))
        .child({
            let id_k_def = id_base.to_owned();
            let k_max = crate::project::character_presets::SIMPLE_MAX_CANDIDATES_PER_SHOT;
            let k_out_of_range = !(1..=k_max).contains(&cfg.candidates_per_shot);
            simple_slider_row(
                "char-candidates-k",
                "Candidates / Shot (K)",
                "Generate K random seeds per Stage 2 shot and auto-select the highest identity-match candidate (Best-of-K curation; 1–8 in Simple mode, up to 32 in Advanced JSON)",
                cfg.candidates_per_shot as f32,
                1.0,
                k_max as f32,
                1.0,
                true,
                cfg.candidates_per_shot == 1 && !k_out_of_range,
                k_out_of_range,
                "1".to_owned(),
                tips,
                t,
                accent,
                move |s, v| {
                    let k = v.round().clamp(1.0, k_max as f32) as u32;
                    mutate_char_cfg(s, &id_k, |c| c.candidates_per_shot = k);
                },
                Some(move |s: &mut State| {
                    mutate_char_cfg(s, &id_k_def, |c| c.candidates_per_shot = 1);
                }),
            )
        })
        .child({
            let id_thresh_def = id_base.to_owned();
            let thresh_out_of_range = !(0.15..=0.90).contains(&cfg.min_identity_score);
            simple_slider_row(
                "char-min-id-score",
                "Min Identity Score",
                "Minimum similarity score required for automatic LoRA inclusion on unlocked shots (side profiles automatically relax by -0.10; manual picks are preserved)",
                cfg.min_identity_score,
                0.15,
                0.90,
                0.02,
                false,
                (cfg.min_identity_score - 0.42).abs() < 0.005 && !thresh_out_of_range,
                thresh_out_of_range,
                "0.42".to_owned(),
                tips,
                t,
                accent,
                move |s, v| {
                    let thresh = ((v * 50.0).round() / 50.0).clamp(0.15, 0.90);
                    mutate_char_cfg(s, &id_thresh, |c| {
                        c.min_identity_score = thresh;
                        c.apply_best_of_k_selection();
                    });
                },
                Some(move |s: &mut State| {
                    mutate_char_cfg(s, &id_thresh_def, |c| {
                        c.min_identity_score = 0.42;
                        c.apply_best_of_k_selection();
                    });
                }),
            )
        })
        .child(simple_toggle_row(
            "char-auto-score",
            "char-auto-score-knob",
            "Auto-Score After Run",
            "Automatically score newly generated shots when a batch completes (Stage 1 anchors compare strictly against Hero; already-scored shots and manual picks are untouched)",
            cfg.auto_score_after_run,
            tips,
            t,
            accent,
            move |s| {
                mutate_char_cfg(s, &id_autoscore, |c| {
                    c.auto_score_after_run = !c.auto_score_after_run;
                });
            },
        ))
        .child(pill_row(
            "Scoring Engine",
            "Selects how candidate shots are verified against the Hero reference",
            engine_pills,
            tips,
            t,
        ));

    form
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_concept_tags_card(
    s: &State,
    handle: &ProjectHandle,
    cfg: &CharacterDatasetConfig,
    id_base: &str,
    tips: bool,
    t: Theme,
    accent: Color,
    sem: SemanticColors,
) -> El {
    let id_add = id_base.to_owned();
    let id_apply = id_base.to_owned();
    let stage1_count = cfg
        .shots
        .iter()
        .filter(|sh| sh.stage == CharacterStage::Stage1Anchor)
        .count();
    let missing_fb_profiles = stage1_count < 8;

    let mut card = col()
        .key("char-concept-tags-card")
        .w_full()
        .padding(8.0)
        .gap(6.0)
        .radius(radius::MD)
        .fill(t.card.alpha(0.55))
        .border(1.0, t.card_border)
        .child(
            row()
                .key("char-concept-tags-header")
                .w_full()
                .flex_wrap()
                .justify_between()
                .items_center()
                .gap(6.0)
                .child(
                    text(format!(
                        "SIGNATURE ACCESSORIES & CONCEPT TAGS ({})",
                        cfg.concept_tags.len()
                    ))
                    .shrink()
                    .min_w(0.0)
                    .font(type_::SECTION)
                    .color(t.text_secondary)
                    .truncate(),
                )
                .child(tip(
                    char_secondary_btn(
                        "char-add-concept-tag",
                        "+ Add Concept Tag",
                        true,
                        t,
                        move |s| {
                            let mut new_tag_id = String::new();
                            mutate_char_cfg(s, &id_add, |c| {
                                new_tag_id = c.add_concept_tag();
                            });
                            if !new_tag_id.is_empty() {
                                s.expanded_concept_tags
                                    .insert(format!("{id_add}:{new_tag_id}"));
                                s.sync_simple_edits_from_selection();
                            }
                        },
                    ),
                    tips,
                    "Add a secondary LoRA trigger tag for a signature accessory, footwear, or garment (visual description goes only in prompts; captions emit only the trigger token)",
                )),
        );

    if cfg.concept_tags.is_empty() {
        card = card.child(
            text("Optional secondary LoRA triggers (e.g. `ohwx_boots`, `ohwx_jacket`, `ohwx_glasses`). Visual details steer generation prompts only while LoRA captions emit just the trigger token, with automatic untagged contrast shots to prevent bleed.")
                .key("char-concept-tags-empty")
                .max_w_full()
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        );
    } else {
        for (idx, tag) in cfg.concept_tags.iter().enumerate() {
            let tag_id = tag.id.clone();
            let expand_key = format!("{id_base}:{tag_id}");
            let is_expanded = s.expanded_concept_tags.contains(&expand_key);
            let (s1_tagged, s2_main, s2_detail, has_ref_lora, s2_contrast) =
                cfg.concept_tag_readiness(&tag_id);
            let s2_tagged = s2_main + s2_detail;
            let total_tagged_signal = s1_tagged + s2_tagged + usize::from(has_ref_lora);
            let ready = total_tagged_signal >= 6 && s2_contrast > 0;
            let cov_label = if s2_tagged == 0 && s1_tagged == 0 {
                "unassigned".to_owned()
            } else {
                let mut segs = Vec::new();
                if s1_tagged > 0 {
                    segs.push(format!("{s1_tagged} S1"));
                }
                segs.push(format!("{s2_main} S2"));
                if s2_detail > 0 {
                    segs.push(format!("{s2_detail} Detail"));
                }
                if has_ref_lora {
                    segs.push("1 Ref".to_owned());
                }
                segs.push(format!("{s2_contrast} Contrast"));
                segs.join(" · ")
            };
            let cov_color = if ready { sem.ok } else { sem.warn };

            let exp_key_click = expand_key.clone();
            let id_rm = id_base.to_owned();
            let tag_rm = tag_id.clone();

            let mut tag_box = col()
                .key(format!("char-tag-card-{tag_id}"))
                .w_full()
                .padding(7.0)
                .gap(6.0)
                .radius(radius::SM)
                .fill(t.card)
                .border(1.0, t.card_border)
                .child(
                    row()
                        .key(format!("char-tag-hdr-{tag_id}"))
                        .w_full()
                        .flex_wrap()
                        .justify_between()
                        .items_center()
                        .gap(6.0)
                        .child(
                            el().key(format!("char-tag-toggle-{tag_id}"))
                                .role("button")
                                .label(format!("Toggle concept tag {}", tag.display_name()))
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .shrink()
                                .min_w(0.0)
                                .on_press(move |s: &mut State| {
                                    if !s.expanded_concept_tags.remove(&exp_key_click) {
                                        s.expanded_concept_tags.insert(exp_key_click.clone());
                                    }
                                })
                                .child(
                                    row()
                                        .items_center()
                                        .gap(6.0)
                                        .child(
                                            text(if is_expanded { "v" } else { ">" })
                                                .font(type_::MONO_CAPTION)
                                                .color(t.text_secondary),
                                        )
                                        .child(
                                            text(tag.display_name())
                                                .font(type_::LABEL)
                                                .color(accent),
                                        )
                                        .child(status_badge(
                                            tag.scope.short_label(),
                                            t.text_secondary,
                                            t.control_track,
                                        ))
                                        .child(status_badge(
                                            &cov_label,
                                            cov_color,
                                            cov_color.alpha(0.14),
                                        )),
                                ),
                        )
                        .child(tip(
                            el().key(format!("char-tag-rm-{tag_id}"))
                                .role("button")
                                .label(format!("Remove concept tag {}", tag.display_name()))
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .px(6.0)
                                .py(2.0)
                                .radius(4.0)
                                .fill(t.control_track)
                                .hover_fill(sem.danger.alpha(0.20))
                                .on_press(move |s: &mut State| {
                                    mutate_char_cfg(s, &id_rm, |c| c.remove_concept_tag(&tag_rm));
                                    s.sync_simple_edits_from_selection();
                                })
                                .child(text("×").font(type_::MONO_CAPTION).color(t.text_secondary)),
                            tips,
                            "Remove this concept tag and clear it from all shots",
                        )),
                );

            if is_expanded {
                let mut body = col()
                    .key(format!("char-tag-body-{tag_id}"))
                    .w_full()
                    .gap(6.0);

                if let Some(ed) = s.simple_tuning.char_concept_tags.get(idx) {
                    body = body
                        .child(
                            row()
                                .key(format!("char-tag-tok-row-{tag_id}"))
                                .w_full()
                                .flex_wrap()
                                .items_center()
                                .gap(6.0)
                                .child(
                                    text("Trigger Token")
                                        .w(LABEL_W)
                                        .font(type_::LABEL)
                                        .color(t.text_secondary)
                                        .truncate(),
                                )
                                .child(
                                    text_input(&ed.trigger_token, type_::MONO_CAPTION)
                                        .key(format!("char-tag-tok-{tag_id}"))
                                        .label("Secondary LoRA trigger token")
                                        .grow(1.0)
                                        .min_w(120.0)
                                        .px(8.0)
                                        .py(4.0)
                                        .radius(radius::SM)
                                        .fill(t.card)
                                        .border(1.0, t.card_border)
                                        .color(t.text)
                                        .on_edit(move |s: &mut State| {
                                            if s.simple_tuning.char_concept_tags.len() <= idx {
                                                s.simple_tuning.char_concept_tags.resize_with(
                                                    idx + 1,
                                                    Default::default,
                                                );
                                            }
                                            &mut s.simple_tuning.char_concept_tags[idx]
                                                .trigger_token
                                        })
                                        .on_submit(|s: &mut State, _tx: &mut Tx| {
                                            s.autosave_simple_tuning_from_edits();
                                        }),
                                ),
                        )
                        .child(
                            row()
                                .key(format!("char-tag-vis-row-{tag_id}"))
                                .w_full()
                                .flex_wrap()
                                .items_center()
                                .gap(6.0)
                                .child(
                                    text("Visual Desc (Prompt)")
                                        .w(LABEL_W)
                                        .font(type_::LABEL)
                                        .color(t.text_secondary)
                                        .truncate(),
                                )
                                .child(tip(
                                    text_input(&ed.visual_description, type_::MONO_CAPTION)
                                        .key(format!("char-tag-vis-{tag_id}"))
                                        .label("Visual description injected into prompts only")
                                        .grow(1.0)
                                        .min_w(160.0)
                                        .px(8.0)
                                        .py(4.0)
                                        .radius(radius::SM)
                                        .fill(t.card)
                                        .border(1.0, t.card_border)
                                        .color(t.text)
                                        .on_edit(move |s: &mut State| {
                                            if s.simple_tuning.char_concept_tags.len() <= idx {
                                                s.simple_tuning.char_concept_tags.resize_with(
                                                    idx + 1,
                                                    Default::default,
                                                );
                                            }
                                            &mut s.simple_tuning.char_concept_tags[idx]
                                                .visual_description
                                        })
                                        .on_submit(|s: &mut State, _tx: &mut Tx| {
                                            s.autosave_simple_tuning_from_edits();
                                        }),
                                    tips,
                                    "Exact physical appearance injected ONLY into image generation prompts (never into LoRA captions so the trigger token absorbs the look)",
                                )),
                        )
                        .child(
                            row()
                                .key(format!("char-tag-cap-row-{tag_id}"))
                                .w_full()
                                .flex_wrap()
                                .items_center()
                                .gap(6.0)
                                .child(
                                    text("Caption Phrase")
                                        .w(LABEL_W)
                                        .font(type_::LABEL)
                                        .color(t.text_secondary)
                                        .truncate(),
                                )
                                .child(tip(
                                    text_input(&ed.caption_phrase, type_::MONO_CAPTION)
                                        .key(format!("char-tag-cap-{tag_id}"))
                                        .label("Anti-bleed LoRA caption phrase")
                                        .grow(1.0)
                                        .min_w(140.0)
                                        .px(8.0)
                                        .py(4.0)
                                        .radius(radius::SM)
                                        .fill(t.card)
                                        .border(1.0, t.card_border)
                                        .color(t.text)
                                        .on_edit(move |s: &mut State| {
                                            if s.simple_tuning.char_concept_tags.len() <= idx {
                                                s.simple_tuning.char_concept_tags.resize_with(
                                                    idx + 1,
                                                    Default::default,
                                                );
                                            }
                                            &mut s.simple_tuning.char_concept_tags[idx]
                                                .caption_phrase
                                        })
                                        .on_submit(|s: &mut State, _tx: &mut Tx| {
                                            s.autosave_simple_tuning_from_edits();
                                        }),
                                    tips,
                                    "Exact phrase emitted into LoRA training captions (recommended: include class noun, e.g. `wearing zqv9k boots` or `wearing vxk7r jacket`); avoid visual details here",
                                )),
                        );
                    if tag.overlaps_main_trigger(&cfg.trigger_word) {
                        body = body.child(
                            text(format!(
                                "Tip: `{}` shares a prefix with your main character trigger (`{}`). Using a disjoint rare token + class noun (e.g. `zqv9k` / `wearing zqv9k shoes`) separates much more cleanly in LoRA training.",
                                tag.trigger_token, cfg.trigger_word
                            ))
                            .key(format!("char-tag-overlap-tip-{tag_id}"))
                            .max_w_full()
                            .font(type_::MONO_CAPTION)
                            .color(sem.warn)
                            .wrap(),
                        );
                    }
                }

                let scope_pills: Vec<El> = ConceptVisibilityScope::ALL
                    .iter()
                    .map(|&sc| {
                        let id_sc = id_base.to_owned();
                        let tid_sc = tag_id.clone();
                        radio_pill(
                            format!("char-tag-scope-{tag_id}-{}", sc.id()),
                            sc.short_label().to_owned(),
                            sc.tooltip().to_owned(),
                            tag.scope == sc,
                            tips,
                            t,
                            accent,
                            move |s| {
                                mutate_char_cfg(s, &id_sc, |c| {
                                    if let Some(tg) =
                                        c.concept_tags.iter_mut().find(|x| x.id == tid_sc)
                                    {
                                        tg.scope = sc;
                                        c.plan_needs_rebuild = true;
                                    }
                                });
                            },
                        )
                    })
                    .collect();

                let id_cov = id_base.to_owned();
                let tid_cov = tag_id.clone();
                let id_s1 = id_base.to_owned();
                let tid_s1 = tag_id.clone();
                let id_ref = id_base.to_owned();
                let tid_ref = tag_id.clone();
                let id_ref_clr = id_base.to_owned();
                let tid_ref_clr = tag_id.clone();

                let ref_name = tag.reference_input.as_ref().map(|inp| match inp {
                    WorkInput::AssetFile { path, .. } => handle.project.asset_display_name(path),
                    WorkInput::OutputRef { output_id, .. } => handle
                        .project
                        .output_record_by_id(output_id)
                        .map(|r| handle.project.output_display_name(r))
                        .unwrap_or_else(|| output_id.clone()),
                    WorkInput::WorkItemOutput { work_item_id, .. } => work_item_id.clone(),
                });

                let mut ref_row = row()
                    .key(format!("char-tag-ref-row-{tag_id}"))
                    .w_full()
                    .flex_wrap()
                    .items_center()
                    .justify_between()
                    .gap(6.0)
                    .child(
                        text("Reference Photo")
                            .w(LABEL_W)
                            .font(type_::LABEL)
                            .color(t.text_secondary)
                            .truncate(),
                    );
                let mut ref_controls = row().items_center().flex_wrap().gap(5.0);
                if let Some(rname) = ref_name {
                    ref_controls = ref_controls
                        .child(
                            text(rname)
                                .font(type_::MONO_CAPTION)
                                .color(t.text)
                                .truncate(),
                        )
                        .child(
                            el().key(format!("char-tag-ref-clear-{tag_id}"))
                                .role("button")
                                .label("Clear concept reference photo")
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .px(8.0)
                                .py(4.0)
                                .radius(radius::SM)
                                .fill(t.control_track)
                                .hover_fill(t.hover)
                                .on_press(move |s: &mut State| {
                                    mutate_char_cfg(s, &id_ref_clr, |c| {
                                        if let Some(tg) =
                                            c.concept_tags.iter_mut().find(|x| x.id == tid_ref_clr)
                                        {
                                            tg.reference_input = None;
                                        }
                                    });
                                })
                                .child(text("Clear").font(type_::MONO_CAPTION).color(t.text)),
                        );
                } else {
                    ref_controls = ref_controls.child(tip(
                        el().key(format!("char-tag-ref-pick-{tag_id}"))
                            .role("button")
                            .label("Attach reference photo")
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .px(8.0)
                            .py(4.0)
                            .radius(radius::SM)
                            .fill(t.control_track)
                            .hover_fill(t.hover)
                            .on_press(move |s: &mut State, tx: &mut Tx| {
                                s.open_concept_tag_reference_file_picker(
                                    id_ref.clone(),
                                    tid_ref.clone(),
                                    tx,
                                );
                            })
                            .child(
                                text("+ Attach Photo...")
                                    .font(type_::MONO_CAPTION)
                                    .color(accent),
                            ),
                        tips,
                        "Optional reference photo of this accessory/garment — attached ONLY to shots tagged with this concept",
                    ));
                }
                ref_row = ref_row.child(ref_controls);

                body = body
                    .child(pill_row(
                        "Visibility",
                        "Which shot framing categories can visibly render this signature concept",
                        scope_pills,
                        tips,
                        t,
                    ))
                    .child({
                        let id_cov_def = id_base.to_owned();
                        let tid_cov_def = tag_id.clone();
                        let cov_out_of_range = !(0.25..=1.0).contains(&tag.target_coverage);
                        simple_slider_row(
                            &format!("char-tag-cov-{tag_id}"),
                            "Stage 2 Coverage",
                            "Fraction of eligible Stage 2 shots tagged with this concept (keep below 100% so untagged contrast shots prevent bleed into the main character trigger; 0% allowed in Advanced JSON for manual-only tagging)",
                            (tag.target_coverage * 100.0).round(),
                            25.0,
                            100.0,
                            5.0,
                            true,
                            (tag.target_coverage - 0.75).abs() < 0.005 && !cov_out_of_range,
                            cov_out_of_range,
                            "75%".to_owned(),
                            tips,
                            t,
                            accent,
                            move |s, v| {
                                let frac = (v / 100.0).clamp(0.25, 1.0);
                                mutate_char_cfg(s, &id_cov, |c| {
                                    if let Some(tg) =
                                        c.concept_tags.iter_mut().find(|x| x.id == tid_cov)
                                    {
                                        tg.target_coverage = frac;
                                        c.plan_needs_rebuild = true;
                                    }
                                });
                            },
                            Some(move |s: &mut State| {
                                mutate_char_cfg(s, &id_cov_def, |c| {
                                    if let Some(tg) =
                                        c.concept_tags.iter_mut().find(|x| x.id == tid_cov_def)
                                    {
                                        tg.target_coverage = 0.75;
                                        c.plan_needs_rebuild = true;
                                    }
                                });
                            }),
                        )
                    })
                    .child(tip(
                        row()
                            .key(format!("char-tag-s1-row-{tag_id}"))
                            .w_full()
                            .items_center()
                            .justify_between()
                            .gap(6.0)
                            .child(
                                text("Lock in Stage 1 Anchors")
                                    .w(LABEL_W)
                                    .font(type_::LABEL)
                                    .color(t.text_secondary)
                                    .truncate(),
                            )
                            .child(
                                el().key(format!("char-tag-s1-{tag_id}"))
                                    .role("switch")
                                    .checked(tag.anchor_in_stage1)
                                    .label("Lock in Stage 1 Anchors")
                                    .focusable(true)
                                    .cursor(Cursor::Pointer)
                                    .px(8.0)
                                    .py(3.0)
                                    .radius(radius::SM)
                                    .fill(if tag.anchor_in_stage1 {
                                        accent
                                    } else {
                                        t.control_track
                                    })
                                    .hover_fill(if tag.anchor_in_stage1 {
                                        accent
                                    } else {
                                        t.hover
                                    })
                                    .on_press(move |s: &mut State| {
                                        mutate_char_cfg(s, &id_s1, |c| {
                                            if let Some(tg) =
                                                c.concept_tags.iter_mut().find(|x| x.id == tid_s1)
                                            {
                                                tg.anchor_in_stage1 = !tg.anchor_in_stage1;
                                                c.plan_needs_rebuild = true;
                                            }
                                        });
                                    })
                                    .child(
                                        text(if tag.anchor_in_stage1 { "ON" } else { "OFF" })
                                            .font(type_::MONO_CAPTION)
                                            .color(if tag.anchor_in_stage1 {
                                                Color::WHITE
                                            } else {
                                                t.text_secondary
                                            }),
                                    ),
                            ),
                        tips,
                        "Include this item on matching Stage 1 studio anchors (e.g. Full-Body Front & Left/Right Profiles) so promoted anchors keep it visually identical across Stage 2",
                    ))
                    .child(ref_row);

                if tag.reference_input.is_some() {
                    let id_inc_ref = id_base.to_owned();
                    let tid_inc_ref = tag_id.clone();
                    body = body.child(tip(
                        row()
                            .key(format!("char-tag-lora-ref-row-{tag_id}"))
                            .w_full()
                            .items_center()
                            .justify_between()
                            .gap(6.0)
                            .child(
                                text("Include Ref in LoRA")
                                    .w(LABEL_W)
                                    .font(type_::LABEL)
                                    .color(t.text_secondary)
                                    .truncate(),
                            )
                            .child(
                                el().key(format!("char-tag-lora-ref-{tag_id}"))
                                    .role("switch")
                                    .checked(tag.include_ref_in_lora)
                                    .label("Include concept reference photo in LoRA dataset")
                                    .focusable(true)
                                    .cursor(Cursor::Pointer)
                                    .px(8.0)
                                    .py(3.0)
                                    .radius(radius::SM)
                                    .fill(if tag.include_ref_in_lora {
                                        accent
                                    } else {
                                        t.control_track
                                    })
                                    .hover_fill(if tag.include_ref_in_lora {
                                        accent
                                    } else {
                                        t.hover
                                    })
                                    .on_press(move |s: &mut State| {
                                        mutate_char_cfg(s, &id_inc_ref, |c| {
                                            if let Some(tg) = c
                                                .concept_tags
                                                .iter_mut()
                                                .find(|x| x.id == tid_inc_ref)
                                            {
                                                tg.include_ref_in_lora = !tg.include_ref_in_lora;
                                            }
                                        });
                                    })
                                    .child(
                                        text(if tag.include_ref_in_lora { "ON" } else { "OFF" })
                                            .font(type_::MONO_CAPTION)
                                            .color(if tag.include_ref_in_lora {
                                                Color::WHITE
                                            } else {
                                                t.text_secondary
                                            }),
                                    ),
                            ),
                        tips,
                        "Export this reference photo into + LoRA as a clean close-up product sample captioned with ONLY this concept's trigger (never the main character trigger) to dramatically boost fine accessory detail",
                    ));
                }

                if s1_tagged > 0 || s2_tagged > 0 || has_ref_lora {
                    let note = if s2_contrast == 0 {
                        format!(
                            "Warning: 0 untagged contrast shots ({cov_label}) — lower coverage below 100% so `{}` stays disentangled from the main trigger.",
                            tag.display_name()
                        )
                    } else if total_tagged_signal < 6 {
                        format!(
                            "Low tagged sample count ({cov_label}) — use Rewrite All Shots (LLM) or attach a Ref Photo to add detail & full-body coverage (>= 6 tagged samples recommended for reliable LoRA convergence)."
                        )
                    } else {
                        format!("Training readiness: {cov_label} (balanced for LoRA training).")
                    };
                    body = body.child(
                        text(note)
                            .key(format!("char-tag-note-{tag_id}"))
                            .max_w_full()
                            .font(type_::MONO_CAPTION)
                            .color(if !ready { sem.warn } else { t.text_secondary })
                            .wrap(),
                    );
                }

                tag_box = tag_box.child(body);
            }
            card = card.child(tag_box);
        }
    }

    if !cfg.concept_tags.is_empty() || missing_fb_profiles {
        let status_msg = if cfg.plan_needs_rebuild {
            "Concept tags changed — click Apply Tags to assign tagged & contrast shots (preserves existing candidates)."
        } else if missing_fb_profiles {
            "This project uses legacy 6-anchor Stage 1 — click Upgrade Plan to add Full-Body Left & Right Profile anchors."
        } else {
            "Re-distribute concept tags evenly across eligible shots anytime (preserves existing candidates)."
        };
        let btn_label = if missing_fb_profiles && cfg.concept_tags.is_empty() {
            "Add Full-Body Profile Anchors"
        } else if cfg.plan_needs_rebuild {
            "Apply Tags to Shot Plan"
        } else {
            "Re-Assign Tags to Shots"
        };
        card = card.child(
            row()
                .key("char-plan-rebuild-bar")
                .w_full()
                .flex_wrap()
                .justify_between()
                .items_center()
                .gap(6.0)
                .pt(2.0)
                .child(
                    text(status_msg)
                        .shrink()
                        .min_w(0.0)
                        .font(type_::MONO_CAPTION)
                        .color(if cfg.plan_needs_rebuild {
                            sem.warn
                        } else {
                            t.text_secondary
                        })
                        .wrap(),
                )
                .child(tip(
                    el().key("char-apply-plan-tags")
                        .role("button")
                        .label(btn_label)
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(9.0)
                        .py(4.0)
                        .radius(radius::SM)
                        .fill(if cfg.plan_needs_rebuild {
                            accent
                        } else {
                            t.control_track
                        })
                        .hover_fill(if cfg.plan_needs_rebuild {
                            accent
                        } else {
                            t.hover
                        })
                        .on_press(move |s: &mut State| {
                            s.autosave_simple_tuning_from_edits();
                            mutate_char_cfg(s, &id_apply, |c| {
                                c.assign_concept_tags_to_shots();
                            });
                            s.status_text =
                                "Updated shot plan with full-body profile anchors & concept tags"
                                    .to_owned();
                        })
                        .child(
                            text(btn_label)
                                .font(type_::MONO_CAPTION)
                                .color(if cfg.plan_needs_rebuild {
                                    Color::WHITE
                                } else {
                                    t.text
                                }),
                        ),
                    tips,
                    "Non-destructively ensures all 8 Stage 1 anchors exist and distributes active concept tags + contrast shots across eligible angles without deleting existing candidates",
                )),
        );
    }

    card
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_model_tuning_card(
    s: &State,
    item: &WorkItem,
    cfg: &CharacterDatasetConfig,
    id_base: &str,
    profile: CharacterModelProfile,
    tips: bool,
    t: Theme,
    accent: Color,
    sem: SemanticColors,
) -> El {
    let caps = item.adapter.capabilities(&item.model_id);
    let expanded = s.char_model_tuning_expanded;
    let cur_steps = item.tuning.steps;
    let cur_ref_dim = item
        .tuning
        .max_reference_dim
        .unwrap_or(profile.default_max_ref_dim);
    let eff_neg = cfg.effective_negative_prompt(item.adapter, &item.model_id);

    let mut summary_parts = vec![
        profile.profile_label.to_owned(),
        format!("{cur_steps} steps"),
    ];
    if caps.uses_guidance_scale
        && let Some(g) = item.tuning.guidance_scale.or(profile.default_guidance)
    {
        summary_parts.push(format!("CFG {g:.1}"));
    }
    summary_parts.push(format!("{cur_ref_dim}px refs"));
    if profile.supports_negative {
        summary_parts.push(if eff_neg.is_empty() {
            "Neg OFF".to_owned()
        } else {
            "Neg ON".to_owned()
        });
    }

    let mut card = col()
        .key("char-model-tuning-card")
        .w_full()
        .padding(8.0)
        .gap(6.0)
        .radius(radius::MD)
        .fill(t.card.alpha(0.55))
        .border(1.0, t.card_border)
        .child(
            el().key("char-model-tuning-toggle")
                .role("button")
                .label("Toggle model generation tuning")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .w_full()
                .on_press(|s: &mut State| {
                    s.char_model_tuning_expanded = !s.char_model_tuning_expanded;
                })
                .child(
                    row()
                        .w_full()
                        .flex_wrap()
                        .justify_between()
                        .items_center()
                        .gap(6.0)
                        .child(
                            row()
                                .items_center()
                                .gap(6.0)
                                .child(
                                    text(if expanded { "v" } else { ">" })
                                        .font(type_::MONO_CAPTION)
                                        .color(t.text_secondary),
                                )
                                .child(
                                    text("MODEL GENERATION TUNING")
                                        .font(type_::SECTION)
                                        .color(t.text_secondary),
                                ),
                        )
                        .child(
                            text(summary_parts.join(" · "))
                                .shrink()
                                .min_w(0.0)
                                .font(type_::MONO_CAPTION)
                                .color(accent)
                                .truncate(),
                        ),
                ),
        );

    if expanded {
        let (s_min, s_max, _) =
            crate::workspace::steps_range_for_model(item.adapter, &item.model_id);
        let s_def = profile.default_steps;
        let id_steps = id_base.to_owned();
        let id_steps_def = id_base.to_owned();
        let mut body = col()
            .key("char-model-tuning-body")
            .w_full()
            .gap(6.0)
            .child(
                text(profile.tuning_note)
                    .max_w_full()
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary)
                    .wrap(),
            )
            .child(simple_slider_row(
                "char-mt-steps",
                "Steps",
                "Denoising steps used when queuing Character Studio shots for the selected model",
                cur_steps as f32,
                s_min as f32,
                s_max as f32,
                1.0,
                true,
                cur_steps == s_def,
                cur_steps < s_min || cur_steps > s_max,
                format!("{s_def}"),
                tips,
                t,
                accent,
                move |s, v| {
                    let st = v.round().max(1.0) as u32;
                    s.mutate_work_item_autosave(&id_steps, |wi| wi.tuning.steps = st);
                },
                Some(move |s: &mut State| {
                    s.mutate_work_item_autosave(&id_steps_def, |wi| wi.tuning.steps = s_def);
                }),
            ));

        if caps.uses_guidance_scale {
            let (g_min, g_max, g_fallback) =
                crate::workspace::guidance_range_for_model(item.adapter, &item.model_id);
            let g_def = profile.default_guidance.unwrap_or(g_fallback);
            let cur_g = item.tuning.guidance_scale.unwrap_or(g_def);
            let id_g = id_base.to_owned();
            let id_g_def = id_base.to_owned();
            body = body.child(simple_slider_row(
                "char-mt-guidance",
                "Guidance Scale",
                "CFG guidance scale used on Character Studio shots",
                cur_g,
                g_min,
                g_max,
                0.1,
                false,
                (cur_g - g_def).abs() < 0.05,
                cur_g < g_min || cur_g > g_max,
                format!("{g_def:.1}"),
                tips,
                t,
                accent,
                move |s, v| {
                    let g = crate::workspace::round_tenth(v);
                    s.mutate_work_item_autosave(&id_g, |wi| wi.tuning.guidance_scale = Some(g));
                },
                Some(move |s: &mut State| {
                    s.mutate_work_item_autosave(&id_g_def, |wi| {
                        wi.tuning.guidance_scale = Some(g_def);
                    });
                }),
            ));
        }

        let ref_pills: Vec<El> = [768u32, 1024, 1536]
            .iter()
            .map(|&dim| {
                let id_d = id_base.to_owned();
                radio_pill(
                    format!("char-mt-refdim-{dim}"),
                    format!("{dim}px"),
                    format!(
                        "Cap Hero & Stage 1 anchor reference images to {dim} px (1024 px recommended for fine hair & facial detail)"
                    ),
                    cur_ref_dim == dim,
                    tips,
                    t,
                    accent,
                    move |s| {
                        s.mutate_work_item_autosave(&id_d, |wi| {
                            wi.tuning.max_reference_dim = Some(dim);
                        });
                    },
                )
            })
            .collect();
        body = body.child(pill_row(
            "Max Ref Dim",
            "Maximum pixel edge of Hero & promoted anchor references passed to the model",
            ref_pills,
            tips,
            t,
        ));

        if profile.supports_negative {
            let id_neg_def = id_base.to_owned();
            let is_default_neg = cfg.negative_prompt_override.is_none();
            body = body.child(
                row()
                    .key("char-mt-neg-row")
                    .w_full()
                    .flex_wrap()
                    .items_center()
                    .gap(6.0)
                    .child(
                        text("Negative Prompt")
                            .w(LABEL_W)
                            .font(type_::LABEL)
                            .color(t.text_secondary)
                            .truncate(),
                    )
                    .child(tip(
                        text_input(&s.simple_tuning.char_negative_prompt, type_::MONO_CAPTION)
                            .key("char-mt-neg-input")
                            .label("Character shot negative prompt")
                            .grow(1.0)
                            .min_w(160.0)
                            .px(8.0)
                            .py(4.0)
                            .radius(radius::SM)
                            .fill(t.card)
                            .border(1.0, t.card_border)
                            .color(t.text)
                            .on_edit(|s: &mut State| &mut s.simple_tuning.char_negative_prompt)
                            .on_submit(|s: &mut State, _tx: &mut Tx| {
                                s.autosave_simple_tuning_from_edits();
                            }),
                        tips,
                        "Negative prompt forwarded to every Character Studio shot on undistilled CFG models (clear to disable, or click Default for model-tuned anti-clumping defaults)",
                    ))
                    .child(char_secondary_btn(
                        "char-mt-neg-default",
                        if is_default_neg { "Default ✓" } else { "Default" },
                        !is_default_neg,
                        t,
                        move |s| {
                            mutate_char_cfg(s, &id_neg_def, |c| {
                                c.negative_prompt_override = None;
                            });
                            s.sync_simple_edits_from_selection();
                        },
                    )),
            );
        } else {
            body = body.child(
                text(format!(
                    "{} is distilled / CFG-free — negative prompts are automatically omitted.",
                    profile.profile_label
                ))
                .max_w_full()
                .font(type_::MONO_CAPTION)
                .color(sem.ok.alpha(0.85))
                .wrap(),
            );
        }

        card = card.child(body);
    }

    card
}
