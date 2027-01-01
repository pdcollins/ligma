//! Dedicated Simple Tuning form for generalized `+LoRA` (`WorkItemKind::LoraTrain`) work items.

use std::path::PathBuf;

use rune::tok::{Theme, radius, type_};
use rune::{Color, Cursor, El, PayloadHoverPhase, ScrollSpec, Tx, col, el, hairline, row, text};

use crate::project::{
    InputRole, LoraLrScheduler, LoraOptimizer, LoraTargetPreset, LoraTimestepSampling,
    LoraTrainConfig, LoraTrainPreset, WorkInput, WorkItemKind, is_image_path,
};
use crate::ui::widgets::{
    pill_row as shared_pill_row, radio_pill, secondary_button_tx, section_header_with_help,
    simple_field_row, simple_slider_row, simple_toggle_row, tip,
};
use crate::workspace::TreeSelection;
use crate::{DragHoverTarget, LigmaDragItem, State};

const LABEL_W: f32 = 108.0;

fn mutate_lora_train(s: &mut State, item_id: &str, f: impl FnOnce(&mut LoraTrainConfig)) {
    s.mutate_work_item_autosave(item_id, |wi| {
        f(&mut wi.tuning.lora_train);
        wi.tuning.lora_train.sanitize();
        wi.tuning.steps = wi.tuning.lora_train.steps;
    });
}

fn pill_row(
    label: &'static str,
    tooltip: &'static str,
    pills: Vec<El>,
    tips: bool,
    t: Theme,
) -> El {
    shared_pill_row(label, LABEL_W, tooltip, pills, tips, t)
}

pub(super) fn simple_lora_train_view(s: &State, item_id: &str, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let dark = s.config.dark_mode;
    let sem = crate::ui::widgets::semantic_colors(dark);
    let warn = sem.warn;
    let danger = sem.danger;
    let Some(handle) = &s.active_project else {
        return col();
    };
    let Some(item) = handle.project.work_items.iter().find(|w| w.id == item_id) else {
        return col();
    };
    let lt = &item.tuning.lora_train;
    let id_base = item.id.clone();
    let vision_ready = handle.project.system.vision_llm.enabled
        && !handle.project.system.vision_llm.model_id.trim().is_empty();
    let is_distilled = crate::models::is_lora_train_distilled_checkpoint(&item.model_id);
    let eff_phrase = lt.effective_trigger_phrase();

    let mut form = col()
        .key(format!("simple-lora-train-config-{}", item.id))
        .grow(1.0)
        .w_full()
        .min_h(0.0)
        .scroll(ScrollSpec::default())
        .padding(12.0)
        .gap(10.0)
        .child(section_header_with_help(
            "LORA TRAINING (LORA)",
            "loras",
            "Open Knowledge Base: LoRA Adapters & Built-In LoRA Training",
            tips,
            t,
            accent,
        ))
        .child(tip(
            row()
                .key("lt-model-locked")
                .w_full()
                .items_center()
                .justify_between()
                .gap(8.0)
                .child(
                    text("Base Model")
                        .w(LABEL_W)
                        .font(type_::LABEL)
                        .color(t.text_secondary),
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
                            text(item.model_id.clone())
                                .shrink()
                                .min_w(0.0)
                                .font(type_::MONO_CAPTION)
                                .color(t.text)
                                .truncate(),
                        )
                        .child(
                            text(crate::models::lora_train_family_label(&item.model_id))
                                .shrink()
                                .min_w(0.0)
                                .font(type_::MONO_CAPTION)
                                .color(accent)
                                .truncate(),
                        ),
                ),
            tips,
            "Target base model for LoRA training. Switch checkpoints from the work item's Model dropdown above (supports FLUX.2-klein, FLUX.1, Z-Image, Qwen-Image, and SDXL).",
        ));

    if is_distilled {
        form = form.child(
            col()
                .key("lt-distilled-notice")
                .w_full()
                .padding(8.0)
                .radius(radius::SM)
                .fill(warn.alpha(0.12))
                .border(1.0, warn.alpha(0.45))
                .child(
                    text("Tip: This checkpoint is step-distilled. For strongest likeness and stability, train on an undistilled base checkpoint (e.g. FLUX.2-klein-base-9B/4B, FLUX.1-dev, Z-Image, Qwen-Image, or SDXL base) — the trained LoRA still loads cleanly onto distilled variants.")
                        .max_w_full()
                        .font(type_::MONO_CAPTION)
                        .color(t.text)
                        .wrap(),
                ),
        );
    }

    // 1. Training Preset pills
    let preset_pills: Vec<El> = LoraTrainPreset::ALL
        .iter()
        .map(|&preset| {
            let id_p = id_base.clone();
            radio_pill(
                format!("lt-preset-{}", preset.id()),
                preset.short_label().to_owned(),
                format!("{} — {}", preset.label(), preset.tooltip()),
                lt.preset == preset,
                tips,
                t,
                accent,
                move |s| {
                    mutate_lora_train(s, &id_p, |cfg| cfg.apply_preset(preset));
                    s.sync_simple_edits_from_selection();
                },
            )
        })
        .collect();
    form = form.child(pill_row(
        "Training Goal",
        "Applies recommended rank, steps, learning rate, face cropping, and Vision auto-captioning rules for this use case (keeps your trigger word)",
        preset_pills,
        tips,
        t,
    ));

    // 2. Trigger & Captioning section
    let id_auto_cap = id_base.clone();
    form = form
        .child(hairline(t.separator))
        .child(
            text("TRIGGER & CAPTIONING")
                .font(type_::SECTION)
                .color(t.text_secondary),
        )
        .child(simple_field_row(
            "lt-trigger-word",
            "Trigger Word",
            "Unique rare token (e.g. `ohwx`, `sks`, `mira9k`) bound to your character, style, or object and embedded into the output .safetensors metadata",
            &s.simple_tuning.lora_trigger_word,
            "ohwx",
            tips,
            t,
            |s| &mut s.simple_tuning.lora_trigger_word,
        ))
        .child(simple_field_row(
            "lt-class-token",
            "Class Token",
            "Optional class noun paired with the trigger word (e.g. `woman`, `person`, `style`, `jacket`) so the base model's prior anchors cleanly",
            &s.simple_tuning.lora_class_token,
            lt.preset.default_class_token(),
            tips,
            t,
            |s| &mut s.simple_tuning.lora_class_token,
        ))
        .child(
            row()
                .w_full()
                .items_center()
                .justify_between()
                .gap(8.0)
                .child(
                    text("Effective Trigger")
                        .w(LABEL_W)
                        .font(type_::LABEL)
                        .color(t.text_secondary),
                )
                .child(
                    text(if eff_phrase.is_empty() {
                        "(none — set a trigger word above)".to_owned()
                    } else {
                        eff_phrase.clone()
                    })
                    .grow(1.0)
                    .min_w(0.0)
                    .font(type_::MONO_CAPTION)
                    .color(if eff_phrase.is_empty() { warn } else { accent })
                    .truncate(),
                ),
        );
    if !lt.secondary_triggers.is_empty() {
        form = form.child(
            row()
                .key("lt-secondary-triggers-row")
                .w_full()
                .items_center()
                .justify_between()
                .gap(8.0)
                .child(
                    text("Concept Triggers")
                        .w(LABEL_W)
                        .font(type_::LABEL)
                        .color(t.text_secondary),
                )
                .child(
                    text(lt.secondary_triggers.join(" · "))
                        .grow(1.0)
                        .min_w(0.0)
                        .font(type_::MONO_CAPTION)
                        .color(accent)
                        .wrap(),
                ),
        );
        if !lt.aspect_bucketing && lt.face_aware_crop {
            form = form.child(
                col()
                    .key("lt-crop-accessory-warn")
                    .w_full()
                    .padding(8.0)
                    .radius(radius::SM)
                    .fill(warn.alpha(0.12))
                    .border(1.0, warn.alpha(0.45))
                    .child(
                        text("Warning: Aspect Bucketing is OFF while Face-Aware Crop is ON. Square face-centered cropping will chop footwear and lower-body accessories out of full-body images — enable Aspect Bucketing below.")
                            .max_w_full()
                            .font(type_::MONO_CAPTION)
                            .color(warn)
                            .wrap(),
                    ),
            );
        }
    }
    form = form
        .child(simple_toggle_row(
            "lt-auto-caption",
            "lt-auto-caption-knob",
            "Vision Auto-Caption",
            "When enabled (with Vision LLM configured in System Config), Phase 0 automatically writes preset-aware captions for uncaptioned training images before training begins",
            lt.auto_caption_with_vision,
            tips,
            t,
            accent,
            move |s| {
                mutate_lora_train(s, &id_auto_cap, |cfg| {
                    cfg.auto_caption_with_vision = !cfg.auto_caption_with_vision;
                });
            },
        ))
        .child(simple_field_row(
            "lt-default-caption",
            "Fallback Caption",
            "Optional fallback caption used when an image has no per-image caption or sibling .txt file and Vision auto-captioning is off",
            &s.simple_tuning.lora_default_caption,
            "Auto from trigger word + class",
            tips,
            t,
            |s| &mut s.simple_tuning.lora_default_caption,
        ));

    // 3. Training Dataset card (drag & drop + multi-file browse + per-image captions)
    let drop_target = DragHoverTarget::WorkItemRefs(item.id.clone());
    let drop_p = drop_target.clone();
    let drop_f = drop_target.clone();
    let hovered = s.drag_hover_target.as_ref() == Some(&drop_target);
    let id_drop_in = id_base.clone();
    let id_drop_os = id_base.clone();
    let id_browse = id_base.clone();

    let mut dataset_card = col()
        .key("lt-dataset-dropzone")
        .w_full()
        .gap(6.0)
        .padding(if hovered { 8.0 } else { 6.0 })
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
                .justify_between()
                .items_center()
                .gap(6.0)
                .child(
                    text(format!("TRAINING DATASET ({})", item.inputs.len()))
                        .font(type_::SECTION)
                        .color(t.text_secondary),
                )
                .child(secondary_button_tx(
                    "lt-browse-images",
                    "+ Add Images...",
                    t,
                    accent,
                    move |s: &mut State, tx| s.open_reference_file_picker(id_browse.clone(), tx),
                )),
        );

    if item.inputs.is_empty() {
        dataset_card = dataset_card.child(
            text("Drag training images here from Assets, Outputs, OS file browser (multi-select supported), or upstream Image work items. Aim for 10–30 varied angles, expressions, and lighting conditions for characters.")
                .max_w_full()
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        );
    } else {
        let mut list_col = col().w_full().gap(4.0);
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
                WorkInput::WorkItemOutput { work_item_id, .. } => {
                    let up_name = handle
                        .project
                        .work_items
                        .iter()
                        .find(|w| w.id == *work_item_id)
                        .map(|w| w.name.as_str())
                        .unwrap_or(work_item_id.as_str());
                    format!("Upstream: {up_name}")
                }
            };
            let cap = item.input_description(inp_idx).trim();
            let cap_preview = if !cap.is_empty() {
                cap.to_owned()
            } else if lt.auto_caption_with_vision && vision_ready {
                "(auto-captioned by Vision LLM on queue)".to_owned()
            } else if !lt.default_caption.trim().is_empty() {
                format!("(fallback: {})", lt.default_caption.trim())
            } else {
                format!(
                    "(fallback: {})",
                    if eff_phrase.is_empty() {
                        "default"
                    } else {
                        eff_phrase.as_str()
                    }
                )
            };

            let id_sel = id_base.clone();
            let id_desc = id_base.clone();
            let id_rm = id_base.clone();
            let can_describe = vision_ready && !matches!(inp, WorkInput::WorkItemOutput { .. });

            let mut row_actions = row().items_center().gap(4.0);
            if can_describe {
                row_actions = row_actions.child(tip(
                    el().key(format!("lt-desc-input-{inp_idx}"))
                        .role("button")
                        .label(format!("Caption image {} with Vision LLM", inp_idx + 1))
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(6.0)
                        .py(2.0)
                        .radius(4.0)
                        .fill(accent.alpha(0.16))
                        .hover_fill(accent.alpha(0.28))
                        .on_press(move |s: &mut State| {
                            s.spawn_describe_reference(id_desc.clone(), inp_idx);
                        })
                        .child(text("Caption").font(type_::MONO_CAPTION).color(accent)),
                    tips,
                    "Generate a preset-aware LoRA training caption for this image using Vision LLM",
                ));
            }
            row_actions = row_actions.child(tip(
                el().key(format!("lt-rm-input-{inp_idx}"))
                    .role("button")
                    .label("Remove training image")
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .size(18.0, 18.0)
                    .radius(4.0)
                    .center()
                    .hover_fill(danger.alpha(0.25))
                    .on_press(move |s: &mut State| {
                        s.mutate_work_item_autosave(&id_rm, |wi| {
                            wi.remove_input(inp_idx);
                        });
                        s.spawn_prune_provenance_and_rescan();
                    })
                    .child(text("x").font(type_::MONO_CAPTION).color(t.text_secondary)),
                tips,
                "Remove this image from the training dataset",
            ));

            list_col = list_col.child(
                col()
                    .w_full()
                    .px(8.0)
                    .py(5.0)
                    .gap(2.0)
                    .radius(radius::SM)
                    .fill(t.bg.alpha(0.55))
                    .border(1.0, t.card_border)
                    .child(
                        row()
                            .w_full()
                            .items_center()
                            .justify_between()
                            .gap(6.0)
                            .child(
                                el().key(format!("lt-open-input-{inp_idx}"))
                                    .role("button")
                                    .label(format!("Edit caption for {name}"))
                                    .focusable(true)
                                    .cursor(Cursor::Pointer)
                                    .grow(1.0)
                                    .min_w(0.0)
                                    .on_press(move |s: &mut State| {
                                        s.expanded_items.insert(id_sel.clone());
                                        s.select_tree_node(TreeSelection::WorkItemInput {
                                            work_item_id: id_sel.clone(),
                                            input_idx: inp_idx,
                                        });
                                    })
                                    .child(
                                        text(format!("#{} {name}", inp_idx + 1))
                                            .shrink()
                                            .min_w(0.0)
                                            .font(type_::MONO_CAPTION)
                                            .color(t.text)
                                            .truncate(),
                                    ),
                            )
                            .child(row_actions),
                    )
                    .child(
                        text(cap_preview)
                            .max_w_full()
                            .font(type_::MONO_CAPTION)
                            .color(if cap.is_empty() {
                                t.text_secondary
                            } else {
                                t.text.alpha(0.85)
                            })
                            .truncate(),
                    ),
            );
        }
        dataset_card = dataset_card.child(list_col);
    }

    // Quick upstream Image work item chainer buttons (great for synthetic character sheet DAGs!)
    let upstream_img_items: Vec<(String, String)> = handle
        .project
        .work_items
        .iter()
        .filter(|w| {
            w.id != item.id
                && w.kind == WorkItemKind::ImageGenerate
                && !item.inputs.iter().any(|inp| {
                    matches!(
                        inp,
                        WorkInput::WorkItemOutput { work_item_id, .. } if work_item_id == &w.id
                    )
                })
        })
        .map(|w| (w.id.clone(), w.name.clone()))
        .collect();
    if !upstream_img_items.is_empty() {
        let mut chain_row = row().w_full().flex_wrap().items_center().gap(4.0).child(
            text("Chain Image item:")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary),
        );
        for (up_id, up_name) in upstream_img_items.into_iter().take(6) {
            let id_target = id_base.clone();
            let uid = up_id.clone();
            chain_row = chain_row.child(tip(
                el().key(format!("lt-chain-up-{up_id}"))
                    .role("button")
                    .label(format!("Chain {up_name} as training image"))
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .px(7.0)
                    .py(2.0)
                    .radius(4.0)
                    .fill(t.control_track)
                    .hover_fill(accent.alpha(0.22))
                    .on_press(move |s: &mut State| {
                        let uid2 = uid.clone();
                        s.mutate_work_item_autosave(&id_target, |wi| {
                            wi.inputs.push(WorkInput::WorkItemOutput {
                                work_item_id: uid2,
                                role: InputRole::TrainingSample,
                            });
                        });
                    })
                    .child(
                        text(format!("+ {up_name}"))
                            .font(type_::MONO_CAPTION)
                            .color(t.text),
                    ),
                tips,
                "Chain this upstream Image work item's output directly into the LoRA training dataset",
            ));
        }
        dataset_card = dataset_card.child(chain_row);
    }

    form = form.child(dataset_card);

    // 4. Preprocessing section
    let res_pills: Vec<El> = [512u32, 768, 1024]
        .iter()
        .map(|&res| {
            let id_r = id_base.clone();
            radio_pill(
                format!("lt-res-{res}"),
                format!("{res} px"),
                format!("Target bucket area edge ({res}×{res} equivalent, aligned to 16 px). 768 px is the VRAM sweet spot; 1024 px captures maximum fine detail."),
                lt.resolution == res,
                tips,
                t,
                accent,
                move |s| mutate_lora_train(s, &id_r, |c| c.resolution = res),
            )
        })
        .collect();
    let id_bkt = id_base.clone();
    let id_face = id_base.clone();
    let id_flip = id_base.clone();
    form = form
        .child(hairline(t.separator))
        .child(
            text("DATASET PREPROCESSING")
                .font(type_::SECTION)
                .color(t.text_secondary),
        )
        .child(pill_row(
            "Resolution",
            "Target pixel resolution for dataset buckets (snapped to 16 px). Lower resolution reduces VRAM and speeds up training.",
            res_pills,
            tips,
            t,
        ))
        .child(simple_toggle_row(
            "lt-aspect-bucketing",
            "lt-aspect-bucketing-knob",
            "Aspect Bucketing",
            "Preserves portrait and landscape aspect ratios in 16 px-aligned buckets instead of squashing all images to squares",
            lt.aspect_bucketing,
            tips,
            t,
            accent,
            move |s| mutate_lora_train(s, &id_bkt, |c| c.aspect_bucketing = !c.aspect_bucketing),
        ))
        .child(simple_toggle_row(
            "lt-face-crop",
            "lt-face-crop-knob",
            "Face-Aware Crop",
            "Anchors bucket crops around detected faces (OpenCV YuNet/Haar) so portraits never clip heads or eyes",
            lt.face_aware_crop,
            tips,
            t,
            accent,
            move |s| mutate_lora_train(s, &id_face, |c| c.face_aware_crop = !c.face_aware_crop),
        ))
        .child(simple_toggle_row(
            "lt-random-flip",
            "lt-random-flip-knob",
            "Horizontal Flip",
            "Includes horizontally mirrored copies during caching (keep off for asymmetric facial marks, scars, or logos)",
            lt.random_flip,
            tips,
            t,
            accent,
            move |s| mutate_lora_train(s, &id_flip, |c| c.random_flip = !c.random_flip),
        ));

    // 5. LoRA Architecture & Training Schedule
    let rank_pills: Vec<El> = [8u32, 16, 32, 64]
        .iter()
        .map(|&r| {
            let id_rk = id_base.clone();
            radio_pill(
                format!("lt-rank-{r}"),
                format!("r={r}"),
                format!("LoRA rank {r}. 16 is ideal for most characters/objects; 32–64 gives more capacity for complex art styles."),
                lt.rank == r,
                tips,
                t,
                accent,
                move |s| {
                    mutate_lora_train(s, &id_rk, |c| {
                        let sync_alpha = c.alpha == c.rank;
                        c.rank = r;
                        if sync_alpha {
                            c.alpha = r;
                        }
                    });
                },
            )
        })
        .collect();
    let alpha_opts: Vec<(u32, String)> = vec![
        (
            (lt.rank / 2).max(1),
            format!("{} (r/2)", (lt.rank / 2).max(1)),
        ),
        (lt.rank, format!("{} (r)", lt.rank)),
        (lt.rank * 2, format!("{} (2r)", lt.rank * 2)),
    ];
    let alpha_pills: Vec<El> = alpha_opts
        .into_iter()
        .map(|(a, lbl)| {
            let id_a = id_base.clone();
            radio_pill(
                format!("lt-alpha-{a}"),
                lbl,
                "LoRA scaling alpha (alpha / rank sets effective adapter update scale; alpha == rank is standard)".to_owned(),
                lt.alpha == a,
                tips,
                t,
                accent,
                move |s| mutate_lora_train(s, &id_a, |c| c.alpha = a),
            )
        })
        .collect();
    let target_pills: Vec<El> = LoraTargetPreset::ALL
        .iter()
        .map(|&tp| {
            let id_tp = id_base.clone();
            radio_pill(
                format!("lt-target-{}", tp.id()),
                tp.short_label().to_owned(),
                format!("{} — {}", tp.label(), tp.tooltip()),
                lt.target_preset == tp,
                tips,
                t,
                accent,
                move |s| mutate_lora_train(s, &id_tp, |c| c.target_preset = tp),
            )
        })
        .collect();

    let id_steps_set = id_base.clone();
    let id_steps_def = id_base.clone();
    let steps_slider = simple_slider_row(
        "lt-steps-slider",
        "Steps",
        "Total optimizer steps. 800–1200 steps works well for 15–25 character images; fewer steps for small datasets to avoid overfitting.",
        lt.steps as f32,
        100.0,
        3000.0,
        50.0,
        true,
        lt.steps == 1000,
        !(100..=3000).contains(&lt.steps),
        "1000".to_owned(),
        tips,
        t,
        accent,
        move |s, v| {
            let snapped = ((v / 50.0).round() as u32 * 50).clamp(100, 3000);
            mutate_lora_train(s, &id_steps_set, |c| c.steps = snapped);
        },
        Some(move |s: &mut State| mutate_lora_train(s, &id_steps_def, |c| c.steps = 1000)),
    );

    let lr_pills: Vec<El> = [
        (5e-5_f32, "5e-5"),
        (8e-5_f32, "8e-5"),
        (1e-4_f32, "1e-4"),
        (2e-4_f32, "2e-4"),
        (3e-4_f32, "3e-4"),
    ]
    .iter()
    .map(|&(lr, lbl)| {
        let id_lr = id_base.clone();
        radio_pill(
            format!("lt-lr-{lbl}"),
            lbl.to_owned(),
            format!("Peak learning rate {lbl} (1e-4 is the standard starting point across supported LoRA architectures; lower to 5e-5/8e-5 for subtle styles)"),
            (lt.learning_rate - lr).abs() < 5e-6,
            tips,
            t,
            accent,
            move |s| mutate_lora_train(s, &id_lr, |c| c.learning_rate = lr),
        )
    })
    .collect();

    let sched_pills: Vec<El> = LoraLrScheduler::ALL
        .iter()
        .map(|&sc| {
            let id_sc = id_base.clone();
            radio_pill(
                format!("lt-sched-{}", sc.id()),
                sc.label().to_owned(),
                "Learning rate schedule across training steps".to_owned(),
                lt.lr_scheduler == sc,
                tips,
                t,
                accent,
                move |s| mutate_lora_train(s, &id_sc, |c| c.lr_scheduler = sc),
            )
        })
        .collect();

    let opt_pills: Vec<El> = LoraOptimizer::ALL
        .iter()
        .map(|&opt| {
            let id_opt = id_base.clone();
            radio_pill(
                format!("lt-opt-{}", opt.id()),
                opt.label().to_owned(),
                opt.tooltip().to_owned(),
                lt.optimizer == opt,
                tips,
                t,
                accent,
                move |s| mutate_lora_train(s, &id_opt, |c| c.optimizer = opt),
            )
        })
        .collect();

    let ts_pills: Vec<El> = LoraTimestepSampling::ALL
        .iter()
        .map(|&ts| {
            let id_ts = id_base.clone();
            radio_pill(
                format!("lt-ts-{}", ts.id()),
                ts.label().to_owned(),
                ts.tooltip().to_owned(),
                lt.timestep_sampling == ts,
                tips,
                t,
                accent,
                move |s| mutate_lora_train(s, &id_ts, |c| c.timestep_sampling = ts),
            )
        })
        .collect();

    let accum_pills: Vec<El> = [1u32, 2, 4, 8]
        .iter()
        .map(|&ga| {
            let id_ga = id_base.clone();
            radio_pill(
                format!("lt-ga-{ga}"),
                format!("{ga}×"),
                format!("Accumulate {ga} micro-batch(es) per optimizer step (higher smooths gradients without extra VRAM)"),
                lt.gradient_accumulation_steps == ga,
                tips,
                t,
                accent,
                move |s| mutate_lora_train(s, &id_ga, |c| c.gradient_accumulation_steps = ga),
            )
        })
        .collect();

    let drop_pills: Vec<El> = [(0.0_f32, "0%"), (0.05, "5%"), (0.10, "10%"), (0.15, "15%")]
        .iter()
        .map(|&(d, lbl)| {
            let id_d = id_base.clone();
            radio_pill(
                format!("lt-capdrop-{lbl}"),
                lbl.to_owned(),
                "Probability of dropping caption text to empty string during training (5–10% improves CFG and prompt generalization)".to_owned(),
                (lt.caption_dropout - d).abs() < 0.005,
                tips,
                t,
                accent,
                move |s| mutate_lora_train(s, &id_d, |c| c.caption_dropout = d),
            )
        })
        .collect();

    let id_gc = id_base.clone();
    form = form
        .child(hairline(t.separator))
        .child(
            text("LORA ARCHITECTURE & SCHEDULE")
                .font(type_::SECTION)
                .color(t.text_secondary),
        )
        .child(pill_row("Rank (Dim)", "LoRA adapter rank (capacity vs file size)", rank_pills, tips, t))
        .child(pill_row("Alpha", "LoRA alpha scaling factor", alpha_pills, tips, t))
        .child(pill_row("Target Layers", "Which transformer layers receive LoRA adapters", target_pills, tips, t))
        .child(steps_slider)
        .child(pill_row("Learning Rate", "Peak optimizer learning rate", lr_pills, tips, t))
        .child(pill_row("LR Schedule", "Learning rate decay schedule", sched_pills, tips, t))
        .child(pill_row("Optimizer", "Optimizer backend for LoRA parameter updates", opt_pills, tips, t))
        .child(pill_row("Timestep Sampling", "Noise level distribution for flow-matching models (FLUX.2-klein, FLUX.1, Z-Image, Qwen-Image); SDXL uses DDPM", ts_pills, tips, t))
        .child(pill_row("Grad Accum", "Gradient accumulation steps per update", accum_pills, tips, t))
        .child(pill_row("Caption Dropout", "Random empty-caption regularization rate", drop_pills, tips, t))
        .child(simple_toggle_row(
            "lt-grad-ckpt",
            "lt-grad-ckpt-knob",
            "Grad Checkpointing",
            "Recomputes activations during backprop to dramatically cut VRAM usage (keep enabled on <=32 GB GPUs and Apple Silicon)",
            lt.gradient_checkpointing,
            tips,
            t,
            accent,
            move |s| mutate_lora_train(s, &id_gc, |c| c.gradient_checkpointing = !c.gradient_checkpointing),
        ));

    // 6. Validation Previews, Checkpoints, Seed & Output Path
    let sample_every_pills: Vec<El> = [(0u32, "Off"), (100, "100"), (250, "250"), (500, "500")]
        .iter()
        .map(|&(ev, lbl)| {
            let id_ev = id_base.clone();
            radio_pill(
                format!("lt-sample-every-{ev}"),
                lbl.to_owned(),
                if ev == 0 {
                    "Disable validation preview images during training".to_owned()
                } else {
                    format!("Render a validation preview PNG every {ev} steps (and at final step) to visually monitor likeness & overfitting")
                },
                lt.sample_every_steps == ev,
                tips,
                t,
                accent,
                move |s| mutate_lora_train(s, &id_ev, |c| c.sample_every_steps = ev),
            )
        })
        .collect();
    let save_every_pills: Vec<El> = [(0u32, "Final Only"), (250, "250"), (500, "500")]
        .iter()
        .map(|&(ev, lbl)| {
            let id_ev = id_base.clone();
            radio_pill(
                format!("lt-save-every-{ev}"),
                lbl.to_owned(),
                if ev == 0 {
                    "Write only the final .safetensors LoRA file".to_owned()
                } else {
                    format!("Also save intermediate checkpoint .safetensors files every {ev} steps")
                },
                lt.save_every_steps == ev,
                tips,
                t,
                accent,
                move |s| mutate_lora_train(s, &id_ev, |c| c.save_every_steps = ev),
            )
        })
        .collect();

    form = form
        .child(hairline(t.separator))
        .child(
            text("VALIDATION & OUTPUT")
                .font(type_::SECTION)
                .color(t.text_secondary),
        )
        .child(pill_row(
            "Validation Preview",
            "Periodically renders a sample image using the in-memory LoRA so you can check convergence",
            sample_every_pills,
            tips,
            t,
        ))
        .child(pill_row(
            "Save Checkpoints",
            "Optional intermediate .safetensors checkpoint interval",
            save_every_pills,
            tips,
            t,
        ))
        .child(simple_field_row(
            "lt-sample-prompt",
            "Sample Prompt",
            "Prompt used for validation preview renders (leave blank to auto-generate from your trigger word and training preset)",
            &s.simple_tuning.lora_sample_prompt,
            "Auto from trigger word + preset",
            tips,
            t,
            |s| &mut s.simple_tuning.lora_sample_prompt,
        ));
    if lt.sample_every_steps > 0
        && crate::models::lora_train_target_adapter(&item.model_id)
            != Some(crate::project::ModelAdapter::Flux2KleinKv)
    {
        form = form.child(
            text("Note: in-memory validation previews are currently rendered only on FLUX.2-klein; other architectures save checkpoint .safetensors files.")
                .max_w_full()
                .font(type_::MONO_CAPTION)
                .color(warn)
                .wrap(),
        );
    } else if lt.sample_every_steps > 0 && lt.sample_prompt.trim().is_empty() {
        form = form.child(
            text(format!(
                "Auto sample prompt: {}",
                lt.effective_sample_prompt()
            ))
            .max_w_full()
            .font(type_::MONO_CAPTION)
            .color(t.text_secondary)
            .wrap(),
        );
    }
    form = form
        .child(simple_field_row(
            "lt-seed",
            "Seed",
            "Deterministic RNG seed for noise sampling, dataset shuffling, and validation previews",
            &s.simple_tuning.seed,
            "42",
            tips,
            t,
            |s| &mut s.simple_tuning.seed,
        ))
        .child(simple_field_row(
            "lt-output-path",
            "Output Path",
            "Relative output .safetensors LoRA weight file path inside this project",
            &s.simple_tuning.output_path,
            "outputs/lora-1.safetensors",
            tips,
            t,
            |s| &mut s.simple_tuning.output_path,
        ));

    form
}
