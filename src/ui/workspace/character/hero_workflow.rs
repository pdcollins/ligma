use std::path::PathBuf;

use rune::tok::{Theme, radius, type_};
use rune::{Color, Cursor, El, PayloadHoverPhase, Tx, col, el, row, text};

use crate::models::ReferenceSupport;
use crate::project::{
    CharacterDatasetConfig, CharacterRunMode, DatasetCoverageSummary, InputRole, ProjectHandle,
    WorkInput, WorkItem, is_image_path, is_safetensors_path,
};
use crate::ui::widgets::{
    SemanticColors, compact_primary_btn as char_primary_btn,
    compact_secondary_btn as char_secondary_btn, secondary_button_tx, simple_slider_row,
    simple_toggle_row, status_badge, tip,
};
use crate::{DragHoverTarget, LigmaDragItem, State};

use super::{LABEL_W, format_yaw_label, mutate_char_cfg, resolve_work_input_preview_path};

#[allow(clippy::too_many_arguments)]
pub(super) fn render_model_and_ip_adapter(
    mut form: El,
    item: &WorkItem,
    cfg: &CharacterDatasetConfig,
    id_base: &str,
    ref_support: ReferenceSupport,
    model_selected: bool,
    tips: bool,
    t: Theme,
    accent: Color,
    sem: SemanticColors,
) -> El {
    let support_col = match ref_support {
        ReferenceSupport::MultiRef => sem.ok,
        ReferenceSupport::SingleRef => accent,
        ReferenceSupport::Img2ImgOnly => sem.warn,
    };
    let supports_ip_adapter = matches!(item.adapter, crate::project::ModelAdapter::Sdxl)
        || (item.adapter == crate::project::ModelAdapter::Flux1
            && !item.model_id.to_ascii_lowercase().contains("kontext"));

    form = form.child(tip(
        row()
            .key("char-model-summary")
            .w_full()
            .items_center()
            .justify_between()
            .gap(8.0)
            .child(
                text("Reference Model")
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
                        text(if model_selected {
                            item.model_id.clone()
                        } else {
                            "Select a reference-capable model in the tree above".to_owned()
                        })
                        .shrink()
                        .min_w(0.0)
                        .font(type_::MONO_CAPTION)
                        .color(if model_selected { t.text } else { sem.warn })
                        .truncate(),
                    )
                    .child(if model_selected {
                        status_badge(ref_support.badge(), support_col, support_col.alpha(0.18))
                    } else {
                        el()
                    }),
            ),
        tips,
        ref_support.tooltip(),
    ));

    if model_selected && ref_support == ReferenceSupport::Img2ImgOnly {
        let id_ipa = id_base.to_owned();
        let id_ipa_scale = id_base.to_owned();
        let mut img2img_box = col()
            .key("char-img2img-warn")
            .w_full()
            .padding(8.0)
            .gap(6.0)
            .radius(radius::SM)
            .fill(sem.warn.alpha(0.12))
            .border(1.0, sem.warn.alpha(0.45))
            .child(
                text(if supports_ip_adapter {
                    "IP-Adapter FaceID / Reference conditioning is available for this SDXL / FLUX.1 checkpoint so pose & framing stay free while holding character identity. (For highest multi-angle consistency, FLUX.3-Image-Klein, FLUX.2-klein-9b-kv, or Qwen-Image-Edit-2511 are also recommended.)"
                } else {
                    "Tip: For strongest facial consistency across angles and scenes, switch the model above to FLUX.3-Image-Klein, FLUX.2-klein-9b-kv, Qwen-Image-Edit-2511, Qwen-Image-2.1, FLUX.1-Kontext-dev, FLUX.2-dev, or Ideogram-4.6."
                })
                .max_w_full()
                .font(type_::MONO_CAPTION)
                .color(t.text)
                .wrap(),
            );
        if supports_ip_adapter {
            img2img_box = img2img_box.child(
                simple_toggle_row(
                    "char-use-ip-adapter",
                    "char-use-ip-adapter-knob",
                    "IP-Adapter FaceID",
                    "Loads Diffusers IP-Adapter (SDXL IP-Adapter-Plus-Face or FLUX.1 IP-Adapter) so reference identity transfers without locking pose/composition to img2img",
                    cfg.use_ip_adapter,
                    tips,
                    t,
                    accent,
                    move |s| {
                        mutate_char_cfg(s, &id_ipa, |c| c.use_ip_adapter = !c.use_ip_adapter);
                    },
                )
                .key("char-ipa-toggle-row"),
            );
            if cfg.use_ip_adapter {
                let id_ipa_def = id_base.to_owned();
                let ipa_out_of_range = !(0.10..=1.20).contains(&cfg.ip_adapter_scale);
                img2img_box = img2img_box.child(
                    simple_slider_row(
                        "char-ip-adapter-scale",
                        "IP-Adapter Scale",
                        "Identity conditioning strength (0.55–0.75 recommended; higher locks face more tightly, lower allows more stylistic freedom)",
                        cfg.ip_adapter_scale,
                        0.10,
                        1.20,
                        0.05,
                        false,
                        (cfg.ip_adapter_scale - 0.65).abs() < 0.005 && !ipa_out_of_range,
                        ipa_out_of_range,
                        "0.65".to_owned(),
                        tips,
                        t,
                        accent,
                        move |s, v| {
                            let sc = ((v * 20.0).round() / 20.0).clamp(0.10, 1.20);
                            mutate_char_cfg(s, &id_ipa_scale, |c| c.ip_adapter_scale = sc);
                        },
                        Some(move |s: &mut State| {
                            mutate_char_cfg(s, &id_ipa_def, |c| c.ip_adapter_scale = 0.65);
                        }),
                    )
                    .key("char-ipa-scale-row"),
                );
            }
        }
        form = form.child(img2img_box);
    }
    form
}
#[allow(clippy::too_many_arguments)]
pub(super) fn render_hero_reference_card(
    s: &State,
    handle: &ProjectHandle,
    item: &WorkItem,
    id_base: &str,
    cov: &DatasetCoverageSummary,
    hero_ref_count: usize,
    lora_input_count: usize,
    has_hero: bool,
    vision_ready: bool,
    gpu_busy: bool,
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
    let id_analyze = id_base.to_owned();

    let mut hero_actions = row().flex_wrap().max_w_full().items_center().gap(6.0);
    if has_hero {
        let can_analyze = vision_ready && !gpu_busy;
        let analyze_tip = if !vision_ready {
            "Enable Vision LLM (Image-to-Text) in System Config to analyze Hero character traits."
        } else if gpu_busy {
            "Disabled while another GPU task is running. Wait for it to finish or cancel it first."
        } else {
            "Inspect the Hero image once with your Vision LLM to separate immutable facial/hair traits from removable hero clothing & background"
        };
        hero_actions = hero_actions.child(tip(
            char_secondary_btn(
                "char-analyze-hero",
                "Analyze Hero (VLM)",
                can_analyze,
                t,
                move |s| s.spawn_analyze_character_hero(id_analyze.clone()),
            ),
            tips,
            analyze_tip,
        ));
    }
    hero_actions = hero_actions.child(secondary_button_tx(
        "char-browse-hero",
        "+ Hero Image...",
        t,
        accent,
        move |s, tx| s.open_reference_file_picker(id_browse.clone(), tx),
    ));

    let hero_header_label = if lora_input_count > 0 {
        format!(
            "HERO REFERENCE ({hero_ref_count} attached · {} promoted anchor{} · {lora_input_count} LoRA)",
            cov.promoted_anchors,
            if cov.promoted_anchors == 1 { "" } else { "s" }
        )
    } else {
        format!(
            "HERO REFERENCE ({hero_ref_count} attached · {} promoted anchor{})",
            cov.promoted_anchors,
            if cov.promoted_anchors == 1 { "" } else { "s" }
        )
    };

    let mut hero_card = col()
        .key("char-hero-dropzone")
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
                        is_image_path(rel_path) || is_safetensors_path(rel_path)
                    }
                    LigmaDragItem::MultiAssets { rel_paths } => rel_paths
                        .iter()
                        .any(|p| is_image_path(p) || is_safetensors_path(p)),
                    LigmaDragItem::MultiOutputs { items } => items
                        .iter()
                        .any(|(_, p)| is_image_path(p) || is_safetensors_path(p)),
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
                .key("char-hero-header")
                .w_full()
                .flex_wrap()
                .justify_between()
                .items_center()
                .gap(6.0)
                .child(
                    text(hero_header_label)
                        .shrink()
                        .min_w(0.0)
                        .font(type_::SECTION)
                        .color(t.text_secondary)
                        .truncate(),
                )
                .child(hero_actions),
        );

    if !has_hero {
        hero_card = hero_card.child(
            text("Drag your single generated character image here from Outputs, Assets, or your OS file browser. Stage 1 will build canonical angles from it; Stage 2 will expand into a curated LoRA dataset.")
                .key("char-hero-empty")
                .max_w_full()
                .font(type_::MONO_CAPTION)
                .color(sem.warn)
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
        let is_lora_inp = inp.role() == InputRole::Lora;
        let preview_btn = el()
            .key(format!("char-hero-preview-{inp_idx}"))
            .role("button")
            .label(format!("Preview {} {}", inp.role().label(), name))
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
                    .color(if is_lora_inp { accent } else { t.text })
                    .truncate(),
            );
        let preview_btn = if let Some(rel) = preview_path {
            preview_btn.on_press(move |s: &mut State| {
                s.spawn_load_preview(rel.clone());
            })
        } else {
            preview_btn
        };
        hero_card = hero_card.child(
            row()
                .key(format!("char-hero-item-{inp_idx}"))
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
                    "Click to inspect this reference in the Preview pane without leaving Character Studio",
                ))
                .child(
                    el().key(format!("char-hero-rm-{inp_idx}"))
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
    hero_card
}
#[allow(clippy::too_many_arguments)]
pub(super) fn render_quick_workflow_card(
    cfg: &CharacterDatasetConfig,
    id_base: &str,
    cov: &DatasetCoverageSummary,
    can_run_stage1: bool,
    can_run_stage2: bool,
    can_score: bool,
    score_tip: &'static str,
    is_scoring: bool,
    total_for_lora: usize,
    tips: bool,
    t: Theme,
    accent: Color,
    sem: SemanticColors,
) -> El {
    let id_q_s1 = id_base.to_owned();
    let id_q_s2 = id_base.to_owned();
    let id_q_score = id_base.to_owned();
    let id_q_lora = id_base.to_owned();

    let formatted_yaws: String = if cov.yaw_buckets.is_empty() {
        "none yet".to_owned()
    } else {
        cov.yaw_buckets
            .iter()
            .map(|y| format_yaw_label(y))
            .collect::<Vec<_>>()
            .join(", ")
    };

    let s1_tip = if !can_run_stage1 {
        if !cfg.use_turnaround_grid_stage1 && cov.stage1_enabled == 0 {
            "Enable at least one Stage 1 anchor shot below (or turn on 2x2 Sheet Auto-Split)."
        } else {
            "Select a reference-capable model and attach a Hero image first."
        }
    } else {
        "Stage 1: Generate 8 canonical studio anchor views (front, 3/4 left & right, left & right profiles, full-body front & left/right profiles) from your Hero image"
    };
    let s2_tip = if !can_run_stage2 {
        if cov.stage2_enabled == 0 {
            "Enable at least one Stage 2 shot below before running the dataset."
        } else {
            "Select a reference-capable model and attach a Hero image first."
        }
    } else {
        "Stage 2: Generate diverse dataset shots using Hero + promoted Stage 1 anchors"
    };

    let mut card = col()
        .key("char-quick-workflow-card")
        .w_full()
        .padding(9.0)
        .gap(6.0)
        .radius(radius::SM)
        .fill(t.card.alpha(0.62))
        .border(1.0, accent.alpha(0.35))
        .child(
            row()
                .w_full()
                .flex_wrap()
                .justify_between()
                .items_center()
                .gap(6.0)
                .child(
                    text("WORKFLOW & COVERAGE")
                        .font(type_::SECTION)
                        .color(accent),
                )
                .child(
                    text(format!(
                        "S1 {}/{} · S2 {}/{} · {} kept{}",
                        cov.stage1_generated,
                        cov.stage1_enabled,
                        cov.stage2_generated,
                        cov.stage2_enabled,
                        cov.selected_count,
                        cov.avg_identity_score
                            .map(|a| format!(" · Avg ID {a:.2}"))
                            .unwrap_or_default()
                    ))
                    .shrink()
                    .min_w(0.0)
                    .font(type_::MONO_CAPTION)
                    .color(if cov.selected_count >= 12 {
                        sem.ok
                    } else {
                        t.text
                    })
                    .truncate(),
                ),
        )
        .child(
            row()
                .w_full()
                .flex_wrap()
                .items_center()
                .gap(6.0)
                .child(tip(
                    char_primary_btn(
                        "char-quick-stage1",
                        if cfg.use_turnaround_grid_stage1 {
                            "1. Run 2x2 Grid"
                        } else {
                            "1. Run Anchors"
                        },
                        can_run_stage1,
                        t,
                        accent,
                        move |s| {
                            s.enqueue_character_shots(
                                id_q_s1.clone(),
                                CharacterRunMode::Stage1Anchors,
                                true,
                            );
                        },
                    ),
                    tips,
                    s1_tip,
                ))
                .child(tip(
                    char_primary_btn(
                        "char-quick-stage2",
                        "2. Run Dataset",
                        can_run_stage2,
                        t,
                        accent,
                        move |s| {
                            s.enqueue_character_shots(
                                id_q_s2.clone(),
                                CharacterRunMode::Stage2Dataset,
                                true,
                            );
                        },
                    ),
                    tips,
                    s2_tip,
                ))
                .child(tip(
                    char_secondary_btn(
                        "char-quick-score",
                        if is_scoring { "Scoring..." } else { "3. Score" },
                        can_score,
                        t,
                        move |s| s.spawn_score_character_dataset(id_q_score.clone()),
                    ),
                    tips,
                    score_tip,
                ))
                .child(tip(
                    char_secondary_btn(
                        "char-quick-lora",
                        format!("4. -> LoRA ({total_for_lora})"),
                        total_for_lora > 0,
                        t,
                        move |s| s.create_or_update_lora_from_character(id_q_lora.clone()),
                    ),
                    tips,
                    "Create or update a Character-preset +LoRA work item with Hero + kept shots & anti-bleed captions",
                )),
        )
        .child(
            text(format!(
                "Framing: {} Close-Up · {} Portrait · {} Profile · {} Full-Body{}  |  Angles: {formatted_yaws}",
                cov.close_ups,
                cov.portraits,
                cov.profiles,
                cov.full_body,
                if cov.detail_shots > 0 {
                    format!(" · {} Detail", cov.detail_shots)
                } else {
                    String::new()
                }
            ))
            .max_w_full()
            .font(type_::MONO_CAPTION)
            .color(t.text_secondary)
            .wrap(),
        );
    for (w_idx, w) in cov.warnings.iter().enumerate() {
        card = card.child(
            text(format!("! {w}"))
                .key(format!("char-wf-warn-{w_idx}"))
                .max_w_full()
                .font(type_::MONO_CAPTION)
                .color(sem.warn)
                .wrap(),
        );
    }
    card
}
