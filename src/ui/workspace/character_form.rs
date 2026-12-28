//! Dedicated Simple Tuning form for `+ Character` (`WorkItemKind::CharacterDataset`) work items.
//!
//! Guides the user from a single Hero character image -> Stage 1 canonical studio anchors ->
//! Stage 2 multi-reference diverse dataset -> automated identity & yaw curation -> 1-click
//! handoff into `WorkItemKind::LoraTrain`.

use std::collections::BTreeMap;
use std::path::PathBuf;

use rune::tok::{Theme, radius, type_};
use rune::{
    Color, Cursor, El, PayloadHoverPhase, ScrollSpec, Tx, col, el, hairline, row, text, text_input,
};

use crate::models::{ReferenceSupport, character_reference_support};
use crate::project::{
    CharacterDatasetConfig, CharacterDomainPreset, CharacterModelProfile, CharacterPackSize,
    CharacterRunMode, CharacterScoringEngine, CharacterShotSpec, CharacterStage,
    ConceptVisibilityScope, DatasetCoverageSummary, InputRole, ProjectHandle, WorkInput, WorkItem,
    is_image_path, is_safetensors_path,
};
use crate::queue::WorkItemRunState;
use crate::ui::widgets::{
    SemanticColors, pill_row as shared_pill_row, radio_pill, secondary_button_tx,
    section_header_with_help, semantic_colors, simple_field_row, simple_slider_row,
    simple_toggle_row, status_badge, tip,
};
use crate::workspace::TreeSelection;
use crate::{DragHoverTarget, LigmaDragItem, State};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShotLiveStatus {
    Queued,
    Running,
}

fn collect_shot_live_statuses(
    s: &State,
    handle: &ProjectHandle,
    item_id: &str,
) -> BTreeMap<String, ShotLiveStatus> {
    let mut statuses: BTreeMap<String, ShotLiveStatus> = BTreeMap::new();
    for q in &handle.project.queued_items {
        if q.source_work_item_id == item_id
            && let Some(sid) = &q.character_shot_id
        {
            statuses
                .entry(sid.clone())
                .or_insert(ShotLiveStatus::Queued);
        }
    }
    let mut step_states: BTreeMap<&str, ShotLiveStatus> = BTreeMap::new();
    for job in s.coordinator_queue.iter().chain(s.remote_queue.iter()) {
        if !job.phase.is_active() {
            continue;
        }
        for it in &job.items {
            match it.state {
                WorkItemRunState::Running { .. } => {
                    step_states.insert(it.item_id.as_str(), ShotLiveStatus::Running);
                }
                WorkItemRunState::Queued => {
                    step_states
                        .entry(it.item_id.as_str())
                        .or_insert(ShotLiveStatus::Queued);
                }
                _ => {}
            }
        }
    }
    for (step_id, cs) in &s.active_character_shot_map {
        if cs.char_work_item_id != item_id {
            continue;
        }
        let st = step_states
            .get(step_id.as_str())
            .copied()
            .unwrap_or(ShotLiveStatus::Queued);
        match statuses.get(&cs.shot_id).copied() {
            Some(ShotLiveStatus::Running) => {}
            _ => {
                statuses.insert(cs.shot_id.clone(), st);
            }
        }
    }
    statuses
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

const LABEL_W: f32 = 108.0;

fn char_primary_btn(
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

fn char_secondary_btn(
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

fn mutate_char_cfg(s: &mut State, item_id: &str, f: impl FnOnce(&mut CharacterDatasetConfig)) {
    s.mutate_work_item_autosave(item_id, |wi| {
        f(&mut wi.tuning.character_dataset);
        wi.tuning.character_dataset.sanitize();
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

fn format_yaw_label(raw: &str) -> &str {
    match raw {
        "front" => "Front",
        "three_quarter_left" => "3/4 L",
        "three_quarter_right" => "3/4 R",
        "profile_left" => "Profile L",
        "profile_right" => "Profile R",
        "back" => "Back",
        other => other,
    }
}

pub(super) fn simple_character_dataset_view(
    s: &State,
    item_id: &str,
    t: Theme,
    accent: Color,
) -> El {
    let tips = s.config.enable_tooltips;
    let sem = semantic_colors(s.config.dark_mode);

    let Some(handle) = &s.active_project else {
        return col();
    };
    let Some(item) = handle.project.work_items.iter().find(|w| w.id == item_id) else {
        return col();
    };
    let cfg = &item.tuning.character_dataset;
    let id_base = item.id.clone();
    let cov = cfg.coverage_summary();
    let ref_support = character_reference_support(item.adapter, &item.model_id);
    let vision_ready = handle.project.system.vision_llm.enabled
        && !handle.project.system.vision_llm.model_id.trim().is_empty();
    let local_llm_ready = handle.project.system.local_llm.enabled
        && !handle.project.system.local_llm.model_id.trim().is_empty();
    let gpu_busy = s.is_gpu_busy();
    let is_scoring = s
        .active_character_scoring
        .contains(&(handle.root.clone(), item.id.clone()));
    let score_uses_gpu = cfg.scoring_engine == CharacterScoringEngine::VisionLlm
        || (cfg.scoring_engine == CharacterScoringEngine::Auto && vision_ready);
    let small_face_count = cfg.small_face_eligible_candidates().len();
    let hero_ref_count = item
        .inputs
        .iter()
        .filter(|i| matches!(i.role(), InputRole::Reference | InputRole::Anchor))
        .count();
    let lora_input_count = item
        .inputs
        .iter()
        .filter(|i| i.role() == InputRole::Lora)
        .count();
    let has_hero = hero_ref_count > 0;
    let model_selected = !item.model_id.trim().is_empty();
    let has_any_generated = cfg.candidates.values().any(|v| !v.is_empty());
    let can_run = has_hero && model_selected;
    let can_run_stage1 = can_run && (cfg.use_turnaround_grid_stage1 || cov.stage1_enabled > 0);
    let can_run_stage2 = can_run && cov.stage2_enabled > 0;
    let can_score = has_hero && has_any_generated && !is_scoring && !(score_uses_gpu && gpu_busy);
    let score_tip = if !has_hero {
        "Attach a Hero reference image before scoring consistency."
    } else if !has_any_generated {
        "Generate at least one Stage 1 or Stage 2 shot before scoring consistency."
    } else if is_scoring {
        "Character consistency scoring is currently running."
    } else if score_uses_gpu && gpu_busy {
        "Waiting for active GPU task to finish (switch Scoring Engine to SFace or ArcFace for CPU-only scoring while generating)."
    } else {
        "Re-score all generated shots using the selected Scoring Engine (Stage 1 anchors compare against Hero only; Stage 2 compares against Hero + promoted anchors; preserves manual picks)"
    };
    let model_profile = CharacterModelProfile::resolve(item.adapter, &item.model_id, cfg.domain);
    let max_stage2_anchors = match ref_support {
        ReferenceSupport::MultiRef => model_profile
            .max_references
            .saturating_sub(hero_ref_count.min(2)),
        ReferenceSupport::SingleRef => 8,
        ReferenceSupport::Img2ImgOnly => 0,
    };
    let total_for_lora = cov.selected_count + hero_ref_count;
    let eff_phrase = cfg.effective_trigger_phrase();
    let shot_statuses = collect_shot_live_statuses(s, handle, &id_base);

    let mut form = col()
        .key(format!("simple-character-dataset-scroll-{}", item.id))
        .grow(1.0)
        .w_full()
        .min_h(0.0)
        .scroll(ScrollSpec::default())
        .padding(12.0)
        .gap(10.0)
        .child(section_header_with_help(
            "CHARACTER CONSISTENCY STUDIO (CHAR)",
            "character-studio",
            "Open Knowledge Base: Character Consistency & LoRA Dataset Studio",
            tips,
            t,
            accent,
        ));

    if let Some(story_wi) = cfg.source_story_work_item_id.as_deref().and_then(|sid| {
        handle
            .project
            .work_items
            .iter()
            .find(|w| w.id == sid && w.kind == crate::project::WorkItemKind::Story)
    }) {
        let story_id_open = story_wi.id.clone();
        let story_name = story_wi.name.clone();
        form = form.child(
            row()
                .key("char-source-story-bar")
                .w_full()
                .items_center()
                .justify_between()
                .gap(8.0)
                .px(8.0)
                .py(5.0)
                .radius(radius::SM)
                .fill(accent.alpha(0.10))
                .border(1.0, accent.alpha(0.35))
                .child(
                    text(format!("Generated from Story: {story_name}"))
                        .shrink()
                        .min_w(0.0)
                        .font(type_::MONO_CAPTION)
                        .color(t.text)
                        .truncate(),
                )
                .child(char_secondary_btn(
                    "char-open-source-story",
                    "<- Open Story",
                    true,
                    t,
                    move |s| {
                        s.expanded_items.insert(story_id_open.clone());
                        s.select_tree_node(TreeSelection::WorkItemConfig(story_id_open.clone()));
                    },
                )),
        );
    }

    form = render_model_and_ip_adapter(
        form,
        item,
        cfg,
        &id_base,
        ref_support,
        model_selected,
        tips,
        t,
        accent,
        sem,
    );

    form = form.child(render_hero_reference_card(
        s,
        handle,
        item,
        &id_base,
        &cov,
        hero_ref_count,
        lora_input_count,
        has_hero,
        vision_ready,
        gpu_busy,
        tips,
        t,
        accent,
        sem,
    ));

    form = form.child(render_quick_workflow_card(
        cfg,
        &id_base,
        &cov,
        can_run_stage1,
        can_run_stage2,
        can_score,
        score_tip,
        is_scoring,
        total_for_lora,
        tips,
        t,
        accent,
        sem,
    ));

    form = render_identity_profile_section(
        form,
        s,
        handle,
        item,
        cfg,
        &id_base,
        &eff_phrase,
        model_profile,
        local_llm_ready,
        gpu_busy,
        tips,
        t,
        accent,
        sem,
    );

    form = render_stage1_section(
        form,
        s,
        item,
        cfg,
        &id_base,
        &cov,
        ref_support,
        hero_ref_count,
        max_stage2_anchors,
        can_run,
        can_run_stage1,
        &shot_statuses,
        tips,
        t,
        accent,
        sem,
    );

    form = render_stage2_section(
        form,
        s,
        item,
        cfg,
        &id_base,
        &cov,
        ref_support,
        hero_ref_count,
        can_run,
        can_run_stage2,
        can_score,
        score_tip,
        is_scoring,
        small_face_count,
        gpu_busy,
        &shot_statuses,
        tips,
        t,
        accent,
        sem,
    );

    form = form
        .child(hairline(t.separator).key("char-lora-sep"))
        .child(render_lora_handoff_card(
            handle,
            cfg,
            &id_base,
            &cov,
            hero_ref_count,
            total_for_lora,
            &eff_phrase,
            tips,
            t,
            accent,
        ));

    col()
        .key("simple-character-dataset-config")
        .grow(1.0)
        .w_full()
        .min_h(0.0)
        .child(form)
}

#[allow(clippy::too_many_arguments)]
fn render_model_and_ip_adapter(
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
                        false,
                        false,
                        "0.65".to_owned(),
                        tips,
                        t,
                        accent,
                        move |s, v| {
                            let sc = ((v * 20.0).round() / 20.0).clamp(0.10, 1.20);
                            mutate_char_cfg(s, &id_ipa_scale, |c| c.ip_adapter_scale = sc);
                        },
                        None::<fn(&mut State)>,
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
fn render_hero_reference_card(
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
fn render_quick_workflow_card(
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
                "Framing: {} Close-Up · {} Portrait · {} Profile · {} Full-Body  |  Angles: {formatted_yaws}",
                cov.close_ups, cov.portraits, cov.profiles, cov.full_body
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

#[allow(clippy::too_many_arguments)]
fn render_identity_profile_section(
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
        let target_s2 = cfg.custom_shot_count.clamp(8, 64) as usize;
        let current_s2 = cfg.stage2_shot_count();
        let needs_build = current_s2 != target_s2;
        let build_btn = if needs_build {
            char_primary_btn(
                "char-build-custom-shots",
                format!("Build {target_s2} Shots"),
                true,
                t,
                accent,
                move |s| {
                    mutate_char_cfg(s, &id_build_n, |c| {
                        c.rebuild_stage2_for_count(target_s2);
                    });
                    s.status_text = format!(
                        "Updated Stage 2 shot list to {target_s2} diverse shots (preserving Stage 1 anchors and existing candidates)."
                    );
                },
            )
        } else {
            char_secondary_btn(
                "char-build-custom-shots",
                format!("Rebuild {target_s2} Shots"),
                true,
                t,
                move |s| {
                    mutate_char_cfg(s, &id_build_n, |c| {
                        c.rebuild_stage2_for_count(target_s2);
                    });
                    s.status_text = format!(
                        "Rebuilt Stage 2 shot list to {target_s2} diverse shots (preserving Stage 1 anchors and existing candidates)."
                    );
                },
            )
        };
        let status_caption = if needs_build {
            format!(
                "Current list has {current_s2} Stage 2 shot(s) — click Build {target_s2} Shots to resize (preserves Stage 1 anchors, edits & candidates)."
            )
        } else {
            format!(
                "Shot list ready: 8 Stage 1 anchors + {current_s2} Stage 2 shots (use Tailor Shots to Theme for LLM-authored variants)."
            )
        };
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
                "Target Stage 2 shot count (8–64). Curated presets fill slots 1–32 and deterministic diverse procedural slots fill 33–64.",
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
                    mutate_char_cfg(s, &id_custom_n, |c| c.custom_shot_count = n);
                },
                None::<fn(&mut State)>,
            ))
            .child(
                row()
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
                    )
                    .child(tip(
                        build_btn,
                        tips,
                        "Resize Stage 2 to the target shot count using curated presets (1–32) + diverse procedural slots (33–64) without discarding Stage 1 anchors, existing edits, or generated candidates",
                    )),
            );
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
        .child(simple_slider_row(
            "char-candidates-k",
            "Candidates / Shot (K)",
            "Generate K random seeds per Stage 2 shot and auto-select the highest identity-match candidate (Best-of-K curation)",
            cfg.candidates_per_shot as f32,
            1.0,
            4.0,
            1.0,
            true,
            false,
            false,
            "1".to_owned(),
            tips,
            t,
            accent,
            move |s, v| {
                let k = v.round().clamp(1.0, 4.0) as u32;
                mutate_char_cfg(s, &id_k, |c| c.candidates_per_shot = k);
            },
            None::<fn(&mut State)>,
        ))
        .child(simple_slider_row(
            "char-min-id-score",
            "Min Identity Score",
            "Minimum similarity score required for automatic LoRA inclusion on unlocked shots (side profiles automatically relax by -0.10; manual picks are preserved)",
            cfg.min_identity_score,
            0.15,
            0.90,
            0.02,
            false,
            false,
            !(0.15..=0.90).contains(&cfg.min_identity_score),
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
            None::<fn(&mut State)>,
        ))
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
        ))
        .child(simple_field_row(
            "char-theme-hint",
            "Scene Theme (LLM)",
            "Optional genre or world theme (e.g. '1920s noir detective', 'cyberpunk courier', 'medieval ranger') — click Tailor Shots below to rewrite Stage 2 scenes while preserving framing & yaw balance",
            &s.simple_tuning.char_theme_hint,
            "e.g. cyberpunk neon courier, 1920s noir detective",
            tips,
            t,
            |s| &mut s.simple_tuning.char_theme_hint,
        ));

    let id_tailor = id_base.to_owned();
    let has_theme = !s.simple_tuning.char_theme_hint.text.trim().is_empty();
    let can_tailor = local_llm_ready && has_theme && !gpu_busy;
    let tailor_tip = if !local_llm_ready {
        "Enable Local LLM in System Config to tailor Stage 2 shots to a theme."
    } else if !has_theme {
        "Enter a Scene Theme above before clicking Tailor Shots."
    } else if gpu_busy {
        "Disabled while another GPU task is running. Wait for it to finish or cancel it first."
    } else {
        "Use your Local LLM to adapt all enabled Stage 2 prompts, outfits, and anti-bleed captions to the Scene Theme above"
    };
    form = form.child(
        row()
            .w_full()
            .flex_wrap()
            .justify_between()
            .items_center()
            .gap(8.0)
            .child(
                text("Rewrite Stage 2 environments & outfits to match Scene Theme while keeping camera angles balanced.")
                    .shrink()
                    .min_w(0.0)
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary)
                    .wrap(),
            )
            .child(tip(
                char_secondary_btn(
                    "char-tailor-shots",
                    "Tailor Shots (LLM)",
                    can_tailor,
                    t,
                    move |s| s.spawn_tailor_character_shots(id_tailor.clone()),
                ),
                tips,
                tailor_tip,
            )),
    );

    form
}

#[allow(clippy::too_many_arguments)]
fn render_concept_tags_card(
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
            let (s1_tagged, s2_tagged, s2_contrast) = cfg.concept_tag_coverage(&tag_id);
            let balanced = s2_tagged > 0 && s2_contrast > 0;
            let cov_label = if s2_tagged == 0 {
                "unassigned".to_owned()
            } else if s2_contrast == 0 {
                format!("{s2_tagged} tagged · 0 contrast")
            } else {
                format!("{s2_tagged} tagged · {s2_contrast} contrast")
            };
            let cov_color = if balanced { sem.ok } else { sem.warn };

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
                                    "Exact phrase emitted into LoRA training captions (e.g. `wearing ohwx_boots`); avoid repeating visual details here",
                                )),
                        );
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
                    .child(simple_slider_row(
                        &format!("char-tag-cov-{tag_id}"),
                        "Stage 2 Coverage",
                        "Fraction of eligible Stage 2 shots tagged with this concept (keep below 100% so untagged contrast shots prevent bleed into the main character trigger)",
                        (tag.target_coverage * 100.0).round(),
                        25.0,
                        100.0,
                        5.0,
                        true,
                        false,
                        false,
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
                        None::<fn(&mut State)>,
                    ))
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

                if s1_tagged > 0 || s2_tagged > 0 {
                    let note = if s2_contrast == 0 {
                        format!(
                            "Warning: 0 untagged contrast shots ({s1_tagged} Stage 1, {s2_tagged} Stage 2) — lower coverage below 100% so `{}` stays disentangled from the main trigger.",
                            tag.display_name()
                        )
                    } else {
                        format!(
                            "Assigned: {s1_tagged} Stage 1 anchor(s), {s2_tagged} Stage 2 tagged, {s2_contrast} untagged contrast shot(s)."
                        )
                    };
                    body = body.child(
                        text(note)
                            .key(format!("char-tag-note-{tag_id}"))
                            .max_w_full()
                            .font(type_::MONO_CAPTION)
                            .color(if s2_contrast == 0 {
                                sem.warn
                            } else {
                                t.text_secondary
                            })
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
fn render_model_tuning_card(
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

fn unique_shot_ui_key(shot_id: &str, seen: &mut BTreeMap<String, usize>) -> String {
    let count = seen.entry(shot_id.to_owned()).or_insert(0);
    *count += 1;
    if *count == 1 {
        shot_id.to_owned()
    } else {
        format!("{shot_id}-dup{}", *count)
    }
}

#[allow(clippy::too_many_arguments)]
fn render_stage1_section(
    mut form: El,
    s: &State,
    item: &WorkItem,
    cfg: &CharacterDatasetConfig,
    id_base: &str,
    cov: &DatasetCoverageSummary,
    ref_support: ReferenceSupport,
    hero_ref_count: usize,
    max_stage2_anchors: usize,
    can_run: bool,
    can_run_stage1: bool,
    shot_statuses: &BTreeMap<String, ShotLiveStatus>,
    tips: bool,
    t: Theme,
    accent: Color,
    sem: SemanticColors,
) -> El {
    let id_run_s1 = id_base.to_owned();
    let id_grid = id_base.to_owned();
    let grid_status = shot_statuses.get("__turnaround_grid__").copied();
    let s1_btn_tip = if !can_run_stage1 {
        if !cfg.use_turnaround_grid_stage1 && cov.stage1_enabled == 0 {
            "Enable at least one Stage 1 anchor shot below (or turn on 2x2 Sheet Auto-Split)."
        } else {
            "Select a reference-capable model and attach a Hero image first."
        }
    } else {
        "Stage 1: Generate 8 canonical studio anchor views from your Hero image (front, 3/4 L/R, profile L/R, full-body front & L/R profiles), then promote your best views as multi-reference anchors for Stage 2"
    };

    let mut header_left = row()
        .key("char-s1-header-left")
        .shrink()
        .min_w(0.0)
        .items_center()
        .gap(6.0)
        .child(
            text(format!(
                "STAGE 1 · CANONICAL ANCHORS ({}/{} generated)",
                cov.stage1_generated, cov.stage1_enabled
            ))
            .key("char-s1-header-title")
            .shrink()
            .min_w(0.0)
            .font(type_::SECTION)
            .color(t.text_secondary)
            .truncate(),
        );
    if let Some(st) = grid_status {
        let (lbl, col_fg, col_bg) = match st {
            ShotLiveStatus::Running => ("2x2 Running", accent, accent.alpha(0.18)),
            ShotLiveStatus::Queued => ("2x2 Queued", t.text_secondary, t.control_track),
        };
        header_left =
            header_left.child(status_badge(lbl, col_fg, col_bg).key("char-s1-grid-status"));
    }

    form = form
        .child(hairline(t.separator).key("char-s1-sep"))
        .child(
            row()
                .key("char-s1-header")
                .w_full()
                .flex_wrap()
                .justify_between()
                .items_center()
                .gap(8.0)
                .child(header_left)
                .child(tip(
                    char_primary_btn(
                        "char-run-stage1",
                        if cfg.use_turnaround_grid_stage1 {
                            "Run 2x2 Turnaround"
                        } else {
                            "Run Stage 1 (Anchors)"
                        },
                        can_run_stage1,
                        t,
                        accent,
                        move |s| {
                            s.enqueue_character_shots(
                                id_run_s1.clone(),
                                CharacterRunMode::Stage1Anchors,
                                true,
                            );
                        },
                    ),
                    tips,
                    s1_btn_tip,
                )),
        )
        .child(simple_toggle_row(
            "char-stage1-grid",
            "char-stage1-grid-knob",
            "2x2 Sheet Auto-Split",
            "OFF (recommended): generates 6 full-resolution individual studio angles (front, 3/4 left & right, left & right profiles, full-body). ON: renders a fast single-pass 2x2 turnaround grid (front, 3/4 left, left profile, full-body) and auto-splits it into 4 anchors.",
            cfg.use_turnaround_grid_stage1,
            tips,
            t,
            accent,
            move |s| {
                mutate_char_cfg(s, &id_grid, |c| {
                    c.use_turnaround_grid_stage1 = !c.use_turnaround_grid_stage1;
                });
            },
        ));

    if cfg.use_turnaround_grid_stage1 {
        form = form.child(
            text("2x2 Auto-Split renders all 4 canonical views in one 1536×1536 sheet and splits them into the slots below (individual Stage 1 enable checkboxes are bypassed).")
                .key("char-s1-grid-note")
                .max_w_full()
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        );
    }
    if ref_support == ReferenceSupport::MultiRef && cov.promoted_anchors > max_stage2_anchors {
        form = form.child(
            text(format!(
                "Note: {0} anchors promoted — Stage 2 MultiRef automatically selects the closest-angle {max_stage2_anchors} anchor(s) per shot alongside {1} Hero reference(s) (4 total max).",
                cov.promoted_anchors,
                hero_ref_count.min(2)
            ))
            .key("char-s1-anchor-cap-warn")
            .max_w_full()
            .font(type_::MONO_CAPTION)
            .color(sem.warn)
            .wrap(),
        );
    }

    let mut stage1_col = col().key("char-s1-shots").w_full().gap(4.0);
    let mut seen_s1_keys: BTreeMap<String, usize> = BTreeMap::new();
    for shot in cfg
        .shots
        .iter()
        .filter(|sh| sh.stage == CharacterStage::Stage1Anchor)
    {
        let ui_key = unique_shot_ui_key(&shot.id, &mut seen_s1_keys);
        stage1_col = stage1_col.child(render_shot_row(
            s,
            item,
            shot,
            &ui_key,
            cfg,
            id_base,
            true,
            ref_support,
            hero_ref_count,
            can_run,
            shot_statuses.get(&shot.id).copied(),
            tips,
            t,
            accent,
            sem,
        ));
    }
    form.child(stage1_col)
}

#[allow(clippy::too_many_arguments)]
fn render_stage2_section(
    mut form: El,
    s: &State,
    item: &WorkItem,
    cfg: &CharacterDatasetConfig,
    id_base: &str,
    cov: &DatasetCoverageSummary,
    ref_support: ReferenceSupport,
    hero_ref_count: usize,
    can_run: bool,
    can_run_stage2: bool,
    can_score: bool,
    score_tip: &'static str,
    is_scoring: bool,
    small_face_count: usize,
    gpu_busy: bool,
    shot_statuses: &BTreeMap<String, ShotLiveStatus>,
    tips: bool,
    t: Theme,
    accent: Color,
    sem: SemanticColors,
) -> El {
    let id_run_s2 = id_base.to_owned();
    let id_score_all = id_base.to_owned();
    let id_polish = id_base.to_owned();
    let id_add_shot = id_base.to_owned();
    let polish_tip = if gpu_busy {
        "Disabled while another GPU task is running. Wait for it to finish or cancel it first."
    } else if small_face_count == 0 {
        "Score shots first to detect faces smaller than 140 px, or no selected shots currently need small-face restoration."
    } else {
        "Run YuNet + CodeFormer/GFPGAN detail restoration on selected full-body/wide shots whose detected face is smaller than 140 px"
    };
    let s2_btn_tip = if !can_run_stage2 {
        if cov.stage2_enabled == 0 {
            "Enable at least one Stage 2 shot below before running the dataset."
        } else {
            "Select a reference-capable model and attach a Hero image first."
        }
    } else {
        "Queue all enabled Stage 2 shots anchored on Hero + promoted Stage 1 anchors"
    };

    form = form.child(hairline(t.separator).key("char-s2-sep")).child(
        row()
            .key("char-s2-header")
            .w_full()
            .flex_wrap()
            .justify_between()
            .items_center()
            .gap(6.0)
            .child(
                text(format!(
                    "STAGE 2 · DIVERSE DATASET ({}/{} generated)",
                    cov.stage2_generated, cov.stage2_enabled
                ))
                .shrink()
                .min_w(0.0)
                .font(type_::SECTION)
                .color(t.text_secondary)
                .truncate(),
            )
            .child(
                row()
                    .flex_wrap()
                    .max_w_full()
                    .items_center()
                    .gap(6.0)
                    .child(tip(
                        char_secondary_btn(
                            "char-score-all",
                            if is_scoring {
                                "Scoring..."
                            } else {
                                "Score Consistency"
                            },
                            can_score,
                            t,
                            move |s| {
                                s.spawn_score_character_dataset(id_score_all.clone());
                            },
                        ),
                        tips,
                        score_tip,
                    ))
                    .child(tip(
                        char_secondary_btn(
                            "char-polish-small-faces",
                            if small_face_count > 0 {
                                format!("Polish Small Faces ({small_face_count})")
                            } else {
                                "Polish Small Faces".to_owned()
                            },
                            small_face_count > 0 && !gpu_busy,
                            t,
                            move |s| s.spawn_polish_character_faces(id_polish.clone()),
                        ),
                        tips,
                        polish_tip,
                    ))
                    .child(tip(
                        char_secondary_btn("char-add-custom-shot", "+ Shot", true, t, move |s| {
                            mutate_char_cfg(s, &id_add_shot, |c| {
                                let next_n = (1usize..)
                                    .find(|n| {
                                        let cand_id = format!("s2-custom-{n}");
                                        !c.shots.iter().any(|sh| sh.id == cand_id)
                                    })
                                    .unwrap_or(c.shots.len() + 1);
                                let spec = CharacterShotSpec {
                                    id: format!("s2-custom-{next_n}"),
                                    label: format!("Custom Shot {next_n}"),
                                    seed: 300 + next_n as u64,
                                    ..CharacterShotSpec::default()
                                };
                                c.pack_size = CharacterPackSize::Custom;
                                c.shots.push(spec);
                                c.custom_shot_count = (c.stage2_shot_count() as u32).clamp(8, 64);
                            });
                        }),
                        tips,
                        "Append a custom Stage 2 shot slot (editable in Advanced JSON)",
                    ))
                    .child(tip(
                        char_primary_btn(
                            "char-run-stage2",
                            "Run Stage 2 (Dataset)",
                            can_run_stage2,
                            t,
                            accent,
                            move |s| {
                                s.enqueue_character_shots(
                                    id_run_s2.clone(),
                                    CharacterRunMode::Stage2Dataset,
                                    true,
                                );
                            },
                        ),
                        tips,
                        s2_btn_tip,
                    )),
            ),
    );

    let mut stage2_col = col().key("char-s2-shots").w_full().gap(4.0);
    let mut seen_s2_keys: BTreeMap<String, usize> = BTreeMap::new();
    for shot in cfg
        .shots
        .iter()
        .filter(|sh| sh.stage == CharacterStage::Stage2Dataset)
    {
        let ui_key = unique_shot_ui_key(&shot.id, &mut seen_s2_keys);
        stage2_col = stage2_col.child(render_shot_row(
            s,
            item,
            shot,
            &ui_key,
            cfg,
            id_base,
            false,
            ref_support,
            hero_ref_count,
            can_run,
            shot_statuses.get(&shot.id).copied(),
            tips,
            t,
            accent,
            sem,
        ));
    }
    form.child(stage2_col)
}

#[allow(clippy::too_many_arguments)]
fn render_lora_handoff_card(
    handle: &ProjectHandle,
    cfg: &CharacterDatasetConfig,
    id_base: &str,
    cov: &DatasetCoverageSummary,
    hero_ref_count: usize,
    total_for_lora: usize,
    eff_phrase: &str,
    tips: bool,
    t: Theme,
    accent: Color,
) -> El {
    let linked_lora_exists = cfg
        .linked_lora_work_item_id
        .as_deref()
        .is_some_and(|lid| handle.project.work_items.iter().any(|w| w.id == lid));
    let id_handoff = id_base.to_owned();
    let linked_open_id = cfg.linked_lora_work_item_id.clone();

    let mut handoff_btns = row().flex_wrap().items_center().gap(8.0).child(tip(
        char_primary_btn(
            "char-create-lora",
            if linked_lora_exists {
                format!("Update Linked LoRA ({total_for_lora} imgs) ->")
            } else {
                format!("Create LoRA Trainer ({total_for_lora} imgs) ->")
            },
            total_for_lora > 0,
            t,
            accent,
            move |s| s.create_or_update_lora_from_character(id_handoff.clone()),
        ),
        tips,
        "Create or update a +LoRA work item (Character preset) pre-loaded with your Hero + selected curated shots, anti-bleed captions, and trigger phrase",
    ));
    if linked_lora_exists && let Some(lid) = linked_open_id {
        handoff_btns = handoff_btns.child(char_secondary_btn(
            "char-open-linked-lora",
            "Open LoRA Item",
            true,
            t,
            move |s| {
                s.expanded_items.insert(lid.clone());
                s.select_tree_node(TreeSelection::WorkItemConfig(lid.clone()));
            },
        ));
    }

    let hero_prefix = match hero_ref_count {
        0 => "0 Hero refs".to_owned(),
        1 => "Hero".to_owned(),
        n => format!("{n} Hero refs"),
    };

    col()
        .key("char-lora-handoff-card")
        .w_full()
        .padding(10.0)
        .gap(6.0)
        .radius(radius::MD)
        .fill(accent.alpha(0.10))
        .border(1.0, accent.alpha(0.45))
        .child(
            text("LORA TRAINING HANDOFF")
                .font(type_::SECTION)
                .color(accent),
        )
        .child(
            text(format!(
                "Exports {hero_prefix} + {} curated shot(s) with anti-bleed captions bound to \"{}\" into a Character-preset +LoRA work item ready for FLUX.2-klein, FLUX.1, Z-Image, Qwen-Image, or SDXL training.",
                cov.selected_count,
                if eff_phrase.is_empty() {
                    "ohwx person"
                } else {
                    eff_phrase
                }
            ))
            .max_w_full()
            .font(type_::MONO_CAPTION)
            .color(t.text_secondary)
            .wrap(),
        )
        .child(handoff_btns)
}

#[allow(clippy::too_many_arguments)]
fn render_shot_row(
    s: &State,
    item: &WorkItem,
    shot: &CharacterShotSpec,
    ui_key: &str,
    cfg: &CharacterDatasetConfig,
    item_id: &str,
    is_stage1: bool,
    ref_support: ReferenceSupport,
    hero_ref_count: usize,
    can_run: bool,
    live_status: Option<ShotLiveStatus>,
    tips: bool,
    t: Theme,
    accent: Color,
    sem: SemanticColors,
) -> El {
    let is_expanded = s.expanded_character_shot_id.as_deref() == Some(shot.id.as_str());
    let sid_expand = shot.id.clone();
    let cands = cfg.candidates.get(&shot.id);
    let inspected_oid = s
        .inspected_character_candidates
        .get(&(item_id.to_owned(), shot.id.clone()))
        .map(String::as_str);
    let active_cand = cands.and_then(|list| {
        inspected_oid
            .and_then(|oid| list.iter().find(|c| c.output_id == oid))
            .or_else(|| list.iter().find(|c| c.selected))
            .or_else(|| list.iter().find(|c| c.promoted_anchor))
            .or_else(|| list.last())
    });
    let thresh = cfg.effective_threshold_for_shot(shot);

    let id_toggle = item_id.to_owned();
    let sid_toggle = shot.id.clone();
    let id_reroll = item_id.to_owned();
    let sid_reroll = shot.id.clone();
    let is_custom_shot = shot.id.starts_with("s2-custom-");

    let mut right_controls = row()
        .key(format!("char-shot-ctrl-{ui_key}"))
        .flex_wrap()
        .max_w_full()
        .items_center()
        .gap(4.0);

    if let Some(st) = live_status {
        let (lbl, col_fg, col_bg) = match st {
            ShotLiveStatus::Running => ("Running", accent, accent.alpha(0.18)),
            ShotLiveStatus::Queued => ("Queued", t.text_secondary, t.control_track),
        };
        right_controls = right_controls
            .child(status_badge(lbl, col_fg, col_bg).key(format!("char-shot-live-{ui_key}")));
    }

    if let Some(cand) = active_cand {
        if let Some(sc) = cand.effective_score() {
            let sc_col = if sc >= thresh + 0.10 {
                sem.ok
            } else if sc >= thresh {
                sem.warn
            } else {
                sem.danger
            };
            let prefix = if cand.identity_score.is_some() {
                "ID"
            } else {
                "VLM"
            };
            let sc_tip = cand.vision_note.clone().unwrap_or_else(|| {
                format!(
                    "Identity consistency score {sc:.2} (threshold {thresh:.2}, face {}px)",
                    cand.face_px
                )
            });
            right_controls = right_controls.child(tip(
                status_badge(format!("{prefix} {sc:.2}"), sc_col, sc_col.alpha(0.18))
                    .key(format!("char-shot-score-{ui_key}")),
                tips,
                sc_tip,
            ));
        }
        if let Some(yaw) = cand.yaw_short_label() {
            right_controls = right_controls.child(
                status_badge(yaw, t.text_secondary, t.control_track)
                    .key(format!("char-shot-yaw-{ui_key}")),
            );
        }
        if cand.duplicate_of.is_some() {
            right_controls = right_controls.child(tip(
                status_badge("Dup", sem.warn, sem.warn.alpha(0.20))
                    .key(format!("char-shot-dup-{ui_key}")),
                tips,
                "Near-duplicate of another shot detected — consider re-rolling with a new seed",
            ));
        }

        if is_stage1 {
            let id_anc = item_id.to_owned();
            let sid_anc = shot.id.clone();
            let oid_anc = cand.output_id.clone();
            let promoted = cand.promoted_anchor;
            right_controls = right_controls.child(tip(
                el().key(format!("char-promote-{ui_key}"))
                    .role("button")
                    .label(format!("Toggle anchor promotion for {}", shot.label))
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .px(6.0)
                    .py(2.0)
                    .radius(4.0)
                    .fill(if promoted { sem.ok } else { t.control_track })
                    .hover_fill(if promoted {
                        sem.ok.mix(Color::WHITE, 0.10)
                    } else {
                        t.hover
                    })
                    .on_press(move |s: &mut State| {
                        s.inspected_character_candidates
                            .insert((id_anc.clone(), sid_anc.clone()), oid_anc.clone());
                        mutate_char_cfg(s, &id_anc, |c| {
                            c.toggle_anchor_promotion(&sid_anc, &oid_anc);
                        });
                    })
                    .child(
                        text(if promoted { "Anchored" } else { "Anchor" })
                            .font(type_::MONO_CAPTION)
                            .color(if promoted { t.knob } else { t.text }),
                    ),
                tips,
                "Promote this Stage 1 candidate as the active multi-reference anchor for this angle in Stage 2 (replaces any prior anchor on this shot)",
            ));
        }

        let id_keep = item_id.to_owned();
        let sid_keep = shot.id.clone();
        let oid_keep = cand.output_id.clone();
        let is_kept = cand.selected;
        let keep_label = if is_kept {
            "In LoRA"
        } else if is_stage1 {
            "LoRA"
        } else {
            "Pick LoRA"
        };
        let keep_tip = if is_kept {
            "This candidate is picked for the +LoRA training dataset — click to exclude this shot from LoRA"
        } else {
            "Pick this candidate for the +LoRA training dataset for this shot (replaces any prior LoRA pick on this shot)"
        };
        right_controls = right_controls.child(tip(
            el().key(format!("char-keep-{ui_key}"))
                .role("button")
                .label(format!("Toggle LoRA dataset pick for {}", shot.label))
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(6.0)
                .py(2.0)
                .radius(4.0)
                .fill(if is_kept { accent } else { t.control_track })
                .hover_fill(if is_kept {
                    accent.mix(Color::WHITE, 0.12)
                } else {
                    t.hover
                })
                .on_press(move |s: &mut State| {
                    s.inspected_character_candidates
                        .insert((id_keep.clone(), sid_keep.clone()), oid_keep.clone());
                    mutate_char_cfg(s, &id_keep, |c| {
                        c.set_candidate_selected(&sid_keep, &oid_keep, !is_kept);
                    });
                })
                .child(
                    text(keep_label)
                        .font(type_::MONO_CAPTION)
                        .color(if is_kept { t.knob } else { t.text }),
                ),
            tips,
            keep_tip,
        ));

        let rel_prev = cand.rel_path.clone();
        let id_prev = item_id.to_owned();
        let sid_prev = shot.id.clone();
        let oid_prev = cand.output_id.clone();
        right_controls = right_controls.child(tip(
            el().key(format!("char-preview-{ui_key}"))
                .role("button")
                .label(format!("Preview {}", shot.label))
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(6.0)
                .py(2.0)
                .radius(4.0)
                .fill(t.control_track)
                .hover_fill(t.hover)
                .on_press(move |s: &mut State| {
                    s.inspected_character_candidates
                        .insert((id_prev.clone(), sid_prev.clone()), oid_prev.clone());
                    s.spawn_load_preview(rel_prev.clone());
                })
                .child(text("View").font(type_::MONO_CAPTION).color(t.text)),
            tips,
            "Preview this generated candidate in the right Preview pane",
        ));
    }

    let reroll_base = el()
        .key(format!("char-reroll-{ui_key}"))
        .role("button")
        .label(format!("Re-roll {}", shot.label))
        .focusable(can_run)
        .aria_disabled(!can_run)
        .px(6.0)
        .py(2.0)
        .radius(4.0)
        .fill(t.control_track)
        .opacity(if can_run { 1.0 } else { 0.45 })
        .child(text("Re-roll").font(type_::MONO_CAPTION).color(if can_run {
            t.text
        } else {
            t.text_secondary
        }));
    let reroll_btn = if can_run {
        reroll_base
            .cursor(Cursor::Pointer)
            .hover_fill(accent.alpha(0.22))
            .on_press(move |s: &mut State| {
                s.enqueue_character_shots(
                    id_reroll.clone(),
                    CharacterRunMode::SingleShot {
                        shot_id: sid_reroll.clone(),
                        reroll_seed: true,
                    },
                    true,
                );
            })
    } else {
        reroll_base
    };
    right_controls = right_controls.child(tip(
        reroll_btn,
        tips,
        "Generate a fresh random-seed candidate for just this shot",
    ));

    if is_custom_shot {
        let id_del_shot = item_id.to_owned();
        let sid_del_shot = shot.id.clone();
        right_controls = right_controls.child(tip(
            el().key(format!("char-shot-del-{ui_key}"))
                .role("button")
                .label(format!("Delete custom shot {}", shot.label))
                .focusable(true)
                .cursor(Cursor::Pointer)
                .size(18.0, 18.0)
                .radius(4.0)
                .center()
                .hover_fill(sem.danger.alpha(0.28))
                .on_press(move |s: &mut State| {
                    s.inspected_character_candidates
                        .remove(&(id_del_shot.clone(), sid_del_shot.clone()));
                    if s.expanded_character_shot_id.as_deref() == Some(sid_del_shot.as_str()) {
                        s.expanded_character_shot_id = None;
                    }
                    mutate_char_cfg(s, &id_del_shot, |c| {
                        c.remove_custom_shot(&sid_del_shot);
                    });
                })
                .child(text("x").font(type_::MONO_CAPTION).color(t.text_secondary)),
            tips,
            "Delete this custom Stage 2 shot slot",
        ));
    }

    let grid_bypasses_en = is_stage1 && cfg.use_turnaround_grid_stage1;
    let mut card = col()
        .key(format!("char-shot-row-{ui_key}"))
        .w_full()
        .px(8.0)
        .py(5.0)
        .gap(4.0)
        .radius(radius::SM)
        .fill(t.bg.alpha(if shot.enabled || grid_bypasses_en {
            0.58
        } else {
            0.28
        }))
        .border(1.0, t.card_border)
        .child(
            row()
                .key(format!("char-shot-hdr-{ui_key}"))
                .w_full()
                .flex_wrap()
                .items_center()
                .justify_between()
                .gap(6.0)
                .child(
                    row()
                        .shrink()
                        .min_w(0.0)
                        .items_center()
                        .gap(6.0)
                        .child(
                            el().key(format!("char-en-{ui_key}"))
                                .role("checkbox")
                                .checked(shot.enabled)
                                .label(format!("Enable {}", shot.label))
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .size(16.0, 16.0)
                                .radius(3.0)
                                .center()
                                .opacity(if grid_bypasses_en { 0.45 } else { 1.0 })
                                .fill(if shot.enabled {
                                    accent
                                } else {
                                    t.control_track
                                })
                                .hover_fill(if shot.enabled {
                                    accent.mix(Color::WHITE, 0.14)
                                } else {
                                    t.hover
                                })
                                .on_press(move |s: &mut State| {
                                    mutate_char_cfg(s, &id_toggle, |c| {
                                        if let Some(sh) =
                                            c.shots.iter_mut().find(|x| x.id == sid_toggle)
                                        {
                                            sh.enabled = !sh.enabled;
                                        }
                                    });
                                })
                                .child(
                                    text(if shot.enabled { "✓" } else { "" })
                                        .font(type_::MONO_CAPTION)
                                        .color(t.knob),
                                ),
                        )
                        .child(status_badge(
                            shot.category.short_label(),
                            t.text_secondary,
                            t.control_track,
                        ))
                        .child(tip(
                            el().key(format!("char-expand-{ui_key}"))
                                .role("button")
                                .label(format!("Inspect prompt & caption for {}", shot.label))
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .shrink()
                                .min_w(0.0)
                                .on_press(move |s: &mut State| {
                                    if s.expanded_character_shot_id.as_deref()
                                        == Some(sid_expand.as_str())
                                    {
                                        s.expanded_character_shot_id = None;
                                    } else {
                                        s.expanded_character_shot_id = Some(sid_expand.clone());
                                    }
                                })
                                .child(
                                    text(format!(
                                        "{} {}",
                                        if is_expanded { "▾" } else { "▸" },
                                        shot.label
                                    ))
                                    .shrink()
                                    .min_w(0.0)
                                    .font(type_::LABEL)
                                    .color(if shot.enabled || grid_bypasses_en {
                                        t.text
                                    } else {
                                        t.text_secondary
                                    })
                                    .truncate(),
                                ),
                            tips,
                            "Click to inspect the composed adapter prompt and anti-bleed LoRA training caption for this shot",
                        )),
                )
                .child(right_controls),
        );

    if let Some(list) = cands
        && !list.is_empty()
    {
        let active_oid = active_cand.map(|c| c.output_id.as_str());
        let mut pills = row()
            .key(format!("char-shot-cands-{ui_key}"))
            .w_full()
            .flex_wrap()
            .items_center()
            .gap(4.0)
            .child(
                text("Candidates:")
                    .key(format!("char-shot-cands-lbl-{ui_key}"))
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary),
            );
        for (c_idx, cand) in list.iter().enumerate() {
            let id_pick = item_id.to_owned();
            let sid_pick = shot.id.clone();
            let oid_pick = cand.output_id.clone();
            let rel_pick = cand.rel_path.clone();
            let id_rm = item_id.to_owned();
            let sid_rm = shot.id.clone();
            let oid_rm = cand.output_id.clone();
            let rel_rm = cand.rel_path.clone();
            let is_active = active_oid == Some(cand.output_id.as_str());
            let mut badges = String::new();
            if cand.promoted_anchor {
                badges.push('★');
            }
            if cand.selected {
                badges.push('✓');
            }
            let badge_suffix = if badges.is_empty() {
                String::new()
            } else {
                format!(" {badges}")
            };
            let lbl = match cand.effective_score() {
                Some(sc) => format!("#{}{badge_suffix} ({sc:.2})", c_idx + 1),
                None => format!("#{}{badge_suffix}", c_idx + 1),
            };
            let pill_fill = if is_active && cand.selected {
                accent
            } else if cand.selected {
                accent.alpha(0.24)
            } else if is_active {
                t.hover
            } else if cand.promoted_anchor {
                sem.ok.alpha(0.18)
            } else {
                t.control_track
            };
            let pill_hover = if is_active && cand.selected {
                accent.mix(Color::WHITE, 0.12)
            } else if cand.selected {
                accent.alpha(0.34)
            } else {
                t.hover
            };
            let pill_fg = if is_active && cand.selected {
                t.knob
            } else if cand.selected {
                accent
            } else if cand.promoted_anchor {
                sem.ok
            } else {
                t.text
            };
            let pill_btn = el()
                .key(format!("char-cand-{ui_key}-{c_idx}"))
                .role("button")
                .label(format!(
                    "Inspect candidate {} for {}",
                    c_idx + 1,
                    shot.label
                ))
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(6.0)
                .py(1.0)
                .radius(3.0)
                .fill(pill_fill)
                .hover_fill(pill_hover)
                .on_press(move |s: &mut State| {
                    s.inspected_character_candidates
                        .insert((id_pick.clone(), sid_pick.clone()), oid_pick.clone());
                    s.spawn_load_preview(rel_pick.clone());
                })
                .child(text(lbl).font(type_::MONO_CAPTION).color(pill_fg));
            let mut role_notes: Vec<&str> = Vec::new();
            if cand.promoted_anchor {
                role_notes.push("promoted Stage 1 anchor");
            }
            if cand.selected {
                role_notes.push("picked for LoRA training");
            }
            let pill_tip = if role_notes.is_empty() {
                format!(
                    "Candidate #{} (seed {}) — click to inspect & preview without changing your Anchor or LoRA pick.",
                    c_idx + 1,
                    cand.seed
                )
            } else {
                format!(
                    "Candidate #{} (seed {}) — {}. Click to inspect & preview without changing your Anchor or LoRA pick.",
                    c_idx + 1,
                    cand.seed,
                    role_notes.join(", ")
                )
            };
            let rm_btn =
                el().key(format!("char-cand-rm-{ui_key}-{c_idx}"))
                    .role("button")
                    .label(format!(
                        "Remove candidate {} from {}",
                        c_idx + 1,
                        shot.label
                    ))
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .px(4.0)
                    .py(1.0)
                    .radius(3.0)
                    .fill(pill_fill)
                    .hover_fill(sem.danger.alpha(0.35))
                    .on_press(move |s: &mut State| {
                        let key = (id_rm.clone(), sid_rm.clone());
                        let was_inspected = s
                            .inspected_character_candidates
                            .get(&key)
                            .is_some_and(|oid| oid == &oid_rm);
                        let was_previewed = matches!(
                            &s.preview,
                            crate::workspace::PreviewContent::Image { rel_path, .. }
                                if rel_path == &rel_rm
                        );
                        mutate_char_cfg(s, &id_rm, |c| {
                            c.remove_candidate(&sid_rm, &oid_rm);
                        });
                        let fallback = s
                            .active_project
                            .as_ref()
                            .and_then(|h| h.project.work_items.iter().find(|w| w.id == id_rm))
                            .and_then(|w| w.tuning.character_dataset.candidates.get(&sid_rm))
                            .and_then(|remaining| {
                                remaining
                                    .iter()
                                    .find(|c| c.selected)
                                    .or_else(|| remaining.iter().find(|c| c.promoted_anchor))
                                    .or_else(|| remaining.get(c_idx.min(remaining.len() - 1)))
                                    .map(|c| (c.output_id.clone(), c.rel_path.clone()))
                            });
                        if let Some((next_oid, next_rel)) = fallback {
                            if was_inspected {
                                s.inspected_character_candidates.insert(key, next_oid);
                            }
                            if was_previewed {
                                s.spawn_load_preview(next_rel);
                            }
                        } else {
                            s.inspected_character_candidates.remove(&key);
                        }
                    })
                    .child(text("×").font(type_::MONO_CAPTION).color(
                        if is_active && cand.selected {
                            t.knob
                        } else {
                            t.text_secondary
                        },
                    ));
            let mut chip = row()
                .key(format!("char-cand-chip-{ui_key}-{}", cand.output_id))
                .items_center()
                .gap(1.0)
                .radius(3.0)
                .child(tip(pill_btn, tips, pill_tip))
                .child(tip(
                    rm_btn,
                    tips,
                    format!(
                        "Remove candidate #{} from this shot's list (remaining candidates shift down; keeps the file in Outputs)",
                        c_idx + 1
                    ),
                ));
            if is_active {
                chip = chip.border(1.5, t.text.alpha(0.75));
            } else if cand.selected {
                chip = chip.border(1.0, accent);
            } else if cand.promoted_anchor {
                chip = chip.border(1.0, sem.ok.alpha(0.7));
            }
            pills = pills.child(chip);
        }
        card = card.child(pills);
    }

    if !cfg.concept_tags.is_empty() {
        let mut tag_row = row()
            .key(format!("char-shot-tags-{ui_key}"))
            .w_full()
            .flex_wrap()
            .items_center()
            .gap(4.0)
            .child(
                text("Tags:")
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary),
            );
        for tag in &cfg.concept_tags {
            let active = shot.concept_tag_ids.iter().any(|id| id == &tag.id);
            let eligible = tag.scope.matches_shot(shot);
            let id_tg = item_id.to_owned();
            let sid_tg = shot.id.clone();
            let tid_tg = tag.id.clone();
            let lbl = if active {
                format!("✓ {}", tag.display_name())
            } else {
                format!("+ {}", tag.display_name())
            };
            let tip_msg = if active {
                format!(
                    "Active on this shot: prompt injects visual description, LoRA caption emits `{}`. Click to switch this shot to an untagged contrast shot.",
                    tag.effective_caption_phrase()
                )
            } else if eligible {
                format!(
                    "Untagged contrast shot for `{}` (prevents bleed into main trigger). Click to tag this shot with `{}`.",
                    tag.display_name(),
                    tag.display_name()
                )
            } else {
                format!(
                    "Outside `{}` visibility scope ({}), click to manually override on this shot.",
                    tag.display_name(),
                    tag.scope.short_label()
                )
            };
            tag_row = tag_row.child(tip(
                el().key(format!("char-shot-tag-{ui_key}-{}", tag.id))
                    .role("button")
                    .label(format!("Toggle {} on {}", tag.display_name(), shot.label))
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .px(6.0)
                    .py(2.0)
                    .radius(4.0)
                    .fill(if active {
                        accent.alpha(0.22)
                    } else {
                        t.control_track.alpha(if eligible { 0.8 } else { 0.4 })
                    })
                    .hover_fill(if active { accent.alpha(0.32) } else { t.hover })
                    .border(
                        1.0,
                        if active {
                            accent.alpha(0.75)
                        } else {
                            Color::TRANSPARENT
                        },
                    )
                    .on_press(move |s: &mut State| {
                        mutate_char_cfg(s, &id_tg, |c| {
                            c.toggle_shot_concept_tag(&sid_tg, &tid_tg);
                        });
                    })
                    .child(text(lbl).font(type_::MONO_CAPTION).color(if active {
                        accent
                    } else {
                        t.text_secondary
                    })),
                tips,
                tip_msg,
            ));
        }
        card = card.child(tag_row);
    }

    if is_expanded {
        let model_profile =
            CharacterModelProfile::resolve(item.adapter, &item.model_id, cfg.domain);
        let anchor_cnt = if is_stage1 {
            hero_ref_count.clamp(1, 2)
        } else {
            match ref_support {
                ReferenceSupport::MultiRef => {
                    let h = hero_ref_count.min(2);
                    let a = cfg
                        .promoted_anchor_outputs()
                        .len()
                        .min(model_profile.max_references.saturating_sub(h));
                    (h + a).max(1)
                }
                ReferenceSupport::SingleRef | ReferenceSupport::Img2ImgOnly => 1,
            }
        };
        let composed = cfg.compose_shot_prompt(item.adapter, &item.model_id, shot, anchor_cnt);
        let caption = cfg.build_anti_bleed_caption(shot);
        let eff_neg = cfg.effective_negative_prompt(item.adapter, &item.model_id);
        let mut details = col()
            .key(format!("char-shot-details-{ui_key}"))
            .w_full()
            .padding(6.0)
            .gap(4.0)
            .radius(4.0)
            .fill(t.card.alpha(0.55))
            .border(1.0, t.card_border)
            .child(
                text(format!(
                    "{}×{} · seed {} · target yaw: {} · {}",
                    shot.width,
                    shot.height,
                    shot.seed,
                    format_yaw_label(&shot.expected_yaw),
                    model_profile.profile_label,
                ))
                .max_w_full()
                .font(type_::MONO_CAPTION)
                .color(accent)
                .wrap(),
            )
            .child(
                text(format!("Prompt: {composed}"))
                    .max_w_full()
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary)
                    .wrap(),
            )
            .child(
                text(format!("LoRA Caption: {caption}"))
                    .max_w_full()
                    .font(type_::MONO_CAPTION)
                    .color(t.text)
                    .wrap(),
            );
        if model_profile.supports_negative && !eff_neg.is_empty() {
            details = details.child(
                text(format!("Negative: {eff_neg}"))
                    .max_w_full()
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary)
                    .wrap(),
            );
        }
        card = card.child(details);
    }

    card
}
