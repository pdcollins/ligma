//! Dedicated Simple Tuning form for `+ Character` (`WorkItemKind::CharacterDataset`) work items.
//!
//! Guides the user from a single Hero character image -> Stage 1 canonical studio anchors ->
//! Stage 2 multi-reference diverse dataset -> automated identity & yaw curation -> 1-click
//! handoff into `WorkItemKind::LoraTrain`.

mod hero_workflow;
mod identity_concepts;
mod shot_row;
mod stages_lora;

use std::collections::BTreeMap;

use rune::tok::{Theme, radius, type_};
use rune::{Color, El, ScrollSpec, col, hairline, row, text};

use crate::State;
use crate::models::{ReferenceSupport, character_reference_support};
use crate::project::{
    CharacterDatasetConfig, CharacterModelProfile, CharacterScoringEngine, InputRole,
    ProjectHandle, WorkInput,
};
use crate::queue::WorkItemRunState;
use crate::ui::widgets::{
    compact_secondary_btn as char_secondary_btn, pill_row as shared_pill_row,
    section_header_with_help, semantic_colors,
};
use crate::workspace::TreeSelection;

use hero_workflow::{
    render_hero_reference_card, render_model_and_ip_adapter, render_quick_workflow_card,
};
use identity_concepts::render_identity_profile_section;
use stages_lora::{render_lora_handoff_card, render_stage1_section, render_stage2_section};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ShotLiveStatus {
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

pub(super) fn resolve_work_input_preview_path(
    handle: &ProjectHandle,
    inp: &WorkInput,
) -> Option<String> {
    handle.resolve_work_input_preview_path(inp)
}

pub(super) const LABEL_W: f32 = 108.0;

pub(super) fn mutate_char_cfg(
    s: &mut State,
    item_id: &str,
    f: impl FnOnce(&mut CharacterDatasetConfig),
) {
    s.mutate_work_item_autosave(item_id, |wi| {
        f(&mut wi.tuning.character_dataset);
        wi.tuning.character_dataset.sanitize();
    });
}

pub(super) fn pill_row(
    label: &'static str,
    tooltip: &'static str,
    pills: Vec<El>,
    tips: bool,
    t: Theme,
) -> El {
    shared_pill_row(label, LABEL_W, tooltip, pills, tips, t)
}

pub(super) fn format_yaw_label(raw: &str) -> &str {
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

pub(crate) fn simple_character_dataset_view(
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
        model_profile.max_references,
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
