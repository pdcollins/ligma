use std::collections::BTreeMap;

use rune::tok::{Theme, radius, type_};
use rune::{Color, El, col, hairline, row, text};

use crate::State;
use crate::models::ReferenceSupport;
use crate::project::{
    CharacterDatasetConfig, CharacterPackSize, CharacterRunMode, CharacterShotSpec, CharacterStage,
    DatasetCoverageSummary, ProjectHandle, WorkItem,
};
use crate::ui::widgets::{
    SemanticColors, compact_primary_btn as char_primary_btn,
    compact_secondary_btn as char_secondary_btn, simple_toggle_row, status_badge, tip,
};
use crate::workspace::TreeSelection;

use super::{ShotLiveStatus, mutate_char_cfg};

use super::shot_row::render_shot_row;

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
pub(super) fn render_stage1_section(
    mut form: El,
    s: &State,
    item: &WorkItem,
    cfg: &CharacterDatasetConfig,
    id_base: &str,
    cov: &DatasetCoverageSummary,
    ref_support: ReferenceSupport,
    hero_ref_count: usize,
    max_stage2_anchors: usize,
    max_total_refs: usize,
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
            "OFF (recommended): generates 8 full-resolution individual studio angles (front, 3/4 left & right, left & right profiles, full-body front & left/right profiles). ON: renders a fast single-pass 2x2 turnaround grid (front, 3/4 left, left profile, full-body) and auto-splits it into 4 anchors.",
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
                "Note: {0} anchors promoted — Stage 2 MultiRef automatically selects the closest-angle {max_stage2_anchors} anchor(s) per shot alongside {1} Hero reference(s) ({max_total_refs} total max).",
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
pub(super) fn render_stage2_section(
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
                                c.custom_shot_count = (c.stage2_shot_count() as u32).clamp(
                                    crate::project::character_presets::MIN_STAGE2_SHOT_COUNT_OVERRIDE as u32,
                                    crate::project::character_presets::MAX_STAGE2_SHOT_COUNT_OVERRIDE as u32,
                                );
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
pub(super) fn render_lora_handoff_card(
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
