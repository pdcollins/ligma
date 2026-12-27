//! Work item DAG validation, topological queue ordering, and output-to-input resolution.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt;
use std::path::Path;

use crate::project::{InputRole, OutputRecord, QueuedWorkItem, SystemConfig, WorkInput, WorkItem};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedInput {
    pub path: String,
    pub role: InputRole,
    pub from_work_item: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlannedStep {
    pub item: WorkItem,
    pub resolved_inputs: Vec<ResolvedInput>,
    #[serde(default)]
    pub audio_resolved_inputs: Vec<ResolvedInput>,
    /// Populated when `skip_existing_outputs` is enabled and this work item (plus all its
    /// upstream dependencies) matches the latest recorded output file still present on disk.
    #[serde(default)]
    pub skip_unchanged_output: Option<String>,
    /// Optional `.provenance/` backup copy of `skip_unchanged_output` so deleting or clearing
    /// `outputs/` mid-bundle never fails remote job bundling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skip_unchanged_backup: Option<String>,
    /// When this step is an ephemeral seed variation of an existing project work item,
    /// holds the base work item's ID so prompt expansion / Vision I2T deduplication and
    /// live UI progress tracking can group variations without adding items to the project.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variation_of: Option<String>,
    /// Original project `WorkItem::id` when this step was planned from an immutable
    /// `QueuedWorkItem` snapshot (where `item.id` is the unique queue entry ID).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_work_item_id: Option<String>,
    /// Target `CharacterShotSpec::id` (or `"__turnaround_grid__"`) when this step was expanded
    /// from a `WorkItemKind::CharacterDataset` work item.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub character_shot_id: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum WorkItemRunState {
    #[default]
    Idle,
    Queued,
    Running {
        step: u32,
        total: u32,
        message: String,
    },
    Completed,
    Skipped,
    Failed {
        message: String,
    },
    Cancelled,
}

impl WorkItemRunState {
    pub fn is_terminal(&self) -> bool {
        matches!(
            self,
            WorkItemRunState::Completed
                | WorkItemRunState::Skipped
                | WorkItemRunState::Failed { .. }
                | WorkItemRunState::Cancelled
        )
    }

    pub fn short_label(&self) -> String {
        match self {
            WorkItemRunState::Idle => String::new(),
            WorkItemRunState::Queued => "queued".to_owned(),
            WorkItemRunState::Running { step, total, .. } if *total > 0 => {
                format!("{step}/{total}")
            }
            WorkItemRunState::Running { .. } => "running".to_owned(),
            WorkItemRunState::Completed => "done".to_owned(),
            WorkItemRunState::Skipped => "skipped".to_owned(),
            WorkItemRunState::Failed { .. } => "failed".to_owned(),
            WorkItemRunState::Cancelled => "cancelled".to_owned(),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum QueueError {
    EmptyQueue,
    MissingWorkItem {
        referenced_by: String,
        missing_id: String,
    },
    MissingOutputRecord {
        referenced_by: String,
        missing_output_id: String,
    },
    CycleDetected(Vec<String>),
}

impl fmt::Display for QueueError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            QueueError::EmptyQueue => write!(f, "no queued work items to run"),
            QueueError::MissingWorkItem {
                referenced_by,
                missing_id,
            } => write!(
                f,
                "work item `{referenced_by}` references missing upstream work item `{missing_id}`"
            ),
            QueueError::MissingOutputRecord {
                referenced_by,
                missing_output_id,
            } => write!(
                f,
                "work item `{referenced_by}` references deleted output `{missing_output_id}` — remove or replace that input before running"
            ),
            QueueError::CycleDetected(ids) => {
                write!(
                    f,
                    "dependency cycle detected among work items: {}",
                    ids.join(", ")
                )
            }
        }
    }
}

impl std::error::Error for QueueError {}

/// Plans a topologically sorted execution sequence for `target_ids` (including upstream
/// `WorkItemOutput` dependencies when `include_dependencies` is true).
///
/// When multiple items are ready simultaneously, preserves model/adapter locality first (to maximize
/// pipeline reuse in the Python worker) and then original project order.
#[cfg(test)]
pub fn plan_execution(
    items: &[WorkItem],
    target_ids: &[String],
    include_dependencies: bool,
) -> Result<Vec<PlannedStep>, QueueError> {
    plan_execution_with_history(items, &[], target_ids, include_dependencies)
}

/// Plans a topologically sorted execution sequence for `target_ids`, resolving
/// `WorkInput::OutputRef { output_id }` against `output_history` so renamed outputs
/// remain seamlessly linked to downstream work items.
pub fn plan_execution_with_history(
    items: &[WorkItem],
    output_history: &[OutputRecord],
    target_ids: &[String],
    include_dependencies: bool,
) -> Result<Vec<PlannedStep>, QueueError> {
    if target_ids.is_empty() {
        return Err(QueueError::EmptyQueue);
    }

    let by_id: HashMap<&str, (usize, &WorkItem)> = items
        .iter()
        .enumerate()
        .map(|(i, item)| (item.id.as_str(), (i, item)))
        .collect();

    // Collect the closure of required work item IDs.
    let mut selected: BTreeSet<String> = BTreeSet::new();
    let mut frontier: VecDeque<String> = VecDeque::new();
    for id in target_ids {
        if !by_id.contains_key(id.as_str()) {
            return Err(QueueError::MissingWorkItem {
                referenced_by: "<queue>".to_owned(),
                missing_id: id.clone(),
            });
        }
        if selected.insert(id.clone()) {
            frontier.push_back(id.clone());
        }
    }

    while let Some(id) = frontier.pop_front() {
        let (_, item) = by_id[id.as_str()];
        let audio_inputs_slice: &[WorkInput] = if item.audio.enabled {
            &item.audio.inputs
        } else {
            &[]
        };
        for input in item.inputs.iter().chain(audio_inputs_slice.iter()) {
            if let WorkInput::WorkItemOutput { work_item_id, .. } = input {
                if !by_id.contains_key(work_item_id.as_str()) {
                    return Err(QueueError::MissingWorkItem {
                        referenced_by: id.clone(),
                        missing_id: work_item_id.clone(),
                    });
                }
                if include_dependencies && selected.insert(work_item_id.clone()) {
                    frontier.push_back(work_item_id.clone());
                }
            }
        }
    }

    // Build in-degree table and adjacency lists over the selected subgraph.
    let mut in_degree: BTreeMap<&str, usize> = BTreeMap::new();
    let mut dependents: HashMap<&str, Vec<&str>> = HashMap::new();
    for id in &selected {
        in_degree.insert(id.as_str(), 0);
    }
    for id in &selected {
        let (_, item) = by_id[id.as_str()];
        let mut unique_deps: BTreeSet<&str> = BTreeSet::new();
        let audio_inputs_slice: &[WorkInput] = if item.audio.enabled {
            &item.audio.inputs
        } else {
            &[]
        };
        for input in item.inputs.iter().chain(audio_inputs_slice.iter()) {
            if let WorkInput::WorkItemOutput { work_item_id, .. } = input
                && selected.contains(work_item_id.as_str())
                && unique_deps.insert(work_item_id.as_str())
            {
                *in_degree.get_mut(id.as_str()).unwrap() += 1;
                dependents
                    .entry(work_item_id.as_str())
                    .or_default()
                    .push(id.as_str());
            }
        }
    }

    // Ready set: keep sorted by original index; prefer matching previous (adapter, model_id) for VRAM reuse.
    let mut ready: Vec<&str> = in_degree
        .iter()
        .filter_map(|(&id, &deg)| (deg == 0).then_some(id))
        .collect();
    ready.sort_by_key(|id| by_id[id].0);

    let mut ordered_ids: Vec<&str> = Vec::with_capacity(selected.len());
    let mut last_model_key: Option<(&str, &str)> = None;

    while !ready.is_empty() {
        let pick_idx = if let Some((prev_adapter, prev_model)) = last_model_key {
            ready
                .iter()
                .position(|id| {
                    let item = by_id[id].1;
                    item.adapter.id() == prev_adapter && item.model_id == prev_model
                })
                .unwrap_or(0)
        } else {
            0
        };
        let next_id = ready.remove(pick_idx);
        let (_, next_item) = by_id[next_id];
        last_model_key = Some((next_item.adapter.id(), next_item.model_id.as_str()));
        ordered_ids.push(next_id);

        if let Some(children) = dependents.get(next_id) {
            for &child in children {
                if let Some(deg) = in_degree.get_mut(child) {
                    *deg -= 1;
                    if *deg == 0 {
                        ready.push(child);
                    }
                }
            }
            ready.sort_by_key(|id| by_id[id].0);
        }
    }

    if ordered_ids.len() != selected.len() {
        let stuck: Vec<String> = in_degree
            .into_iter()
            .filter(|&(_, deg)| deg > 0)
            .map(|(id, _)| id.to_owned())
            .collect();
        return Err(QueueError::CycleDetected(stuck));
    }

    let resolve_list =
        |owner_id: &str, inputs: &[WorkInput]| -> Result<Vec<ResolvedInput>, QueueError> {
            let mut out = Vec::with_capacity(inputs.len());
            for input in inputs {
                match input {
                    WorkInput::AssetFile { path, role } => out.push(ResolvedInput {
                        path: path.clone(),
                        role: *role,
                        from_work_item: None,
                    }),
                    WorkInput::WorkItemOutput { work_item_id, role } => {
                        if let Some((_, upstream)) = by_id.get(work_item_id.as_str()) {
                            out.push(ResolvedInput {
                                path: upstream.output_path.clone(),
                                role: *role,
                                from_work_item: Some(work_item_id.clone()),
                            });
                        }
                    }
                    WorkInput::OutputRef { output_id, role } => {
                        if let Some(rec) = output_history.iter().find(|r| r.id == *output_id) {
                            out.push(ResolvedInput {
                                path: rec.path.clone(),
                                role: *role,
                                from_work_item: None,
                            });
                        } else {
                            return Err(QueueError::MissingOutputRecord {
                                referenced_by: owner_id.to_owned(),
                                missing_output_id: output_id.clone(),
                            });
                        }
                    }
                }
            }
            Ok(out)
        };

    let mut steps = Vec::with_capacity(ordered_ids.len());
    for id in ordered_ids {
        let (_, item) = by_id[id];
        let resolved_inputs = resolve_list(&item.id, &item.inputs)?;
        let audio_resolved_inputs = if item.audio.enabled {
            resolve_list(&item.id, &item.audio.inputs)?
        } else {
            Vec::new()
        };
        steps.push(PlannedStep {
            item: item.clone(),
            resolved_inputs,
            audio_resolved_inputs,
            skip_unchanged_output: None,
            skip_unchanged_backup: None,
            variation_of: None,
            source_work_item_id: None,
            character_shot_id: None,
        });
    }

    Ok(steps)
}

/// Plans a topologically sorted execution sequence from immutable `QueuedWorkItem` snapshots.
///
/// Each queued entry keeps its unique `QueuedWorkItem::id` as `step.item.id` (so multiple
/// queued snapshots from the same source work item never collide during execution or prompt
/// expansion) while recording `step.source_work_item_id` for output attribution.
/// Chained `WorkItemOutput` dependencies link to:
/// 1. another `QueuedWorkItem` in the same batch (if present via `linked_queue_deps`),
/// 2. a previously completed queued item's `OutputRecord` (via `completed_queue_outputs`), or
/// 3. the entry's own frozen `upstream_snapshots` (guaranteeing immutability even if live
///    project work items were later edited or deleted).
pub fn plan_queued_items_with_history(
    queued_items: &[QueuedWorkItem],
    output_history: &[OutputRecord],
    completed_queue_outputs: &BTreeMap<String, String>,
) -> Result<Vec<PlannedStep>, QueueError> {
    if queued_items.is_empty() {
        return Err(QueueError::EmptyQueue);
    }

    let batch_ids: HashSet<&str> = queued_items.iter().map(|q| q.id.as_str()).collect();
    let history_ids: HashSet<&str> = output_history.iter().map(|r| r.id.as_str()).collect();

    let rewrite_inputs = |q: &QueuedWorkItem, inputs: &[WorkInput]| -> Vec<WorkInput> {
        let dep_scope = q.variation_batch_id.as_deref().unwrap_or(q.id.as_str());
        inputs
            .iter()
            .map(|inp| match inp {
                WorkInput::WorkItemOutput { work_item_id, role } => {
                    if let Some(linked_q_id) = q.linked_queue_deps.get(work_item_id) {
                        if batch_ids.contains(linked_q_id.as_str()) {
                            return WorkInput::WorkItemOutput {
                                work_item_id: linked_q_id.clone(),
                                role: *role,
                            };
                        }
                        if let Some(out_rec_id) = completed_queue_outputs.get(linked_q_id)
                            && history_ids.contains(out_rec_id.as_str())
                        {
                            return WorkInput::OutputRef {
                                output_id: out_rec_id.clone(),
                                role: *role,
                            };
                        }
                    }
                    WorkInput::WorkItemOutput {
                        work_item_id: format!("{dep_scope}::dep::{work_item_id}"),
                        role: *role,
                    }
                }
                other => other.clone(),
            })
            .collect()
    };

    let mut virtual_items: Vec<WorkItem> = Vec::with_capacity(queued_items.len() * 2);
    let mut target_ids: Vec<String> = Vec::with_capacity(queued_items.len());
    let mut source_by_step_id: HashMap<String, String> = HashMap::new();
    let mut variation_by_step_id: HashMap<String, String> = HashMap::new();
    let mut character_shot_by_step_id: HashMap<String, String> = HashMap::new();
    let mut canonical_inputs_by_step_id: HashMap<String, (Vec<WorkInput>, Vec<WorkInput>)> =
        HashMap::new();
    let mut seen_scoped_deps: HashSet<String> = HashSet::new();

    for q in queued_items {
        let dep_scope = q.variation_batch_id.as_deref().unwrap_or(q.id.as_str());
        for snap in &q.upstream_snapshots {
            let scoped_id = format!("{dep_scope}::dep::{}", snap.id);
            if !seen_scoped_deps.insert(scoped_id.clone()) {
                continue;
            }
            canonical_inputs_by_step_id.insert(
                scoped_id.clone(),
                (snap.inputs.clone(), snap.audio.inputs.clone()),
            );
            let mut dep_item = snap.clone();
            dep_item.id = scoped_id.clone();
            dep_item.inputs = rewrite_inputs(q, &snap.inputs);
            if dep_item.audio.enabled {
                dep_item.audio.inputs = rewrite_inputs(q, &snap.audio.inputs);
            }
            source_by_step_id.insert(scoped_id, snap.id.clone());
            virtual_items.push(dep_item);
        }

        canonical_inputs_by_step_id.insert(
            q.id.clone(),
            (q.item.inputs.clone(), q.item.audio.inputs.clone()),
        );
        let mut q_item = q.item.clone();
        q_item.id = q.id.clone();
        q_item.inputs = rewrite_inputs(q, &q.item.inputs);
        if q_item.audio.enabled {
            q_item.audio.inputs = rewrite_inputs(q, &q.item.audio.inputs);
        }
        source_by_step_id.insert(q.id.clone(), q.source_work_item_id.clone());
        if let Some(var_of) = &q.variation_of {
            variation_by_step_id.insert(q.id.clone(), var_of.clone());
        }
        if let Some(shot_id) = &q.character_shot_id {
            character_shot_by_step_id.insert(q.id.clone(), shot_id.clone());
        }
        target_ids.push(q.id.clone());
        virtual_items.push(q_item);
    }

    let mut steps = plan_execution_with_history(&virtual_items, output_history, &target_ids, true)?;
    for step in &mut steps {
        step.source_work_item_id = source_by_step_id.get(&step.item.id).cloned();
        step.variation_of = variation_by_step_id.get(&step.item.id).cloned();
        step.character_shot_id = character_shot_by_step_id.get(&step.item.id).cloned();
        // Restore original canonical inputs (including WorkItemOutput links temporarily rewritten
        // to OutputRef via `completed_queue_outputs` or scoped `::dep::` IDs) now that
        // `step.resolved_inputs` holds the exact file paths. This keeps `expansion_fingerprint`
        // and `matches_prior_run` aligned with the live work item so already-expanded prompts
        // are never spuriously re-expanded on chained runs.
        if let Some((canon_inputs, canon_audio_inputs)) =
            canonical_inputs_by_step_id.remove(&step.item.id)
        {
            step.item.inputs = canon_inputs;
            if step.item.audio.enabled {
                step.item.audio.inputs = canon_audio_inputs;
            }
        }
    }
    Ok(steps)
}

/// Plans an ephemeral seed-variation batch for `base_work_item_id`.
/// Any upstream `WorkItemOutput` dependencies are planned once before the variations,
/// and then one ephemeral `PlannedStep` is emitted per seed in `seeds` without modifying
/// `items`. When `audio_seeds` is provided for a video item with audio enabled, each
/// variation also receives the corresponding audio RNG seed.
#[cfg(test)]
pub fn plan_variations_with_history(
    items: &[WorkItem],
    output_history: &[OutputRecord],
    base_work_item_id: &str,
    seeds: &[u64],
    audio_seeds: Option<&[u64]>,
) -> Result<Vec<PlannedStep>, QueueError> {
    if seeds.is_empty() {
        return Err(QueueError::EmptyQueue);
    }
    let mut base_plan =
        plan_execution_with_history(items, output_history, &[base_work_item_id.to_owned()], true)?;
    let Some(base_pos) = base_plan
        .iter()
        .position(|s| s.item.id == base_work_item_id)
    else {
        return Err(QueueError::MissingWorkItem {
            referenced_by: "<variations>".to_owned(),
            missing_id: base_work_item_id.to_owned(),
        });
    };
    let base_step = base_plan.remove(base_pos);
    let mut used_paths: HashSet<String> = HashSet::with_capacity(seeds.len());

    let mut steps = base_plan;
    for (idx, &seed) in seeds.iter().enumerate() {
        let mut var_step = base_step.clone();
        var_step.item.id = format!("{}::var-{}", base_step.item.id, idx + 1);
        var_step.item.name =
            crate::project::strip_auto_name_suffixes(&base_step.item.name).to_owned();
        var_step.item.tuning.seed = seed;
        if var_step.item.kind == crate::project::WorkItemKind::VideoGenerate
            && var_step.item.audio.enabled
            && let Some(a_seed) = audio_seeds.and_then(|s| s.get(idx).copied())
        {
            var_step.item.audio.tuning.seed = a_seed;
        }
        let base_out = crate::project::variation_output_path(&base_step.item.output_path, seed);
        let mut out_path = base_out.clone();
        let mut collision_n = 2usize;
        while !used_paths.insert(out_path.to_ascii_lowercase()) {
            out_path = match base_out.rsplit_once('.') {
                Some((stem, ext)) => format!("{stem}-v{collision_n}.{ext}"),
                None => format!("{base_out}-v{collision_n}"),
            };
            collision_n += 1;
        }
        var_step.item.output_path = out_path;
        var_step.skip_unchanged_output = None;
        var_step.source_work_item_id = Some(base_step.item.id.clone());
        var_step.variation_of = Some(base_step.item.id.clone());
        steps.push(var_step);
    }

    Ok(steps)
}

/// Evaluates `skip_existing_outputs` across a topologically sorted `steps` slice.
/// A step is marked to skip **only** when:
/// 1. `system.skip_existing_outputs` is `true`,
/// 2. None of its upstream `WorkItemOutput` dependencies are being regenerated in this batch,
/// 3. The latest `OutputRecord` for that work item matches its current prompt/model/inputs/tuning
///    (`WorkItem::matches_prior_run`) and the output file still exists on disk.
pub fn annotate_unchanged_steps(
    project_root: &Path,
    output_history: &[OutputRecord],
    system: &SystemConfig,
    steps: &mut [PlannedStep],
) {
    if !system.skip_existing_outputs {
        for step in steps {
            step.skip_unchanged_output = None;
        }
        return;
    }

    let mut regenerated_ids: HashSet<String> = HashSet::new();
    for step in steps.iter_mut() {
        // Ephemeral seed variations always execute so the requested variation count is generated.
        if step.variation_of.is_some() {
            step.skip_unchanged_output = None;
            regenerated_ids.insert(step.item.id.clone());
            continue;
        }
        let upstream_regenerated = step
            .resolved_inputs
            .iter()
            .chain(step.audio_resolved_inputs.iter())
            .any(|inp| {
                inp.from_work_item
                    .as_ref()
                    .is_some_and(|up| regenerated_ids.contains(up))
            });

        let reusable = if upstream_regenerated {
            None
        } else {
            let uses_prompt = step
                .item
                .adapter
                .capabilities(&step.item.model_id)
                .uses_prompt;
            let lookup_id = step
                .source_work_item_id
                .as_deref()
                .unwrap_or(step.item.id.as_str());
            output_history
                .iter()
                .find(|r| {
                    if r.work_item_id != lookup_id {
                        return false;
                    }
                    let prior_llm_enabled = r
                        .system_snapshot
                        .as_ref()
                        .map(|s| s.local_llm.enabled)
                        .unwrap_or(false);
                    let prior_llm_model = r
                        .system_snapshot
                        .as_ref()
                        .map(|s| s.local_llm.model_id.as_str())
                        .unwrap_or("");
                    let prior_vision_enabled = r
                        .system_snapshot
                        .as_ref()
                        .map(|s| s.vision_llm.enabled)
                        .unwrap_or(false);
                    let prior_vision_model = r
                        .system_snapshot
                        .as_ref()
                        .map(|s| s.vision_llm.model_id.as_str())
                        .unwrap_or("");
                    let has_inputs = !step.item.inputs.is_empty();
                    let llm_unchanged = !uses_prompt
                        || (prior_llm_enabled == system.local_llm.enabled
                            && (!system.local_llm.enabled
                                || prior_llm_model == system.local_llm.model_id.as_str()));
                    let vision_unchanged = !has_inputs
                        || (prior_vision_enabled == system.vision_llm.enabled
                            && (!system.vision_llm.enabled
                                || prior_vision_model == system.vision_llm.model_id.as_str()));
                    llm_unchanged
                        && vision_unchanged
                        && r.work_item_snapshot.matches_prior_run(&step.item)
                        && project_root.join(&r.path).is_file()
                })
                .map(|r| r.path.clone())
        };

        if let Some(existing_path) = reusable {
            step.skip_unchanged_output = Some(existing_path);
        } else {
            step.skip_unchanged_output = None;
            regenerated_ids.insert(step.item.id.clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::project::WorkItem;

    #[test]
    fn plans_multi_stage_flf2v_and_concat_dag_in_topological_order() {
        let mut kf0 = WorkItem::new_image("kf-0", "Keyframe 0");
        kf0.output_path = "outputs/keyframes/kf_000.png".to_owned();

        let mut kf1 = WorkItem::new_image("kf-1", "Keyframe 1");
        kf1.output_path = "outputs/keyframes/kf_001.png".to_owned();

        let mut bridge = WorkItem::new_video("bridge-0", "Bridge 0");
        bridge.inputs = vec![
            WorkInput::WorkItemOutput {
                work_item_id: "kf-0".to_owned(),
                role: InputRole::FirstFrame,
            },
            WorkInput::WorkItemOutput {
                work_item_id: "kf-1".to_owned(),
                role: InputRole::LastFrame,
            },
        ];
        bridge.output_path = "outputs/chunks/bridge_000.mp4".to_owned();

        let mut final_vid = WorkItem::new_concat("final", "Final Video");
        final_vid.inputs = vec![WorkInput::WorkItemOutput {
            work_item_id: "bridge-0".to_owned(),
            role: InputRole::VideoClip,
        }];
        final_vid.output_path = "outputs/final.mp4".to_owned();

        // Intentionally store in reverse order to verify topological sorting.
        let items = vec![final_vid, bridge, kf1, kf0];
        let plan = plan_execution(&items, &["final".to_owned()], true).unwrap();
        let ids: Vec<&str> = plan.iter().map(|s| s.item.id.as_str()).collect();
        assert_eq!(ids, vec!["kf-1", "kf-0", "bridge-0", "final"]);

        let bridge_step = &plan[2];
        assert_eq!(bridge_step.resolved_inputs.len(), 2);
        assert_eq!(
            bridge_step.resolved_inputs[0].path,
            "outputs/keyframes/kf_000.png"
        );
        assert_eq!(bridge_step.resolved_inputs[0].role, InputRole::FirstFrame);
        assert_eq!(
            bridge_step.resolved_inputs[1].path,
            "outputs/keyframes/kf_001.png"
        );
        assert_eq!(bridge_step.resolved_inputs[1].role, InputRole::LastFrame);
    }

    #[test]
    fn detects_dependency_cycles_and_missing_upstream() {
        let mut a = WorkItem::new_image("a", "A");
        a.inputs.push(WorkInput::WorkItemOutput {
            work_item_id: "b".to_owned(),
            role: InputRole::Reference,
        });
        let mut b = WorkItem::new_image("b", "B");
        b.inputs.push(WorkInput::WorkItemOutput {
            work_item_id: "a".to_owned(),
            role: InputRole::Reference,
        });

        let err = plan_execution(&[a, b], &["a".to_owned()], true).unwrap_err();
        assert!(matches!(err, QueueError::CycleDetected(_)));

        let mut c = WorkItem::new_image("c", "C");
        c.inputs.push(WorkInput::WorkItemOutput {
            work_item_id: "nonexistent".to_owned(),
            role: InputRole::Reference,
        });
        let err = plan_execution(&[c], &["c".to_owned()], true).unwrap_err();
        assert!(matches!(err, QueueError::MissingWorkItem { .. }));
    }

    #[test]
    fn annotate_unchanged_steps_skips_only_identical_items_and_propagates_upstream_changes() {
        let dir = std::env::temp_dir().join(format!("ligma-skip-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("outputs")).unwrap();
        std::fs::write(dir.join("outputs/img-1.png"), b"v1").unwrap();
        std::fs::write(dir.join("outputs/vid-1.mp4"), b"v1").unwrap();

        let mut proj = crate::project::Project::new("Skip Test");
        proj.system.skip_existing_outputs = true;

        let mut img = WorkItem::new_image("img-1", "Hero");
        img.prompt = "original prompt".to_owned();
        img.output_path = "outputs/img-1.png".to_owned();

        let mut vid = WorkItem::new_video("vid-1", "Clip");
        vid.inputs.push(WorkInput::WorkItemOutput {
            work_item_id: "img-1".to_owned(),
            role: InputRole::FirstFrame,
        });
        vid.output_path = "outputs/vid-1.mp4".to_owned();

        proj.record_output("outputs/img-1.png".to_owned(), 2, img.clone(), Vec::new());
        proj.record_output(
            "outputs/vid-1.mp4".to_owned(),
            2,
            vid.clone(),
            vec![img.clone()],
        );
        proj.work_items = vec![img, vid];

        // Case 1: Both unchanged -> both skip cleanly.
        let mut steps = plan_execution(&proj.work_items, &["vid-1".to_owned()], true).unwrap();
        annotate_unchanged_steps(&dir, &proj.output_history, &proj.system, &mut steps);
        assert_eq!(
            steps[0].skip_unchanged_output.as_deref(),
            Some("outputs/img-1.png")
        );
        assert_eq!(
            steps[1].skip_unchanged_output.as_deref(),
            Some("outputs/vid-1.mp4")
        );

        // Case 2: Updating upstream prompt invalidates BOTH upstream and downstream!
        proj.work_items[0].prompt = "updated sunset prompt".to_owned();
        let mut steps2 = plan_execution(&proj.work_items, &["vid-1".to_owned()], true).unwrap();
        annotate_unchanged_steps(&dir, &proj.output_history, &proj.system, &mut steps2);
        assert_eq!(steps2[0].skip_unchanged_output, None);
        assert_eq!(steps2[1].skip_unchanged_output, None);

        // Case 3: Restoring prompt skips again, but toggling Local LLM ON invalidates both!
        proj.work_items[0].prompt = "original prompt".to_owned();
        proj.system.local_llm.enabled = true;
        let mut steps3 = plan_execution(&proj.work_items, &["vid-1".to_owned()], true).unwrap();
        annotate_unchanged_steps(&dir, &proj.output_history, &proj.system, &mut steps3);
        assert_eq!(steps3[0].skip_unchanged_output, None);
        assert_eq!(steps3[1].skip_unchanged_output, None);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn work_item_run_state_serializes_all_variants_including_failed() {
        let variants = [
            WorkItemRunState::Idle,
            WorkItemRunState::Queued,
            WorkItemRunState::Running {
                step: 3,
                total: 20,
                message: "Denoising".to_owned(),
            },
            WorkItemRunState::Completed,
            WorkItemRunState::Skipped,
            WorkItemRunState::Failed {
                message: "CUDA out of memory".to_owned(),
            },
            WorkItemRunState::Cancelled,
        ];
        for v in variants {
            let json = serde_json::to_string(&v).expect("WorkItemRunState must serialize to JSON");
            let back: WorkItemRunState =
                serde_json::from_str(&json).expect("WorkItemRunState must deserialize from JSON");
            assert_eq!(back, v);
        }
    }

    #[test]
    fn audio_inputs_participate_in_dag_ordering_and_skip_invalidation() {
        let mut upstream = WorkItem::new_video("vid-src", "Source Clip");
        upstream.output_path = "outputs/src.mp4".to_owned();

        let mut target = WorkItem::new_video("vid-main", "Main Clip");
        target.output_path = "outputs/main.mp4".to_owned();
        target.audio.enabled = true;
        target
            .audio
            .select_model("facebook/musicgen-melody".to_owned());
        target.audio.inputs.push(WorkInput::WorkItemOutput {
            work_item_id: "vid-src".to_owned(),
            role: InputRole::AudioReference,
        });
        target.audio.inputs.push(WorkInput::AssetFile {
            path: "assets/melody.wav".to_owned(),
            role: InputRole::AudioReference,
        });

        let steps = plan_execution(&[target.clone(), upstream], &["vid-main".to_owned()], true)
            .expect("audio upstream dependency should plan cleanly");
        assert_eq!(steps.len(), 2);
        assert_eq!(steps[0].item.id, "vid-src");
        assert_eq!(steps[1].item.id, "vid-main");
        assert_eq!(steps[1].audio_resolved_inputs.len(), 2);
        assert_eq!(steps[1].audio_resolved_inputs[0].path, "outputs/src.mp4");
        assert_eq!(steps[1].audio_resolved_inputs[1].path, "assets/melody.wav");

        // Changing audio prompt invalidates prior run match.
        let mut modified = target.clone();
        modified.audio.prompt = "warm acoustic guitar soundtrack".to_owned();
        assert!(!modified.matches_prior_run(&target));
    }

    #[test]
    fn plan_variations_fans_out_from_single_upstream_and_never_skips_variations() {
        let dir = std::env::temp_dir().join(format!("ligma-var-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("outputs")).unwrap();
        std::fs::write(dir.join("outputs/base-img.png"), b"img").unwrap();

        let mut proj = crate::project::Project::new("Variations Test");
        proj.system.skip_existing_outputs = true;

        let mut img = WorkItem::new_image("img-1", "Base Image");
        img.output_path = "outputs/base-img.png".to_owned();

        let mut vid = WorkItem::new_video("vid-1", "Hero Clip");
        vid.inputs.push(WorkInput::WorkItemOutput {
            work_item_id: "img-1".to_owned(),
            role: InputRole::FirstFrame,
        });
        vid.output_path = "outputs/hero-clip.mp4".to_owned();
        vid.tuning.seed = 42;
        vid.audio.enabled = true;
        vid.audio.tuning.seed = 7;
        vid.audio.select_model("facebook/musicgen-small".to_owned());

        proj.record_output(
            "outputs/base-img.png".to_owned(),
            3,
            img.clone(),
            Vec::new(),
        );
        proj.work_items = vec![img, vid];

        let seeds = [101, 202, 303];
        let audio_seeds = [1001, 2002, 3003];
        let mut steps = plan_variations_with_history(
            &proj.work_items,
            &proj.output_history,
            "vid-1",
            &seeds,
            Some(&audio_seeds),
        )
        .expect("variation planning should succeed");

        annotate_unchanged_steps(&dir, &proj.output_history, &proj.system, &mut steps);

        assert_eq!(steps.len(), 4);
        assert_eq!(steps[0].item.id, "img-1");
        assert_eq!(steps[0].variation_of, None);
        assert_eq!(
            steps[0].skip_unchanged_output.as_deref(),
            Some("outputs/base-img.png")
        );

        for (i, &seed) in seeds.iter().enumerate() {
            let step = &steps[i + 1];
            assert_eq!(step.variation_of.as_deref(), Some("vid-1"));
            assert_eq!(step.skip_unchanged_output, None);
            assert_eq!(step.item.id, format!("vid-1::var-{}", i + 1));
            assert_eq!(step.item.tuning.seed, seed);
            assert_eq!(step.item.audio.tuning.seed, audio_seeds[i]);
            assert_eq!(
                step.item.output_path,
                format!("outputs/hero-clip-{seed}.mp4")
            );
            assert_eq!(step.resolved_inputs.len(), 1);
            assert_eq!(
                step.resolved_inputs[0].from_work_item.as_deref(),
                Some("img-1")
            );
        }
        // Original project items remain untouched.
        assert_eq!(proj.work_items.len(), 2);
        assert_eq!(proj.work_items[1].tuning.seed, 42);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn plan_queued_variations_deduplicates_shared_upstream_and_survives_partial_removal() {
        let mut proj = crate::project::Project::new("Queued Var Test");
        let mut img = WorkItem::new_image("img-1", "Base Image");
        img.output_path = "outputs/base-img.png".to_owned();

        let mut vid = WorkItem::new_video("vid-1", "Hero Clip");
        vid.output_path = "outputs/hero-clip.mp4".to_owned();
        vid.tuning.seed = 42;
        vid.audio.enabled = true;
        vid.audio.tuning.seed = 77;
        vid.audio.select_model("facebook/musicgen-small".to_owned());
        vid.inputs.push(WorkInput::WorkItemOutput {
            work_item_id: "img-1".to_owned(),
            role: InputRole::FirstFrame,
        });
        proj.work_items = vec![img, vid];

        let seeds = [111, 222, 333];
        let audio_seeds = [1001, 2002, 3003];
        let queued = proj
            .enqueue_variations_with_active("vid-1", &seeds, Some(&audio_seeds), &BTreeMap::new())
            .expect("enqueue_variations_with_active should succeed");
        assert_eq!(queued.len(), 3);
        assert_eq!(proj.queued_items.len(), 3);

        // Planning all 3 queued variations deduplicates the shared upstream `img-1` into 1 step.
        let completed = BTreeMap::new();
        let steps =
            plan_queued_items_with_history(&proj.queued_items, &proj.output_history, &completed)
                .expect("queued variation planning should succeed");
        assert_eq!(steps.len(), 4);
        assert_eq!(steps[0].variation_of, None);
        assert_eq!(steps[0].source_work_item_id.as_deref(), Some("img-1"));
        let shared_upstream_id = steps[0].item.id.clone();

        for (i, &seed) in seeds.iter().enumerate() {
            let step = &steps[i + 1];
            assert_eq!(step.variation_of.as_deref(), Some("vid-1"));
            assert_eq!(step.source_work_item_id.as_deref(), Some("vid-1"));
            assert_eq!(step.item.tuning.seed, seed);
            assert_eq!(step.item.audio.tuning.seed, audio_seeds[i]);
            assert_eq!(
                step.item.output_path,
                format!("outputs/hero-clip-{seed}.mp4")
            );
            assert_eq!(step.resolved_inputs.len(), 1);
            assert_eq!(
                step.resolved_inputs[0].from_work_item.as_deref(),
                Some(shared_upstream_id.as_str())
            );
        }

        // Removing 2 of the 3 queued variations leaves the remaining 1 self-contained.
        assert!(proj.remove_queued_item(&queued[0].id).is_some());
        assert!(proj.remove_queued_item(&queued[1].id).is_some());
        assert_eq!(proj.queued_items.len(), 1);

        let remaining_steps =
            plan_queued_items_with_history(&proj.queued_items, &proj.output_history, &completed)
                .expect("remaining single variation should still plan cleanly");
        assert_eq!(remaining_steps.len(), 2);
        assert_eq!(
            remaining_steps[0].source_work_item_id.as_deref(),
            Some("img-1")
        );
        assert_eq!(remaining_steps[1].variation_of.as_deref(), Some("vid-1"));
        assert_eq!(remaining_steps[1].item.tuning.seed, 333);
        assert_eq!(remaining_steps[1].item.audio.tuning.seed, 3003);
        assert_eq!(
            remaining_steps[1].resolved_inputs[0]
                .from_work_item
                .as_deref(),
            Some(remaining_steps[0].item.id.as_str())
        );
    }

    #[test]
    fn plan_queued_items_preserves_multiple_immutable_snapshots_and_chains() {
        let mut proj = crate::project::Project::new("Immutable Queue Plan");
        let mut img = WorkItem::new_image("img-1", "Portrait");
        img.prompt = "sunset portrait".to_owned();
        img.tuning.seed = 11;
        img.output_path = "outputs/portrait.png".to_owned();

        let mut vid = WorkItem::new_video("vid-1", "Clip");
        vid.inputs.push(WorkInput::WorkItemOutput {
            work_item_id: "img-1".to_owned(),
            role: InputRole::FirstFrame,
        });
        vid.prompt = "gentle breeze".to_owned();
        vid.output_path = "outputs/clip.mp4".to_owned();

        proj.work_items = vec![img, vid];

        // Queue Portrait (seed 11) and Clip chained to it, then edit Portrait and queue again (seed 22).
        let q_img1 = proj.enqueue_work_item("img-1").unwrap();
        let q_vid1 = proj.enqueue_work_item("vid-1").unwrap();
        proj.work_items[0].prompt = "midnight neon portrait".to_owned();
        proj.work_items[0].tuning.seed = 22;
        let q_img2 = proj.enqueue_work_item("img-1").unwrap();

        // Further edit live items — must not affect already-queued snapshots.
        proj.work_items[0].prompt = "mutated after queueing".to_owned();

        let steps = plan_queued_items_with_history(
            &proj.queued_items,
            &proj.output_history,
            &BTreeMap::new(),
        )
        .expect("immutable queue planning should succeed");

        // All 3 queued entries execute; q_img1 and q_img2 share model so they group together,
        // and q_vid1 depends directly on q_img1 (no duplicate upstream img-1!).
        assert_eq!(steps.len(), 3);
        let vid_step = steps.iter().find(|s| s.item.id == q_vid1.id).unwrap();
        assert_eq!(vid_step.source_work_item_id.as_deref(), Some("vid-1"));
        assert_eq!(vid_step.resolved_inputs.len(), 1);
        assert_eq!(
            vid_step.resolved_inputs[0].from_work_item.as_deref(),
            Some(q_img1.id.as_str())
        );

        let s1 = steps.iter().find(|s| s.item.id == q_img1.id).unwrap();
        let s2 = steps.iter().find(|s| s.item.id == q_img2.id).unwrap();
        assert_eq!(s1.item.prompt, "sunset portrait");
        assert_eq!(s1.item.tuning.seed, 11);
        assert_eq!(s1.source_work_item_id.as_deref(), Some("img-1"));
        assert_eq!(s2.item.prompt, "midnight neon portrait");
        assert_eq!(s2.item.tuning.seed, 22);
        assert_eq!(s2.source_work_item_id.as_deref(), Some("img-1"));

        // Model-locality groups q_img1 and q_img2 consecutively before switching to video model.
        assert_eq!(steps[0].item.id, q_img1.id);
        assert_eq!(steps[1].item.id, q_img2.id);
        assert_eq!(steps[2].item.id, q_vid1.id);
    }

    #[test]
    fn plan_queued_items_reuses_completed_upstream_from_earlier_batch() {
        let mut proj = crate::project::Project::new("Cross-Batch Chain");
        let mut img = WorkItem::new_image("img-1", "Base");
        img.output_path = "outputs/base.png".to_owned();
        let mut vid = WorkItem::new_video("vid-1", "Clip");
        vid.expand_prompt = true;
        vid.inputs.push(WorkInput::WorkItemOutput {
            work_item_id: "img-1".to_owned(),
            role: InputRole::FirstFrame,
        });
        vid.expanded_prompt = Some("Already expanded Wan 2.2 prompt.".to_owned());
        vid.expanded_negative_prompt = Some("blurry, jitter".to_owned());
        vid.expanded_source_hash = Some(vid.expansion_fingerprint("llm-a"));
        vid.output_path = "outputs/clip.mp4".to_owned();
        proj.work_items = vec![img.clone(), vid];

        let q_img = proj.enqueue_work_item("img-1").unwrap();
        let q_vid = proj.enqueue_work_item("vid-1").unwrap();

        // Simulate Batch 1 finishing q_img and recording its output.
        let rec = proj.record_output("outputs/base_r1.png".to_owned(), 100, img, Vec::new());
        let mut completed = BTreeMap::new();
        completed.insert(q_img.id.clone(), rec.id.clone());

        // Batch 2 plans only q_vid: should link directly to outputs/base_r1.png without re-running img-1!
        let steps = plan_queued_items_with_history(
            std::slice::from_ref(&q_vid),
            &proj.output_history,
            &completed,
        )
        .unwrap();
        assert_eq!(steps.len(), 1);
        assert_eq!(steps[0].item.id, q_vid.id);
        assert_eq!(steps[0].resolved_inputs.len(), 1);
        assert_eq!(steps[0].resolved_inputs[0].path, "outputs/base_r1.png");
        assert_eq!(steps[0].resolved_inputs[0].from_work_item, None);
        // Canonical `WorkItemOutput` input must be preserved so `expansion_fingerprint` matches
        // and the already-expanded Wan 2.2 prompt is NOT re-auto-expanded.
        assert!(matches!(
            steps[0].item.inputs.first(),
            Some(WorkInput::WorkItemOutput { work_item_id, .. }) if work_item_id == "img-1"
        ));
        assert!(
            !steps[0].item.needs_prompt_expansion("llm-a"),
            "cross-batch completed upstream must not invalidate already-expanded Wan 2.2 prompt"
        );

        // Chained queued steps in the same batch must preserve canonical `work_item_id`
        // in `step.item.inputs` while keeping ephemeral step IDs in `resolved_inputs`,
        // so `matches_prior_run` and `expansion_fingerprint` stay aligned.
        let both_steps =
            plan_queued_items_with_history(&[q_img, q_vid], &proj.output_history, &BTreeMap::new())
                .unwrap();
        assert_eq!(both_steps.len(), 2);
        assert!(matches!(
            both_steps[1].item.inputs.first(),
            Some(WorkInput::WorkItemOutput { work_item_id, .. }) if work_item_id == "img-1"
        ));
        assert_eq!(
            both_steps[1].resolved_inputs[0].from_work_item.as_deref(),
            Some(both_steps[0].item.id.as_str())
        );
    }
}
