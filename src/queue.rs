//! Work item DAG validation, topological queue ordering, and output-to-input resolution.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fmt;

use crate::project::{InputRole, WorkInput, WorkItem};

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
    Failed(String),
}

impl WorkItemRunState {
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
            WorkItemRunState::Failed(_) => "failed".to_owned(),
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
pub fn plan_execution(
    items: &[WorkItem],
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
        for input in &item.inputs {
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
        for input in &item.inputs {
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

    let mut steps = Vec::with_capacity(ordered_ids.len());
    for id in ordered_ids {
        let (_, item) = by_id[id];
        let mut resolved_inputs = Vec::with_capacity(item.inputs.len());
        for input in &item.inputs {
            match input {
                WorkInput::AssetFile { path, role } => resolved_inputs.push(ResolvedInput {
                    path: path.clone(),
                    role: *role,
                    from_work_item: None,
                }),
                WorkInput::WorkItemOutput { work_item_id, role } => {
                    let (_, upstream) = by_id[work_item_id.as_str()];
                    resolved_inputs.push(ResolvedInput {
                        path: upstream.output_path.clone(),
                        role: *role,
                        from_work_item: Some(work_item_id.clone()),
                    });
                }
            }
        }
        steps.push(PlannedStep {
            item: item.clone(),
            resolved_inputs,
        });
    }

    Ok(steps)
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
}
