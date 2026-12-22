use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use crate::config::QueueBehavior;
use crate::project::{WorkInput, WorkItem};
use crate::queue::WorkItemRunState;
use crate::worker::QueueRunEvent;
use crate::workspace::{PreviewContent, TreeNavNode, TreeSelection};
use crate::{AppEvent, State};

/// Normalizes ephemeral immutable-queue step IDs (`QueuedWorkItem::id` / `::dep::`) inside
/// `item.id` and its `WorkInput::WorkItemOutput` references back to canonical project
/// `WorkItem::id`s so `OutputRecord` provenance, `skip_existing_outputs`, and `Restore`
/// stay consistent across runs.
fn normalize_work_item_ids(item: &mut WorkItem, source_map: &BTreeMap<String, String>) {
    if let Some(src) = source_map.get(&item.id) {
        item.id = src.clone();
    }
    for inp in item.inputs.iter_mut().chain(item.audio.inputs.iter_mut()) {
        if let WorkInput::WorkItemOutput { work_item_id, .. } = inp
            && let Some(src) = source_map.get(work_item_id)
        {
            *work_item_id = src.clone();
        }
    }
}

impl State {
    /// Returns the work item ID currently focused in the tree, excluding reference input
    /// selections (`WorkItemInput` / `WorkItemAudioInput`) which preview an attached input
    /// rather than the work item's own output.
    fn selected_non_input_work_item_id(&self) -> Option<&str> {
        match &self.tree_selection {
            TreeSelection::WorkItemInput { .. } | TreeSelection::WorkItemAudioInput { .. } => None,
            other => other.work_item_id().or(match self.tree_nav_focus.as_ref() {
                Some(TreeNavNode::WorkItemHeader(id) | TreeNavNode::WorkItemOutput(id)) => {
                    Some(id.as_str())
                }
                _ => None,
            }),
        }
    }

    /// Returns `true` only when a newly completed output should populate the Preview pane
    /// without hijacking whatever the user is currently previewing or focusing.
    fn should_auto_preview_completed_item(
        &self,
        source_work_item_id: &str,
        output_path: &str,
    ) -> bool {
        match &self.preview {
            PreviewContent::Image { .. }
            | PreviewContent::Video { .. }
            | PreviewContent::Audio { .. }
            | PreviewContent::Report(_) => false,
            PreviewContent::Empty => {
                (self.tree_selection == TreeSelection::None && self.tree_nav_focus.is_none())
                    || self.selected_non_input_work_item_id() == Some(source_work_item_id)
            }
            PreviewContent::Missing(missing_path) => {
                missing_path == output_path
                    || self.selected_non_input_work_item_id() == Some(source_work_item_id)
            }
            PreviewContent::PendingUpstream { .. } => {
                let Some(handle) = self.active_project.as_ref() else {
                    return false;
                };
                match &self.tree_selection {
                    TreeSelection::WorkItemInput {
                        work_item_id,
                        input_idx,
                    } => handle
                        .project
                        .work_items
                        .iter()
                        .find(|w| w.id == *work_item_id)
                        .and_then(|w| w.inputs.get(*input_idx))
                        .is_some_and(|inp| {
                            matches!(
                                inp,
                                WorkInput::WorkItemOutput { work_item_id: up_id, .. }
                                    if up_id == source_work_item_id
                            )
                        }),
                    TreeSelection::WorkItemAudioInput {
                        work_item_id,
                        input_idx,
                    } => handle
                        .project
                        .work_items
                        .iter()
                        .find(|w| w.id == *work_item_id)
                        .and_then(|w| w.audio.inputs.get(*input_idx))
                        .is_some_and(|inp| {
                            matches!(
                                inp,
                                WorkInput::WorkItemOutput { work_item_id: up_id, .. }
                                    if up_id == source_work_item_id
                            )
                        }),
                    _ => false,
                }
            }
        }
    }

    /// Returns `true` only when a failed work item's report should appear automatically in
    /// the Preview pane without displacing an active media/report preview.
    fn should_auto_preview_failed_item(&self, source_work_item_id: &str) -> bool {
        matches!(
            self.preview,
            PreviewContent::Empty | PreviewContent::Missing(_)
        ) && ((self.tree_selection == TreeSelection::None && self.tree_nav_focus.is_none())
            || self.selected_non_input_work_item_id() == Some(source_work_item_id))
    }

    fn finish_runner_bookkeeping(
        &mut self,
        runner_id: Option<&str>,
        cancelled: bool,
    ) -> Option<crate::ActiveVariationRun> {
        let finished_var_run = if let Some(rid) = runner_id {
            let mut finished_steps = BTreeSet::new();
            let mut var_run = None;
            if let Some(pos) = self
                .active_remote_jobs
                .iter()
                .position(|j| j.runner_id == rid)
            {
                let removed = self.active_remote_jobs.remove(pos);
                finished_steps = removed.step_ids;
                var_run = removed.variation_run;
            }
            if cancelled && !finished_steps.is_empty() {
                self.clear_deferred_dependents_of(&finished_steps);
            }
            for step_id in &finished_steps {
                self.active_queue_source_map.remove(step_id);
                self.active_queue_snapshots.remove(step_id);
            }
            var_run
        } else {
            self.active_local_job_id = None;
            self.active_local_project_root = None;
            let local_step_ids: Vec<String> = self
                .active_local_steps
                .iter()
                .map(|s| s.item.id.clone())
                .collect();
            self.active_local_steps.clear();
            let var_run = self.active_variation_run.take();
            if self.active_remote_jobs.is_empty() {
                self.active_queue_source_map.clear();
                self.active_queue_snapshots.clear();
            } else {
                for step_id in &local_step_ids {
                    self.active_queue_source_map.remove(step_id);
                    self.active_queue_snapshots.remove(step_id);
                }
            }
            var_run
        };
        self.queue_running =
            self.active_local_job_id.is_some() || !self.active_remote_jobs.is_empty();
        if !self.queue_running {
            self.queue_cancel = None;
        } else if let Some(next_rj) = self.active_remote_jobs.last() {
            self.queue_cancel = Some(next_rj.cancel.clone());
        }
        finished_var_run
    }

    pub(super) fn handle_queue_event(
        &mut self,
        project_root: PathBuf,
        runner_id: Option<String>,
        ev: QueueRunEvent,
    ) -> bool {
        if let QueueRunEvent::RemoteJobAssigned { server_job_id } = &ev {
            if let Some(rid) = runner_id.as_deref()
                && let Some(rj) = self
                    .active_remote_jobs
                    .iter_mut()
                    .find(|j| j.runner_id == rid)
            {
                rj.server_job_id = Some(server_job_id.clone());
            }
            return false;
        }

        let is_active_project = self
            .active_project
            .as_ref()
            .is_some_and(|h| h.root == project_root);

        // Mirror live progress/status into the matching client-side remote queue card.
        // Only match by `runner_id` for real remote runners (keeping legacy unit-test fallback
        // only when neither a local job nor any active remote runner exists).
        if runner_id.is_some()
            || (self.active_local_job_id.is_none() && self.active_remote_jobs.is_empty())
        {
            let remote_idx = if let Some(rid) = runner_id.as_deref() {
                self.remote_queue
                    .iter()
                    .position(|j| j.job_id == rid && j.phase.is_active())
            } else {
                self.remote_queue.iter().rposition(|j| j.phase.is_active())
            };
            if let Some(ridx) = remote_idx {
                let step_newly_completed = match &ev {
                    QueueRunEvent::ItemDone { work_item_id, .. } => {
                        if let Some(rid) = runner_id.as_deref()
                            && let Some(rj) = self
                                .active_remote_jobs
                                .iter_mut()
                                .find(|j| j.runner_id == rid)
                        {
                            rj.completed_step_ids.insert(work_item_id.clone())
                        } else {
                            let src = self
                                .active_queue_source_map
                                .get(work_item_id)
                                .map(String::as_str)
                                .unwrap_or(work_item_id.as_str());
                            !matches!(
                                self.work_item_states.get(src),
                                Some(WorkItemRunState::Completed | WorkItemRunState::Skipped)
                            )
                        }
                    }
                    _ => false,
                };
                let lookup_name = |wi_id: &str| {
                    if let Some(run) = self.variation_run_for_runner(runner_id.as_deref())
                        && let Some(&var_idx) = run.step_indices.get(wi_id)
                    {
                        return Some(format!(
                            "{} (var {var_idx}/{})",
                            run.base_work_item_name, run.total
                        ));
                    }
                    if let Some(snap) = self.active_queue_snapshots.get(wi_id) {
                        return Some(snap.item.name.clone());
                    }
                    if !is_active_project {
                        return None;
                    }
                    self.active_project
                        .as_ref()
                        .and_then(|h| h.project.work_items.iter().find(|w| w.id == wi_id))
                        .map(|w| w.name.clone())
                };
                let active_name = match &ev {
                    QueueRunEvent::ItemStarted { work_item_id }
                    | QueueRunEvent::ItemStatus { work_item_id, .. }
                    | QueueRunEvent::ItemReferenceDescribed { work_item_id, .. }
                    | QueueRunEvent::ItemPromptExpanded { work_item_id, .. }
                    | QueueRunEvent::ItemAudioPromptExpanded { work_item_id, .. }
                    | QueueRunEvent::ItemProgress { work_item_id, .. } => lookup_name(work_item_id),
                    _ => None,
                };
                let finish_seq = &mut self.queue_finish_seq;
                let job = &mut self.remote_queue[ridx];
                match &ev {
                    QueueRunEvent::RemoteJobAssigned { .. } => {}
                    QueueRunEvent::BatchQueued { message } => {
                        job.phase = crate::network::JobPhase::Queued;
                        job.active_item_name = None;
                        job.active_message = message.clone();
                        job.active_step = 0;
                        job.active_total = 0;
                        for item in &mut job.items {
                            if matches!(item.state, WorkItemRunState::Running { .. }) {
                                item.state = WorkItemRunState::Queued;
                            }
                        }
                    }
                    QueueRunEvent::ItemStarted { work_item_id } => {
                        job.phase = crate::network::JobPhase::Running;
                        job.active_item_name = active_name;
                        job.active_message = "Starting...".to_owned();
                        job.active_step = 0;
                        job.active_total = 0;
                        if let Some(item) =
                            job.items.iter_mut().find(|i| i.item_id == *work_item_id)
                        {
                            item.state = WorkItemRunState::Running {
                                step: 0,
                                total: 0,
                                message: "Starting...".to_owned(),
                            };
                        }
                    }
                    QueueRunEvent::ItemStatus {
                        work_item_id,
                        message,
                    } => {
                        job.phase = crate::network::JobPhase::Running;
                        job.active_item_name = active_name;
                        job.active_message = message.clone();
                        job.active_step = 0;
                        job.active_total = 0;
                        if let Some(item) =
                            job.items.iter_mut().find(|i| i.item_id == *work_item_id)
                        {
                            item.state = WorkItemRunState::Running {
                                step: 0,
                                total: 0,
                                message: message.clone(),
                            };
                        }
                    }
                    QueueRunEvent::ItemReferenceDescribed {
                        work_item_id,
                        input_idx,
                        ..
                    } => {
                        let msg = format!("Described reference #{}", input_idx + 1);
                        job.phase = crate::network::JobPhase::Running;
                        job.active_item_name = active_name;
                        job.active_message = msg.clone();
                        job.active_step = 0;
                        job.active_total = 0;
                        if let Some(item) =
                            job.items.iter_mut().find(|i| i.item_id == *work_item_id)
                        {
                            item.state = WorkItemRunState::Running {
                                step: 0,
                                total: 0,
                                message: msg,
                            };
                        }
                    }
                    QueueRunEvent::ItemPromptExpanded { work_item_id, .. } => {
                        job.phase = crate::network::JobPhase::Running;
                        job.active_item_name = active_name;
                        job.active_message = "Expanded prompt".to_owned();
                        job.active_step = 0;
                        job.active_total = 0;
                        if let Some(item) =
                            job.items.iter_mut().find(|i| i.item_id == *work_item_id)
                        {
                            item.state = WorkItemRunState::Running {
                                step: 0,
                                total: 0,
                                message: "Expanded prompt".to_owned(),
                            };
                        }
                    }
                    QueueRunEvent::ItemAudioPromptExpanded { work_item_id, .. } => {
                        job.phase = crate::network::JobPhase::Running;
                        job.active_item_name = active_name;
                        job.active_message = "Expanded audio prompt".to_owned();
                        job.active_step = 0;
                        job.active_total = 0;
                        if let Some(item) =
                            job.items.iter_mut().find(|i| i.item_id == *work_item_id)
                        {
                            item.state = WorkItemRunState::Running {
                                step: 0,
                                total: 0,
                                message: "Expanded audio prompt".to_owned(),
                            };
                        }
                    }
                    QueueRunEvent::ItemProgress {
                        work_item_id,
                        step,
                        total,
                        message,
                    } => {
                        job.phase = crate::network::JobPhase::Running;
                        job.active_item_name = active_name;
                        job.active_message = message.clone();
                        job.active_step = *step;
                        job.active_total = *total;
                        if let Some(item) =
                            job.items.iter_mut().find(|i| i.item_id == *work_item_id)
                        {
                            item.state = WorkItemRunState::Running {
                                step: *step,
                                total: *total,
                                message: message.clone(),
                            };
                        }
                    }
                    QueueRunEvent::ItemDone {
                        work_item_id,
                        output_path,
                        skipped,
                        elapsed_ms,
                        ..
                    } => {
                        if step_newly_completed {
                            job.completed_items += 1;
                        }
                        job.active_message = if *skipped {
                            format!("Skipped {output_path}")
                        } else {
                            format!("Completed {output_path}")
                        };
                        job.active_step = 0;
                        job.active_total = 0;
                        if let Some(item) =
                            job.items.iter_mut().find(|i| i.item_id == *work_item_id)
                        {
                            *finish_seq += 1;
                            item.state = if *skipped {
                                WorkItemRunState::Skipped
                            } else {
                                WorkItemRunState::Completed
                            };
                            item.output_path = Some(output_path.clone());
                            item.elapsed_ms = Some(*elapsed_ms);
                            item.finish_seq = *finish_seq;
                        }
                    }
                    QueueRunEvent::ItemFailed {
                        work_item_id,
                        message,
                        ..
                    } => {
                        job.failed_items += 1;
                        job.active_message = format!("Failed: {message}");
                        job.active_step = 0;
                        job.active_total = 0;
                        if let Some(item) =
                            job.items.iter_mut().find(|i| i.item_id == *work_item_id)
                        {
                            *finish_seq += 1;
                            item.state = WorkItemRunState::Failed {
                                message: message.clone(),
                            };
                            item.finish_seq = *finish_seq;
                        }
                    }
                    QueueRunEvent::ItemCancelled {
                        work_item_id,
                        message,
                    } => {
                        job.active_message = format!("Cancelled: {message}");
                        job.active_step = 0;
                        job.active_total = 0;
                        if let Some(item) =
                            job.items.iter_mut().find(|i| i.item_id == *work_item_id)
                            && !item.state.is_terminal()
                        {
                            *finish_seq += 1;
                            item.state = WorkItemRunState::Cancelled;
                            item.finish_seq = *finish_seq;
                        }
                    }
                    QueueRunEvent::QueueFinished { completed, failed } => {
                        job.completed_items = *completed;
                        job.failed_items = *failed;
                        job.phase = if *failed > 0 && *completed == 0 {
                            crate::network::JobPhase::Failed
                        } else {
                            crate::network::JobPhase::Completed
                        };
                        job.active_item_name = None;
                        job.active_message = format!("{completed} done, {failed} failed");
                        job.active_step = 0;
                        job.active_total = 0;
                    }
                    QueueRunEvent::QueueCancelled => {
                        job.phase = crate::network::JobPhase::Cancelled;
                        job.active_item_name = None;
                        job.active_message = "Cancelled".to_owned();
                        job.active_step = 0;
                        job.active_total = 0;
                        for item in &mut job.items {
                            if !item.state.is_terminal() {
                                *finish_seq += 1;
                                item.state = WorkItemRunState::Cancelled;
                                item.finish_seq = *finish_seq;
                            }
                        }
                    }
                }
            }
        }

        if !is_active_project {
            // Update runner bookkeeping and persist completed outputs to the background project's
            // `project.json` without mutating whichever different project is currently open.
            match ev {
                QueueRunEvent::ItemDone {
                    work_item_id,
                    output_path,
                    size_bytes,
                    skipped,
                    mut produced_item,
                    mut upstream_items,
                    provenance_blobs,
                    ..
                } => {
                    let is_queued_snapshot =
                        self.active_queue_source_map.contains_key(&work_item_id);
                    let var_base_id = self
                        .variation_run_for_runner_mut(runner_id.as_deref())
                        .and_then(|run| {
                            run.step_indices.get(&work_item_id).copied().map(|_| {
                                if run.completed_step_ids.insert(work_item_id.clone()) {
                                    run.completed += 1;
                                }
                                run.base_work_item_id.clone()
                            })
                        });
                    if !skipped {
                        if is_queued_snapshot || var_base_id.is_some() {
                            normalize_work_item_ids(
                                &mut produced_item,
                                &self.active_queue_source_map,
                            );
                            if let Some(base_id) = &var_base_id
                                && produced_item.id == work_item_id
                            {
                                produced_item.id = base_id.clone();
                            }
                            for up in &mut upstream_items {
                                normalize_work_item_ids(up, &self.active_queue_source_map);
                            }
                        }
                        let clean_base =
                            crate::project::strip_auto_name_suffixes(&produced_item.name)
                                .to_owned();
                        let display_override = if var_base_id.is_some() {
                            Some(format!("{clean_base} · seed {}", produced_item.tuning.seed))
                        } else {
                            None
                        };
                        let bg_root = project_root.clone();
                        let item_val = *produced_item;
                        if let Some(waker) = self.waker.clone() {
                            let tx = self.event_tx.clone();
                            let _ = rune::task::spawn("bg-project-record-output", move || {
                                if let Ok(rec) =
                                    crate::project::Project::record_background_output_on_disk(
                                        &bg_root,
                                        output_path,
                                        size_bytes,
                                        item_val,
                                        upstream_items,
                                        provenance_blobs,
                                        display_override,
                                    )
                                {
                                    let _ = tx.send(AppEvent::BackgroundOutputRecorded {
                                        project_root: bg_root,
                                        record: Box::new(rec),
                                    });
                                    waker();
                                }
                            });
                        } else if bg_root.join(crate::project::PROJECT_FILE).is_file() {
                            let _ = crate::project::Project::record_background_output_on_disk(
                                &bg_root,
                                output_path,
                                size_bytes,
                                item_val,
                                upstream_items,
                                provenance_blobs,
                                display_override,
                            );
                        }
                    }
                }
                QueueRunEvent::ItemFailed { work_item_id, .. } => {
                    if let Some(run) = self.variation_run_for_runner_mut(runner_id.as_deref())
                        && run.step_indices.contains_key(&work_item_id)
                    {
                        run.failed += 1;
                    }
                }
                QueueRunEvent::ItemCancelled {
                    work_item_id,
                    message,
                } => {
                    let mut cancelled_set = BTreeSet::new();
                    cancelled_set.insert(work_item_id);
                    self.clear_deferred_dependents_of(&cancelled_set);
                    self.status_text = format!("Background item cancelled: {message}");
                }
                QueueRunEvent::QueueFinished { completed, failed } => {
                    let _ = self.finish_runner_bookkeeping(runner_id.as_deref(), false);
                    self.status_text =
                        format!("Background queue finished: {completed} done, {failed} failed");
                }
                QueueRunEvent::QueueCancelled => {
                    let _ = self.finish_runner_bookkeeping(runner_id.as_deref(), true);
                    self.status_text = "Background queue cancelled".to_owned();
                }
                _ => {}
            }
            return true;
        }

        let live_work_item_exists = |s: &State, id: &str| -> bool {
            s.active_project
                .as_ref()
                .is_some_and(|h| h.project.work_items.iter().any(|w| w.id == id))
        };

        match ev {
            QueueRunEvent::RemoteJobAssigned { .. } => false,
            QueueRunEvent::BatchQueued { message } => {
                if let Some(rid) = runner_id.as_deref()
                    && let Some(rj) = self.active_remote_jobs.iter().find(|j| j.runner_id == rid)
                {
                    let step_ids: Vec<String> = rj.step_ids.iter().cloned().collect();
                    for step_id in step_ids {
                        let source_id = self
                            .active_queue_source_map
                            .get(&step_id)
                            .cloned()
                            .unwrap_or(step_id);
                        if matches!(
                            self.work_item_states.get(&source_id),
                            Some(WorkItemRunState::Running {
                                step: 0,
                                total: 0,
                                ..
                            })
                        ) {
                            self.work_item_states
                                .insert(source_id, WorkItemRunState::Queued);
                        }
                    }
                }
                self.status_text = message;
                true
            }
            QueueRunEvent::ItemStarted { work_item_id } => {
                let var_info = self
                    .variation_run_for_runner_mut(runner_id.as_deref())
                    .and_then(|run| {
                        run.step_indices.get(&work_item_id).copied().map(|var_idx| {
                            run.current_variation = Some(var_idx);
                            (
                                var_idx,
                                run.base_work_item_id.clone(),
                                run.base_work_item_name.clone(),
                                run.total,
                            )
                        })
                    });
                if let Some((var_idx, base_id, base_name, var_total)) = var_info {
                    if live_work_item_exists(self, &base_id) {
                        self.work_item_reports.remove(&base_id);
                        self.work_item_states.insert(
                            base_id,
                            WorkItemRunState::Running {
                                step: 0,
                                total: 0,
                                message: format!("Variation {var_idx}/{var_total}: starting..."),
                            },
                        );
                    }
                    self.status_text =
                        format!("Running {base_name} variation {var_idx}/{var_total}...");
                } else {
                    let display_id = self
                        .active_queue_source_map
                        .get(&work_item_id)
                        .cloned()
                        .unwrap_or_else(|| work_item_id.clone());
                    let display_name = self
                        .active_queue_snapshots
                        .get(&work_item_id)
                        .map(|q| q.item.name.clone())
                        .unwrap_or_else(|| display_id.clone());
                    self.work_item_reports.remove(&work_item_id);
                    self.work_item_reports.remove(&display_id);
                    if live_work_item_exists(self, &display_id) {
                        self.work_item_states.insert(
                            display_id,
                            WorkItemRunState::Running {
                                step: 0,
                                total: 0,
                                message: "Starting...".to_owned(),
                            },
                        );
                    }
                    self.status_text = format!("Running {display_name}...");
                }
                true
            }
            QueueRunEvent::ItemStatus {
                work_item_id,
                message,
            } => {
                let var_info = self
                    .variation_run_for_runner_mut(runner_id.as_deref())
                    .and_then(|run| {
                        run.step_indices.get(&work_item_id).copied().map(|var_idx| {
                            run.current_variation = Some(var_idx);
                            (var_idx, run.base_work_item_id.clone(), run.total)
                        })
                    });
                if let Some((var_idx, base_id, var_total)) = var_info {
                    let labeled = format!("var {var_idx}/{var_total} · {message}");
                    if live_work_item_exists(self, &base_id) {
                        self.work_item_states.insert(
                            base_id,
                            WorkItemRunState::Running {
                                step: 0,
                                total: 0,
                                message: labeled.clone(),
                            },
                        );
                    }
                    self.status_text = labeled;
                } else {
                    let display_id = self
                        .active_queue_source_map
                        .get(&work_item_id)
                        .cloned()
                        .unwrap_or(work_item_id);
                    if live_work_item_exists(self, &display_id) {
                        self.work_item_states.insert(
                            display_id,
                            WorkItemRunState::Running {
                                step: 0,
                                total: 0,
                                message: message.clone(),
                            },
                        );
                    }
                    self.status_text = message;
                }
                true
            }
            QueueRunEvent::ItemReferenceDescribed {
                work_item_id,
                input_idx,
                description,
                source_hash,
            } => {
                // Keep the active snapshot in sync with Phase 0 Vision I2T output so Phase 1
                // `ItemPromptExpanded` computes a matching `expansion_fingerprint`.
                if let Some(snap) = self.active_queue_snapshots.get_mut(&work_item_id) {
                    if let Some(hash) = &source_hash {
                        snap.item.set_input_description_with_hash(
                            input_idx,
                            description.clone(),
                            hash.clone(),
                        );
                    } else {
                        snap.item
                            .set_input_description(input_idx, description.clone());
                    }
                }
                let queued_snap = self.active_queue_snapshots.get(&work_item_id).cloned();
                let target_id = self
                    .variation_run_for_runner(runner_id.as_deref())
                    .filter(|r| r.step_indices.contains_key(&work_item_id))
                    .map(|r| r.base_work_item_id.clone())
                    .or_else(|| self.active_queue_source_map.get(&work_item_id).cloned())
                    .unwrap_or(work_item_id);
                if let Some(handle) = self.active_project.as_mut()
                    && let Some(item) = handle
                        .project
                        .work_items
                        .iter_mut()
                        .find(|w| w.id == target_id)
                {
                    let input_still_matches = queued_snap.as_ref().is_none_or(|snap| {
                        item.inputs.get(input_idx) == snap.item.inputs.get(input_idx)
                            && item.adapter == snap.item.adapter
                    });
                    if input_still_matches {
                        if let Some(hash) = source_hash {
                            item.set_input_description_with_hash(input_idx, description, hash);
                        } else {
                            item.set_input_description(input_idx, description);
                        }
                        if self.tree_selection
                            == (TreeSelection::WorkItemInput {
                                work_item_id: target_id.clone(),
                                input_idx,
                            })
                        {
                            self.sync_json_editor_from_selection();
                        }
                        self.mark_project_dirty();
                        self.spawn_save_project_inner(true);
                    }
                }
                self.status_text = format!(
                    "Reference #{} description generated for {target_id}",
                    input_idx + 1
                );
                true
            }
            QueueRunEvent::ItemPromptExpanded {
                work_item_id,
                expanded_prompt,
                expanded_negative_prompt,
            } => {
                let queued_snap = self.active_queue_snapshots.get(&work_item_id).cloned();
                let target_id = self
                    .variation_run_for_runner(runner_id.as_deref())
                    .filter(|r| r.step_indices.contains_key(&work_item_id))
                    .map(|r| r.base_work_item_id.clone())
                    .or_else(|| self.active_queue_source_map.get(&work_item_id).cloned())
                    .unwrap_or(work_item_id);
                if let Some(handle) = self.active_project.as_mut() {
                    let llm_model = handle.project.system.local_llm.model_id.clone();
                    if let Some(item) = handle
                        .project
                        .work_items
                        .iter_mut()
                        .find(|w| w.id == target_id)
                    {
                        let live_fp = item.expansion_fingerprint(&llm_model);
                        let still_matches = queued_snap.as_ref().is_none_or(|snap| {
                            snap.item.expansion_fingerprint(&llm_model) == live_fp
                        });
                        if still_matches {
                            item.expanded_prompt = Some(expanded_prompt);
                            item.expanded_negative_prompt = expanded_negative_prompt;
                            item.expanded_source_hash = Some(live_fp);
                            if self.tree_selection
                                == TreeSelection::WorkItemExpandedPrompt(target_id.clone())
                                || self.tree_selection
                                    == TreeSelection::WorkItemExpandedNegativePrompt(
                                        target_id.clone(),
                                    )
                            {
                                self.sync_json_editor_from_selection();
                            }
                            self.mark_project_dirty();
                            self.spawn_save_project_inner(true);
                        }
                    }
                }
                self.status_text = format!("Expanded prompt saved for {target_id}");
                true
            }
            QueueRunEvent::ItemAudioPromptExpanded {
                work_item_id,
                expanded_prompt,
                expanded_negative_prompt,
            } => {
                let queued_snap = self.active_queue_snapshots.get(&work_item_id).cloned();
                let target_id = self
                    .variation_run_for_runner(runner_id.as_deref())
                    .filter(|r| r.step_indices.contains_key(&work_item_id))
                    .map(|r| r.base_work_item_id.clone())
                    .or_else(|| self.active_queue_source_map.get(&work_item_id).cloned())
                    .unwrap_or(work_item_id);
                if let Some(handle) = self.active_project.as_mut() {
                    let llm_model = handle.project.system.local_llm.model_id.clone();
                    if let Some(item) = handle
                        .project
                        .work_items
                        .iter_mut()
                        .find(|w| w.id == target_id)
                    {
                        let video_ctx = item.composite_prompt();
                        let live_fp = item.audio.expansion_fingerprint(&video_ctx, &llm_model);
                        let still_matches = queued_snap.as_ref().is_none_or(|snap| {
                            let snap_ctx = snap.item.composite_prompt();
                            snap.item.audio.expansion_fingerprint(&snap_ctx, &llm_model) == live_fp
                        });
                        if still_matches {
                            item.audio.expanded_prompt = Some(expanded_prompt);
                            item.audio.expanded_negative_prompt = expanded_negative_prompt;
                            item.audio.expanded_source_hash = Some(live_fp);
                            if self.tree_selection
                                == TreeSelection::WorkItemAudioExpandedPrompt(target_id.clone())
                                || self.tree_selection
                                    == TreeSelection::WorkItemAudioExpandedNegativePrompt(
                                        target_id.clone(),
                                    )
                            {
                                self.sync_json_editor_from_selection();
                            }
                            self.mark_project_dirty();
                            self.spawn_save_project_inner(true);
                        }
                    }
                }
                self.status_text = format!("Expanded audio prompt saved for {target_id}");
                true
            }
            QueueRunEvent::ItemProgress {
                work_item_id,
                step,
                total,
                message,
            } => {
                let var_info = self
                    .variation_run_for_runner_mut(runner_id.as_deref())
                    .and_then(|run| {
                        run.step_indices.get(&work_item_id).copied().map(|var_idx| {
                            run.current_variation = Some(var_idx);
                            (var_idx, run.base_work_item_id.clone(), run.total)
                        })
                    });
                if let Some((var_idx, base_id, var_total)) = var_info {
                    let labeled = format!("var {var_idx}/{var_total} · {message}");
                    if live_work_item_exists(self, &base_id) {
                        self.work_item_states.insert(
                            base_id,
                            WorkItemRunState::Running {
                                step,
                                total,
                                message: labeled.clone(),
                            },
                        );
                    }
                    self.status_text = labeled;
                } else {
                    let display_id = self
                        .active_queue_source_map
                        .get(&work_item_id)
                        .cloned()
                        .unwrap_or(work_item_id);
                    if live_work_item_exists(self, &display_id) {
                        self.work_item_states.insert(
                            display_id,
                            WorkItemRunState::Running {
                                step,
                                total,
                                message: message.clone(),
                            },
                        );
                    }
                    self.status_text = message;
                }
                true
            }
            QueueRunEvent::ItemDone {
                work_item_id,
                output_path,
                size_bytes,
                skipped,
                elapsed_ms,
                mut produced_item,
                mut upstream_items,
                provenance_blobs,
            } => {
                let is_queued_snapshot = self.active_queue_source_map.contains_key(&work_item_id);
                let var_base_id = self
                    .variation_run_for_runner(runner_id.as_deref())
                    .filter(|r| r.step_indices.contains_key(&work_item_id))
                    .map(|r| r.base_work_item_id.clone());
                let source_id = var_base_id
                    .clone()
                    .or_else(|| self.active_queue_source_map.get(&work_item_id).cloned())
                    .unwrap_or_else(|| work_item_id.clone());
                let display_name = self
                    .active_queue_snapshots
                    .get(&work_item_id)
                    .map(|q| q.item.name.clone())
                    .unwrap_or_else(|| source_id.clone());
                self.work_item_reports.remove(&work_item_id);
                self.work_item_reports.remove(&source_id);
                self.failed_queue_snapshots.remove(&work_item_id);
                if live_work_item_exists(self, &source_id) {
                    self.work_item_states.insert(
                        source_id.clone(),
                        if skipped {
                            WorkItemRunState::Skipped
                        } else {
                            WorkItemRunState::Completed
                        },
                    );
                }
                if let Some(handle) = self.active_project.as_mut() {
                    if !skipped {
                        if is_queued_snapshot || var_base_id.is_some() {
                            normalize_work_item_ids(
                                &mut produced_item,
                                &self.active_queue_source_map,
                            );
                            if let Some(base_id) = &var_base_id
                                && produced_item.id == work_item_id
                            {
                                produced_item.id = base_id.clone();
                            }
                            for up in &mut upstream_items {
                                normalize_work_item_ids(up, &self.active_queue_source_map);
                            }
                        }
                        let clean_base =
                            crate::project::strip_auto_name_suffixes(&produced_item.name)
                                .to_owned();
                        let display_override = if var_base_id.is_some() {
                            Some(format!("{clean_base} · seed {}", produced_item.tuning.seed))
                        } else {
                            None
                        };
                        let rec = handle.project.record_output_with_display_name(
                            output_path.clone(),
                            size_bytes,
                            *produced_item,
                            upstream_items,
                            provenance_blobs,
                            display_override,
                        );
                        if is_queued_snapshot {
                            self.completed_queue_outputs
                                .entry(work_item_id.clone())
                                .or_insert(rec.id);
                        }
                        self.mark_project_dirty();
                        self.spawn_save_project_inner(true);
                    } else if is_queued_snapshot
                        && let Some(existing_rec) =
                            handle.project.output_record_by_path(&output_path)
                    {
                        self.completed_queue_outputs
                            .entry(work_item_id.clone())
                            .or_insert_with(|| existing_rec.id.clone());
                    }
                }
                let var_done_status = self
                    .variation_run_for_runner_mut(runner_id.as_deref())
                    .and_then(|run| {
                        run.step_indices.get(&work_item_id).copied().map(|var_idx| {
                            if run.completed_step_ids.insert(work_item_id.clone()) {
                                run.completed += 1;
                            }
                            format!(
                                "Completed {} variation {var_idx}/{} -> {output_path} ({:.1}s)",
                                run.base_work_item_name,
                                run.total,
                                elapsed_ms as f64 / 1000.0
                            )
                        })
                    });
                if let Some(msg) = var_done_status {
                    self.status_text = msg;
                } else {
                    self.status_text = if skipped {
                        format!("Skipped {display_name} (output exists)")
                    } else {
                        format!(
                            "Completed {display_name} -> {output_path} ({:.1}s)",
                            elapsed_ms as f64 / 1000.0
                        )
                    };
                }
                let preview_owner_id = var_base_id.unwrap_or_else(|| source_id.clone());
                self.spawn_scan_project_files();
                if self.should_auto_preview_completed_item(&preview_owner_id, &output_path) {
                    self.spawn_load_preview(output_path);
                }
                // Option 1: if any chained LAN item was waiting on this newly finished upstream
                // output, immediately bundle and stream it to the server now!
                self.try_stream_unblocked_deferred_lan_items();
                true
            }
            QueueRunEvent::ItemFailed {
                work_item_id,
                message,
                report,
            } => {
                let mut failed_set = BTreeSet::new();
                failed_set.insert(work_item_id.clone());
                self.clear_deferred_dependents_of(&failed_set);

                let var_fail = self
                    .variation_run_for_runner_mut(runner_id.as_deref())
                    .and_then(|run| {
                        run.step_indices.get(&work_item_id).copied().map(|var_idx| {
                            run.failed += 1;
                            (
                                var_idx,
                                run.base_work_item_id.clone(),
                                run.base_work_item_name.clone(),
                                run.total,
                            )
                        })
                    });
                if let Some((var_idx, base_id, base_name, var_total)) = var_fail {
                    if live_work_item_exists(self, &base_id) {
                        self.work_item_reports
                            .insert(base_id.clone(), report.clone());
                    }
                    if self.should_auto_preview_failed_item(&base_id) {
                        self.show_report_preview(report);
                    }
                    self.status_text =
                        format!("{base_name} variation {var_idx}/{var_total} failed: {message}");
                } else {
                    let source_id = self
                        .active_queue_source_map
                        .get(&work_item_id)
                        .cloned()
                        .unwrap_or_else(|| work_item_id.clone());
                    if let Some(snap) = self.active_queue_snapshots.get(&work_item_id) {
                        self.failed_queue_snapshots
                            .insert(work_item_id.clone(), snap.clone());
                    }
                    if live_work_item_exists(self, &source_id) {
                        self.work_item_states.insert(
                            source_id.clone(),
                            WorkItemRunState::Failed {
                                message: message.clone(),
                            },
                        );
                        self.work_item_reports
                            .insert(work_item_id.clone(), report.clone());
                    }
                    if self.should_auto_preview_failed_item(&source_id) {
                        self.show_report_preview(report);
                    }
                    self.status_text = format!("Work item `{}` failed: {message}", source_id);
                }
                true
            }
            QueueRunEvent::ItemCancelled {
                work_item_id,
                message,
            } => {
                let mut cancelled_set = BTreeSet::new();
                cancelled_set.insert(work_item_id.clone());
                self.clear_deferred_dependents_of(&cancelled_set);

                let source_id = self
                    .variation_run_for_runner(runner_id.as_deref())
                    .filter(|r| r.step_indices.contains_key(&work_item_id))
                    .map(|r| r.base_work_item_id.clone())
                    .or_else(|| self.active_queue_source_map.get(&work_item_id).cloned())
                    .unwrap_or_else(|| work_item_id.clone());
                if live_work_item_exists(self, &source_id) {
                    self.work_item_states
                        .insert(source_id.clone(), WorkItemRunState::Cancelled);
                }
                self.status_text = format!("Item `{source_id}` cancelled: {message}");
                true
            }
            QueueRunEvent::QueueFinished { completed, failed } => {
                let finished_var = self.finish_runner_bookkeeping(runner_id.as_deref(), false);
                if let Some(run) = finished_var {
                    for step_id in run.step_indices.keys() {
                        self.work_item_states.remove(step_id);
                    }
                    if live_work_item_exists(self, &run.base_work_item_id) {
                        if run.failed > 0 {
                            self.work_item_states.insert(
                                run.base_work_item_id,
                                WorkItemRunState::Failed {
                                    message: format!(
                                        "{} of {} variation(s) failed",
                                        run.failed, run.total
                                    ),
                                },
                            );
                        } else if run.completed > 0 {
                            self.work_item_states
                                .insert(run.base_work_item_id, WorkItemRunState::Completed);
                        }
                    }
                    if !self.queue_running {
                        self.reset_active_work_item_states();
                    }
                    self.try_stream_unblocked_deferred_lan_items();
                    let pending_count = self
                        .active_project
                        .as_ref()
                        .map(|h| h.project.queued_items.len())
                        .unwrap_or(0);
                    if !self.queue_running
                        && pending_count > 0
                        && self.config.queue_behavior == QueueBehavior::Continuous
                    {
                        self.spawn_run_queue();
                    } else {
                        self.status_text = format!(
                            "Variations finished for {}: {} done, {} failed",
                            run.base_work_item_name, run.completed, run.failed
                        );
                    }
                } else {
                    if !self.queue_running {
                        self.reset_active_work_item_states();
                    }
                    // Stream any deferred LAN chained items unblocked by this completed job.
                    self.try_stream_unblocked_deferred_lan_items();
                    let pending_count = self
                        .active_project
                        .as_ref()
                        .map(|h| h.project.queued_items.len())
                        .unwrap_or(0);
                    if !self.queue_running
                        && pending_count > 0
                        && self.config.queue_behavior == QueueBehavior::Continuous
                    {
                        self.spawn_run_queue();
                    } else if pending_count > 0 {
                        self.status_text = format!(
                            "Queue finished: {completed} done, {failed} failed · {pending_count} item(s) waiting in queue"
                        );
                    } else {
                        self.status_text =
                            format!("Queue finished: {completed} done, {failed} failed");
                    }
                }
                self.spawn_prune_provenance_and_rescan();
                true
            }
            QueueRunEvent::QueueCancelled => {
                let finished_var = self.finish_runner_bookkeeping(runner_id.as_deref(), true);
                if let Some(run) = finished_var {
                    for step_id in run.step_indices.keys() {
                        self.work_item_states.remove(step_id);
                    }
                    if !self.queue_running {
                        self.reset_active_work_item_states();
                    }
                    self.status_text = format!(
                        "Variations cancelled ({}/{} completed)",
                        run.completed, run.total
                    );
                } else {
                    if !self.queue_running {
                        self.reset_active_work_item_states();
                    }
                    let pending_count = self
                        .active_project
                        .as_ref()
                        .map(|h| h.project.queued_items.len())
                        .unwrap_or(0);
                    self.status_text = if pending_count > 0 {
                        format!("Queue cancelled · {pending_count} item(s) remain in queue")
                    } else {
                        "Queue cancelled".to_owned()
                    };
                }
                self.spawn_prune_provenance_and_rescan();
                true
            }
        }
    }
}
