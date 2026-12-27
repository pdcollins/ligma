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
            | PreviewContent::Lora { .. }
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
    ) -> (BTreeMap<String, crate::ActiveVariationRun>, Vec<String>) {
        let mut finished_sources: BTreeSet<String> = BTreeSet::new();
        let finished_var_runs = if let Some(rid) = runner_id {
            let mut finished_steps = BTreeSet::new();
            let mut var_runs = BTreeMap::new();
            if let Some(pos) = self
                .active_remote_jobs
                .iter()
                .position(|j| j.runner_id == rid)
            {
                let removed = self.active_remote_jobs.remove(pos);
                finished_steps = removed.step_ids;
                var_runs = removed.variation_runs;
            }
            if cancelled && !finished_steps.is_empty() {
                self.clear_deferred_dependents_of(&finished_steps);
            }
            for step_id in &finished_steps {
                if let Some(src) = self.active_queue_source_map.remove(step_id) {
                    finished_sources.insert(src);
                } else {
                    finished_sources.insert(step_id.clone());
                }
                self.active_queue_snapshots.remove(step_id);
                self.active_character_shot_map.remove(step_id);
            }
            var_runs
        } else {
            self.active_local_job_id = None;
            self.active_local_project_root = None;
            self.active_local_output_folder_id = None;
            let local_step_ids: Vec<String> = self
                .active_local_steps
                .iter()
                .map(|s| s.item.id.clone())
                .collect();
            self.active_local_steps.clear();
            let var_runs = std::mem::take(&mut self.active_variation_runs);
            for step_id in &local_step_ids {
                if let Some(src) = self.active_queue_source_map.get(step_id).cloned() {
                    finished_sources.insert(src);
                } else {
                    finished_sources.insert(step_id.clone());
                }
            }
            if self.active_remote_jobs.is_empty() {
                self.active_queue_source_map.clear();
                self.active_queue_snapshots.clear();
                self.active_character_shot_map.clear();
            } else {
                for step_id in &local_step_ids {
                    self.active_queue_source_map.remove(step_id);
                    self.active_queue_snapshots.remove(step_id);
                    self.active_character_shot_map.remove(step_id);
                }
            }
            var_runs
        };
        self.queue_running =
            self.active_local_job_id.is_some() || !self.active_remote_jobs.is_empty();
        if !self.queue_running {
            self.queue_cancel = None;
        } else if let Some(next_rj) = self.active_remote_jobs.last() {
            self.queue_cancel = Some(next_rj.cancel.clone());
        }
        (finished_var_runs, finished_sources.into_iter().collect())
    }

    fn display_name_for_step(&self, work_item_id: &str, source_id: &str) -> String {
        if let Some(snap) = self.active_queue_snapshots.get(work_item_id) {
            return snap.item.name.clone();
        }
        if let Some(name) = self.active_project.as_ref().and_then(|h| {
            h.project
                .work_items
                .iter()
                .find(|w| w.id == source_id || w.id == work_item_id)
                .map(|w| w.name.clone())
        }) {
            return name;
        }
        source_id.to_owned()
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

        // For real local coordinator runs, refresh `coordinator_queue` immediately because
        // `QueueEvent` is sent right before `QueueCoordinatorUpdated`; otherwise our per-item
        // aggregation and `QueueFinished` reconciliation would inspect a 1-event-stale snapshot.
        if runner_id.is_none()
            && let Some(local_id) = self.active_local_job_id.as_deref()
        {
            let live_snap = self.job_coordinator.snapshot_queue();
            if live_snap.iter().any(|j| j.job_id == local_id) {
                self.coordinator_queue = live_snap;
            }
        }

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
                    if let Some(run) = self.variation_run_for_step(runner_id.as_deref(), wi_id)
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
                    | QueueRunEvent::ItemProgress { work_item_id, .. } => lookup_name(work_item_id),
                    _ => None,
                };
                let finish_seq = &mut self.queue_finish_seq;
                let job = &mut self.remote_queue[ridx];
                let demote_other_running =
                    |items: &mut [crate::network::QueuedJobItemSummary], active_id: &str| {
                        for item in items.iter_mut() {
                            if item.item_id != active_id
                                && matches!(item.state, WorkItemRunState::Running { .. })
                            {
                                item.state = WorkItemRunState::Queued;
                            }
                        }
                    };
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
                    QueueRunEvent::ItemQueued { work_item_id } => {
                        if let Some(item) =
                            job.items.iter_mut().find(|i| i.item_id == *work_item_id)
                            && !item.state.is_terminal()
                        {
                            item.state = WorkItemRunState::Queued;
                        }
                        if !job
                            .items
                            .iter()
                            .any(|i| matches!(i.state, WorkItemRunState::Running { .. }))
                        {
                            job.active_item_name = None;
                            job.active_step = 0;
                            job.active_total = 0;
                        }
                    }
                    QueueRunEvent::ItemStarted { work_item_id } => {
                        let already_terminal = job
                            .items
                            .iter()
                            .find(|i| i.item_id == *work_item_id)
                            .is_some_and(|i| i.state.is_terminal());
                        if !already_terminal {
                            demote_other_running(&mut job.items, work_item_id);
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
                    }
                    QueueRunEvent::ItemStatus {
                        work_item_id,
                        message,
                    } => {
                        let already_terminal = job
                            .items
                            .iter()
                            .find(|i| i.item_id == *work_item_id)
                            .is_some_and(|i| i.state.is_terminal());
                        if !already_terminal {
                            demote_other_running(&mut job.items, work_item_id);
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
                    }
                    QueueRunEvent::ItemReferenceDescribed { .. }
                    | QueueRunEvent::ItemPromptExpanded { .. }
                    | QueueRunEvent::ItemAudioPromptExpanded { .. } => {
                        // Pure metadata sync: never force items back into `Running`.
                    }
                    QueueRunEvent::ItemProgress {
                        work_item_id,
                        step,
                        total,
                        message,
                    } => {
                        let already_terminal = job
                            .items
                            .iter()
                            .find(|i| i.item_id == *work_item_id)
                            .is_some_and(|i| i.state.is_terminal());
                        if !already_terminal {
                            demote_other_running(&mut job.items, work_item_id);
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
                            if !matches!(
                                item.state,
                                WorkItemRunState::Completed | WorkItemRunState::Skipped
                            ) {
                                *finish_seq += 1;
                                item.finish_seq = *finish_seq;
                            }
                            item.state = if *skipped {
                                WorkItemRunState::Skipped
                            } else {
                                WorkItemRunState::Completed
                            };
                            item.output_path = Some(output_path.clone());
                            item.elapsed_ms = Some(*elapsed_ms);
                        }
                    }
                    QueueRunEvent::ItemFailed {
                        work_item_id,
                        message,
                        ..
                    } => {
                        let was_failed = job
                            .items
                            .iter()
                            .find(|i| i.item_id == *work_item_id)
                            .is_some_and(|i| matches!(i.state, WorkItemRunState::Failed { .. }));
                        if !was_failed {
                            job.failed_items += 1;
                        }
                        job.active_message = format!("Failed: {message}");
                        job.active_step = 0;
                        job.active_total = 0;
                        if let Some(item) =
                            job.items.iter_mut().find(|i| i.item_id == *work_item_id)
                        {
                            if !was_failed {
                                *finish_seq += 1;
                                item.finish_seq = *finish_seq;
                            }
                            item.state = WorkItemRunState::Failed {
                                message: message.clone(),
                            };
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
                        for item in &mut job.items {
                            if !item.state.is_terminal() {
                                *finish_seq += 1;
                                item.state = WorkItemRunState::Cancelled;
                                item.finish_seq = *finish_seq;
                            }
                        }
                        let cancelled_count = job
                            .items
                            .iter()
                            .filter(|i| i.state == WorkItemRunState::Cancelled)
                            .count();
                        job.completed_items = *completed;
                        job.failed_items = *failed;
                        job.phase = if *completed == 0 && *failed == 0 && cancelled_count > 0 {
                            crate::network::JobPhase::Cancelled
                        } else if *failed > 0 && *completed == 0 {
                            crate::network::JobPhase::Failed
                        } else {
                            crate::network::JobPhase::Completed
                        };
                        job.active_item_name = None;
                        job.active_message = if cancelled_count > 0 {
                            format!(
                                "{completed} done, {failed} failed, {cancelled_count} cancelled"
                            )
                        } else {
                            format!("{completed} done, {failed} failed")
                        };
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
                    let char_shot_meta = self.active_character_shot_map.get(&work_item_id).cloned();
                    let var_base_id = self
                        .variation_run_for_step_mut(runner_id.as_deref(), &work_item_id)
                        .map(|run| {
                            if run.completed_step_ids.insert(work_item_id.clone()) {
                                run.completed += 1;
                            }
                            run.base_work_item_id.clone()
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
                        let display_override = if char_shot_meta.is_some() || var_base_id.is_some()
                        {
                            Some(format!("{clean_base} · seed {}", produced_item.tuning.seed))
                        } else {
                            None
                        };
                        let bg_root = project_root.clone();
                        let bg_target_folder_id = if let Some(rid) = runner_id.as_deref() {
                            self.active_remote_jobs
                                .iter()
                                .find(|j| j.runner_id == rid)
                                .and_then(|j| j.target_output_folder_id.clone())
                        } else {
                            self.active_local_output_folder_id.clone()
                        };
                        let item_val = *produced_item;
                        if let Some(waker) = self.waker.clone() {
                            let tx = self.event_tx.clone();
                            let _ = rune::task::spawn("bg-project-record-output", move || {
                                let shot_arg = char_shot_meta.as_ref().map(|cs| {
                                    (cs.char_work_item_id.as_str(), cs.shot_id.as_str(), cs.seed)
                                });
                                if let Ok((rec, resolved_folder)) =
                                    crate::project::Project::record_background_output_with_character_on_disk(
                                        &bg_root,
                                        output_path,
                                        size_bytes,
                                        item_val,
                                        upstream_items,
                                        provenance_blobs,
                                        display_override,
                                        bg_target_folder_id.as_deref(),
                                        shot_arg,
                                    )
                                {
                                    let _ = tx.send(AppEvent::BackgroundOutputRecorded {
                                        project_root: bg_root,
                                        record: Box::new(rec),
                                        target_folder_id: resolved_folder,
                                        character_shot: char_shot_meta,
                                    });
                                    waker();
                                }
                            });
                        } else if bg_root.join(crate::project::PROJECT_FILE).is_file() {
                            let shot_arg = char_shot_meta.as_ref().map(|cs| {
                                (cs.char_work_item_id.as_str(), cs.shot_id.as_str(), cs.seed)
                            });
                            let _ = crate::project::Project::record_background_output_with_character_on_disk(
                                &bg_root,
                                output_path,
                                size_bytes,
                                item_val,
                                upstream_items,
                                provenance_blobs,
                                display_override,
                                bg_target_folder_id.as_deref(),
                                shot_arg,
                            );
                        }
                    }
                }
                QueueRunEvent::ItemFailed { work_item_id, .. } => {
                    if let Some(run) =
                        self.variation_run_for_step_mut(runner_id.as_deref(), &work_item_id)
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
                    let mut sources: BTreeSet<String> = BTreeSet::new();
                    for step_id in step_ids {
                        let source_id = self
                            .active_queue_source_map
                            .get(&step_id)
                            .cloned()
                            .unwrap_or(step_id);
                        sources.insert(source_id);
                    }
                    for source_id in sources {
                        if !self.sync_work_item_state_from_active_jobs(&source_id)
                            && matches!(
                                self.work_item_states.get(&source_id),
                                Some(WorkItemRunState::Running {
                                    step: 0,
                                    total: 0,
                                    ..
                                })
                            )
                        {
                            self.work_item_states
                                .insert(source_id, WorkItemRunState::Queued);
                        }
                    }
                }
                self.status_text = message;
                true
            }
            QueueRunEvent::ItemQueued { work_item_id } => {
                let source_id = self
                    .variation_run_for_step(runner_id.as_deref(), &work_item_id)
                    .map(|r| r.base_work_item_id.clone())
                    .or_else(|| self.active_queue_source_map.get(&work_item_id).cloned())
                    .unwrap_or_else(|| work_item_id.clone());
                if !self.sync_work_item_state_from_active_jobs(&source_id)
                    && live_work_item_exists(self, &source_id)
                    && matches!(
                        self.work_item_states.get(&source_id),
                        Some(WorkItemRunState::Running { .. })
                    )
                {
                    self.work_item_states
                        .insert(source_id, WorkItemRunState::Queued);
                }
                true
            }
            QueueRunEvent::ItemStarted { work_item_id } => {
                let var_info = self
                    .variation_run_for_step_mut(runner_id.as_deref(), &work_item_id)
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
                        self.work_item_reports.remove(&work_item_id);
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
                    let display_name = self.display_name_for_step(&work_item_id, &display_id);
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
                    .variation_run_for_step_mut(runner_id.as_deref(), &work_item_id)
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
                    let labeled = format!("{base_name} var {var_idx}/{var_total} · {message}");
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
                        .unwrap_or_else(|| work_item_id.clone());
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
                    .variation_run_for_step(runner_id.as_deref(), &work_item_id)
                    .map(|r| r.base_work_item_id.clone())
                    .or_else(|| self.active_queue_source_map.get(&work_item_id).cloned())
                    .unwrap_or_else(|| work_item_id.clone());
                let target_name = self.display_name_for_step(&work_item_id, &target_id);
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
                    "Reference #{} description generated for {target_name}",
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
                    .variation_run_for_step(runner_id.as_deref(), &work_item_id)
                    .map(|r| r.base_work_item_id.clone())
                    .or_else(|| self.active_queue_source_map.get(&work_item_id).cloned())
                    .unwrap_or_else(|| work_item_id.clone());
                let target_name = self.display_name_for_step(&work_item_id, &target_id);
                if let Some(handle) = self.active_project.as_mut() {
                    let llm_model = handle.project.system.local_llm.model_id.clone();
                    let snap_fp = queued_snap
                        .as_ref()
                        .map(|snap| snap.item.expansion_fingerprint(&llm_model));
                    let mut saved_live = false;
                    let mut synced_fp = snap_fp.clone();
                    if let Some(item) = handle
                        .project
                        .work_items
                        .iter_mut()
                        .find(|w| w.id == target_id)
                    {
                        let live_fp = item.expansion_fingerprint(&llm_model);
                        let still_matches = snap_fp.as_deref().is_none_or(|s| s == live_fp);
                        if still_matches {
                            item.expanded_prompt = Some(expanded_prompt.clone());
                            item.expanded_negative_prompt = expanded_negative_prompt.clone();
                            item.expanded_source_hash = Some(live_fp.clone());
                            synced_fp = Some(live_fp);
                            saved_live = true;
                        }
                    }
                    if let Some(ref fp) = synced_fp {
                        for q in &mut handle.project.queued_items {
                            if q.source_work_item_id == target_id
                                && q.item.expanded_prompt.is_none()
                                && q.item.expansion_fingerprint(&llm_model) == *fp
                            {
                                q.item.expanded_prompt = Some(expanded_prompt.clone());
                                q.item.expanded_negative_prompt = expanded_negative_prompt.clone();
                                q.item.expanded_source_hash = Some(fp.clone());
                            }
                        }
                    }
                    if saved_live {
                        if self.tree_selection
                            == TreeSelection::WorkItemExpandedPrompt(target_id.clone())
                            || self.tree_selection
                                == TreeSelection::WorkItemExpandedNegativePrompt(target_id.clone())
                        {
                            self.sync_json_editor_from_selection();
                        }
                        self.mark_project_dirty();
                        self.spawn_save_project_inner(true);
                    }
                }
                self.status_text = format!("Expanded prompt saved for {target_name}");
                true
            }
            QueueRunEvent::ItemAudioPromptExpanded {
                work_item_id,
                expanded_prompt,
                expanded_negative_prompt,
            } => {
                let queued_snap = self.active_queue_snapshots.get(&work_item_id).cloned();
                let target_id = self
                    .variation_run_for_step(runner_id.as_deref(), &work_item_id)
                    .map(|r| r.base_work_item_id.clone())
                    .or_else(|| self.active_queue_source_map.get(&work_item_id).cloned())
                    .unwrap_or_else(|| work_item_id.clone());
                let target_name = self.display_name_for_step(&work_item_id, &target_id);
                if let Some(handle) = self.active_project.as_mut() {
                    let llm_model = handle.project.system.local_llm.model_id.clone();
                    let snap_fp = queued_snap.as_ref().map(|snap| {
                        let snap_ctx = snap.item.composite_prompt();
                        snap.item.audio.expansion_fingerprint(&snap_ctx, &llm_model)
                    });
                    let mut saved_live = false;
                    let mut synced_fp = snap_fp.clone();
                    if let Some(item) = handle
                        .project
                        .work_items
                        .iter_mut()
                        .find(|w| w.id == target_id)
                    {
                        let video_ctx = item.composite_prompt();
                        let live_fp = item.audio.expansion_fingerprint(&video_ctx, &llm_model);
                        let still_matches = snap_fp.as_deref().is_none_or(|s| s == live_fp);
                        if still_matches {
                            item.audio.expanded_prompt = Some(expanded_prompt.clone());
                            item.audio.expanded_negative_prompt = expanded_negative_prompt.clone();
                            item.audio.expanded_source_hash = Some(live_fp.clone());
                            synced_fp = Some(live_fp);
                            saved_live = true;
                        }
                    }
                    if let Some(ref fp) = synced_fp {
                        for q in &mut handle.project.queued_items {
                            if q.source_work_item_id == target_id
                                && q.item.audio.expanded_prompt.is_none()
                            {
                                let q_ctx = q.item.composite_prompt();
                                if q.item.audio.expansion_fingerprint(&q_ctx, &llm_model) == *fp {
                                    q.item.audio.expanded_prompt = Some(expanded_prompt.clone());
                                    q.item.audio.expanded_negative_prompt =
                                        expanded_negative_prompt.clone();
                                    q.item.audio.expanded_source_hash = Some(fp.clone());
                                }
                            }
                        }
                    }
                    if saved_live {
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
                self.status_text = format!("Expanded audio prompt saved for {target_name}");
                true
            }
            QueueRunEvent::ItemProgress {
                work_item_id,
                step,
                total,
                message,
            } => {
                let var_info = self
                    .variation_run_for_step_mut(runner_id.as_deref(), &work_item_id)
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
                    let labeled = format!("{base_name} var {var_idx}/{var_total} · {message}");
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
                        .unwrap_or_else(|| work_item_id.clone());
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
                    .variation_run_for_step(runner_id.as_deref(), &work_item_id)
                    .map(|r| r.base_work_item_id.clone());
                let source_id = var_base_id
                    .clone()
                    .or_else(|| self.active_queue_source_map.get(&work_item_id).cloned())
                    .unwrap_or_else(|| work_item_id.clone());
                let display_name = self.display_name_for_step(&work_item_id, &source_id);
                self.work_item_reports.remove(&work_item_id);
                self.failed_queue_snapshots.remove(&work_item_id);
                // Recompute `work_item_states[source_id]` from active jobs first so completing 1 of
                // 10 snapshots never prematurely marks the work item `Completed` while 9 remain queued.
                if !self.sync_work_item_state_from_active_jobs(&source_id)
                    && live_work_item_exists(self, &source_id)
                {
                    self.work_item_states.insert(
                        source_id.clone(),
                        if skipped {
                            WorkItemRunState::Skipped
                        } else {
                            WorkItemRunState::Completed
                        },
                    );
                }
                let char_shot_meta = self.active_character_shot_map.get(&work_item_id).cloned();
                let mut turnaround_split_req: Option<(String, String, u64)> = None;
                if char_shot_meta.is_some() && !skipped {
                    self.flush_active_editor_into_project();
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
                        let display_override = if char_shot_meta.is_some() || var_base_id.is_some()
                        {
                            Some(format!("{clean_base} · seed {}", produced_item.tuning.seed))
                        } else {
                            None
                        };
                        let char_folder_id = char_shot_meta.as_ref().and_then(|cs| {
                            handle
                                .project
                                .work_items
                                .iter()
                                .find(|w| w.id == cs.char_work_item_id)
                                .and_then(|w| w.tuning.character_dataset.output_folder_id.clone())
                                .filter(|fid| handle.project.outputs_tree.folder(fid).is_some())
                        });
                        let target_folder_id = char_folder_id.or_else(|| {
                            if let Some(rid) = runner_id.as_deref() {
                                self.active_remote_jobs
                                    .iter()
                                    .find(|j| j.runner_id == rid)
                                    .and_then(|j| j.target_output_folder_id.clone())
                            } else {
                                self.active_local_output_folder_id.clone()
                            }
                        });
                        let rec = handle.project.record_output_into_folder(
                            output_path.clone(),
                            size_bytes,
                            *produced_item,
                            upstream_items,
                            provenance_blobs,
                            display_override,
                            target_folder_id.as_deref(),
                        );
                        let mut char_mutated = false;
                        if let Some(cs) = char_shot_meta {
                            if cs.shot_id == "__turnaround_grid__" {
                                turnaround_split_req =
                                    Some((cs.char_work_item_id, output_path.clone(), cs.seed));
                            } else if let Some(char_wi) = handle
                                .project
                                .work_items
                                .iter_mut()
                                .find(|w| w.id == cs.char_work_item_id)
                            {
                                char_wi.tuning.character_dataset.record_candidate(
                                    &cs.shot_id,
                                    rec.id.clone(),
                                    output_path.clone(),
                                    cs.seed,
                                );
                                char_mutated = true;
                                if char_wi.tuning.character_dataset.auto_score_after_run {
                                    self.pending_character_autoscore
                                        .insert((project_root.clone(), cs.char_work_item_id));
                                }
                            }
                        }
                        if is_queued_snapshot {
                            self.completed_queue_outputs
                                .entry(work_item_id.clone())
                                .or_insert(rec.id);
                        }
                        if char_mutated {
                            self.sync_json_editor_if_clean();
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
                if let Some((char_id, sheet_rel, seed)) = turnaround_split_req {
                    self.spawn_split_turnaround_sheet(char_id, sheet_rel, seed);
                }
                let var_done_status = self
                    .variation_run_for_step_mut(runner_id.as_deref(), &work_item_id)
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

                if let Some(snap) = self.active_queue_snapshots.get(&work_item_id) {
                    self.failed_queue_snapshots
                        .insert(work_item_id.clone(), snap.clone());
                }

                let var_fail = self
                    .variation_run_for_step_mut(runner_id.as_deref(), &work_item_id)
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
                            .insert(work_item_id.clone(), report.clone());
                        if !self.sync_work_item_state_from_active_jobs(&base_id) {
                            self.work_item_states.insert(
                                base_id.clone(),
                                WorkItemRunState::Failed {
                                    message: message.clone(),
                                },
                            );
                        }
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
                    let display_name = self.display_name_for_step(&work_item_id, &source_id);
                    if live_work_item_exists(self, &source_id) {
                        self.work_item_reports
                            .insert(work_item_id.clone(), report.clone());
                        if !self.sync_work_item_state_from_active_jobs(&source_id) {
                            self.work_item_states.insert(
                                source_id.clone(),
                                WorkItemRunState::Failed {
                                    message: message.clone(),
                                },
                            );
                        }
                    }
                    if self.should_auto_preview_failed_item(&source_id) {
                        self.show_report_preview(report);
                    }
                    self.status_text = format!("Work item `{display_name}` failed: {message}");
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
                    .variation_run_for_step(runner_id.as_deref(), &work_item_id)
                    .map(|r| r.base_work_item_id.clone())
                    .or_else(|| self.active_queue_source_map.get(&work_item_id).cloned())
                    .unwrap_or_else(|| work_item_id.clone());
                let display_name = self.display_name_for_step(&work_item_id, &source_id);
                if !self.sync_work_item_state_from_active_jobs(&source_id)
                    && live_work_item_exists(self, &source_id)
                {
                    self.work_item_states
                        .insert(source_id.clone(), WorkItemRunState::Cancelled);
                }
                self.status_text = format!("Item `{display_name}` cancelled: {message}");
                true
            }
            QueueRunEvent::QueueFinished { completed, failed } => {
                let finished_job_summary = if let Some(rid) = runner_id.as_deref() {
                    self.remote_queue.iter().find(|j| j.job_id == rid).cloned()
                } else {
                    self.active_local_job_id.as_deref().and_then(|lid| {
                        self.coordinator_queue
                            .iter()
                            .find(|j| j.job_id == lid)
                            .cloned()
                    })
                };
                let (finished_vars, finished_sources) =
                    self.finish_runner_bookkeeping(runner_id.as_deref(), false);

                // Reconcile every participating source work item's final badge state.
                for run in finished_vars.values() {
                    for step_id in run.step_indices.keys() {
                        self.work_item_states.remove(step_id);
                    }
                }
                for source_id in &finished_sources {
                    if self.sync_work_item_state_from_active_jobs(source_id) {
                        continue;
                    }
                    if !live_work_item_exists(self, source_id) {
                        continue;
                    }
                    if let Some(job) = finished_job_summary.as_ref() {
                        let mut f_done = 0usize;
                        let mut f_skipped = 0usize;
                        let mut f_failed = 0usize;
                        let mut f_cancelled = 0usize;
                        let mut last_err = String::new();
                        for it in &job.items {
                            let it_src = it.source_work_item_id.as_deref().unwrap_or(&it.item_id);
                            if it_src == source_id {
                                match &it.state {
                                    WorkItemRunState::Completed => f_done += 1,
                                    WorkItemRunState::Skipped => f_skipped += 1,
                                    WorkItemRunState::Failed { message } => {
                                        f_failed += 1;
                                        last_err = message.clone();
                                    }
                                    WorkItemRunState::Cancelled => f_cancelled += 1,
                                    _ => {}
                                }
                            }
                        }
                        let f_total = f_done + f_skipped + f_failed + f_cancelled;
                        if f_failed > 0 {
                            self.work_item_states.insert(
                                source_id.clone(),
                                WorkItemRunState::Failed {
                                    message: if f_total > 1 {
                                        format!("{f_failed} of {f_total} item(s) failed")
                                    } else {
                                        last_err
                                    },
                                },
                            );
                        } else if f_done > 0 {
                            self.work_item_states
                                .insert(source_id.clone(), WorkItemRunState::Completed);
                        } else if f_skipped > 0 {
                            self.work_item_states
                                .insert(source_id.clone(), WorkItemRunState::Skipped);
                        } else if f_cancelled > 0 {
                            self.work_item_states
                                .insert(source_id.clone(), WorkItemRunState::Cancelled);
                        }
                    }
                }
                for run in finished_vars.values() {
                    if self.sync_work_item_state_from_active_jobs(&run.base_work_item_id) {
                        continue;
                    }
                    if live_work_item_exists(self, &run.base_work_item_id) {
                        if run.failed > 0 {
                            self.work_item_states.insert(
                                run.base_work_item_id.clone(),
                                WorkItemRunState::Failed {
                                    message: format!(
                                        "{} of {} variation(s) failed",
                                        run.failed, run.total
                                    ),
                                },
                            );
                        } else if run.completed > 0
                            && !matches!(
                                self.work_item_states.get(&run.base_work_item_id),
                                Some(WorkItemRunState::Failed { .. })
                            )
                        {
                            self.work_item_states
                                .insert(run.base_work_item_id.clone(), WorkItemRunState::Completed);
                        }
                    }
                }
                if !self.queue_running {
                    self.reset_active_work_item_states();
                }
                // Auto-score CharacterDataset items in this project once all active (and in
                // Continuous mode, pending queued) jobs for that character have finished.
                let candidate_autoscore: Vec<(PathBuf, String)> = self
                    .pending_character_autoscore
                    .iter()
                    .filter(|(root, cid)| root == &project_root && finished_sources.contains(cid))
                    .cloned()
                    .collect();
                for key in candidate_autoscore {
                    if self.sync_work_item_state_from_active_jobs(&key.1) {
                        continue;
                    }
                    let more_queued_will_autostart = self.config.queue_behavior
                        == QueueBehavior::Continuous
                        && self.active_project.as_ref().is_some_and(|h| {
                            h.project
                                .queued_items
                                .iter()
                                .any(|q| q.source_work_item_id == key.1)
                        });
                    if more_queued_will_autostart {
                        continue;
                    }
                    let score_needs_gpu = self.active_project.as_ref().is_some_and(|h| {
                        let vision_ready = h.project.system.vision_llm.enabled
                            && !h.project.system.vision_llm.model_id.trim().is_empty();
                        h.project
                            .work_items
                            .iter()
                            .find(|w| w.id == key.1)
                            .is_some_and(|w| {
                                matches!(
                                    w.tuning.character_dataset.scoring_engine,
                                    crate::project::CharacterScoringEngine::VisionLlm
                                ) || (w.tuning.character_dataset.scoring_engine
                                    == crate::project::CharacterScoringEngine::Auto
                                    && vision_ready)
                            })
                    });
                    if score_needs_gpu && self.is_gpu_busy() {
                        continue;
                    }
                    self.pending_character_autoscore.remove(&key);
                    self.spawn_auto_score_character_dataset(key.1);
                }
                // Stream any deferred LAN chained items unblocked by this completed job.
                self.try_stream_unblocked_deferred_lan_items();
                let pending_count = self
                    .active_project
                    .as_ref()
                    .map(|h| h.project.queued_items.len())
                    .unwrap_or(0);
                let cancelled_count = finished_job_summary
                    .as_ref()
                    .map(|j| {
                        j.items
                            .iter()
                            .filter(|i| i.state == WorkItemRunState::Cancelled)
                            .count()
                    })
                    .unwrap_or(0);
                if !self.queue_running
                    && !self.is_gpu_busy()
                    && pending_count > 0
                    && self.config.queue_behavior == QueueBehavior::Continuous
                {
                    self.spawn_run_queue();
                } else if finished_vars.len() == 1
                    && finished_job_summary
                        .as_ref()
                        .is_none_or(|j| j.items.iter().all(|i| i.is_variation))
                    && let Some(run) = finished_vars.values().next()
                {
                    self.status_text = format!(
                        "Variations finished for {}: {} done, {} failed",
                        run.base_work_item_name, run.completed, run.failed
                    );
                } else {
                    let mut summary_parts =
                        vec![format!("{completed} done"), format!("{failed} failed")];
                    if cancelled_count > 0 {
                        summary_parts.push(format!("{cancelled_count} cancelled"));
                    }
                    let summary = summary_parts.join(", ");
                    self.status_text = if pending_count > 0 {
                        format!(
                            "Queue finished: {summary} · {pending_count} item(s) waiting in queue"
                        )
                    } else {
                        format!("Queue finished: {summary}")
                    };
                }
                self.spawn_prune_provenance_and_rescan();
                true
            }
            QueueRunEvent::QueueCancelled => {
                let (finished_vars, finished_sources) =
                    self.finish_runner_bookkeeping(runner_id.as_deref(), true);
                self.pending_character_autoscore.retain(|(root, cid)| {
                    !(root == &project_root && finished_sources.contains(cid))
                });
                for run in finished_vars.values() {
                    for step_id in run.step_indices.keys() {
                        self.work_item_states.remove(step_id);
                    }
                }
                if !self.queue_running {
                    self.reset_active_work_item_states();
                }
                if finished_vars.len() == 1
                    && let Some(run) = finished_vars.values().next()
                {
                    self.status_text = format!(
                        "Variations cancelled ({}/{} completed)",
                        run.completed, run.total
                    );
                } else {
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
