use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::hardware::{self, PreflightWarning, WarningSeverity};
use crate::hf::{self, auth};
use crate::network;
use crate::project::{self, ModelAdapter, ProjectHandle, QueuedWorkItem, WorkItem, WorkItemKind};
use crate::queue::{self, PlannedStep, WorkItemRunState};
use crate::workspace::TreeSelection;
use crate::{
    ActiveCharacterShot, ActiveRemoteJob, ActiveVariationRun, AppEvent,
    GenerateVariationsModalState, PreflightPromptState, PreflightRunTarget, State,
    WorkItemBadgeTone, WorkItemLiveBadge,
};

impl State {
    pub(crate) fn is_gpu_busy(&self) -> bool {
        self.queue_running || self.on_demand_gpu_task.is_some()
    }

    /// True when the active project targets a connected LAN server and can pipeline an
    /// additional remote job without contending with a local GPU run.
    pub(crate) fn can_submit_remote_batch(&self) -> bool {
        self.selected_remote_server().is_some()
            && self.on_demand_gpu_task.is_none()
            && self.active_local_job_id.is_none()
    }

    /// Returns the display name of an in-flight upstream snapshot that `q` depends on (directly
    /// or transitively through other pending queued items) and has not yet completed/downloaded.
    pub(crate) fn in_flight_upstream_name(&self, q: &QueuedWorkItem) -> Option<String> {
        let mut stack: Vec<String> = q.linked_queue_deps.values().cloned().collect();
        let mut visited: BTreeSet<String> = BTreeSet::new();
        visited.insert(q.id.clone());
        let pending_items = self
            .active_project
            .as_ref()
            .map(|h| h.project.queued_items.as_slice())
            .unwrap_or(&[]);

        while let Some(dep_q_id) = stack.pop() {
            if !visited.insert(dep_q_id.clone()) {
                continue;
            }
            if !self.completed_queue_outputs.contains_key(&dep_q_id)
                && let Some(active_snap) = self.active_queue_snapshots.get(&dep_q_id)
            {
                return Some(active_snap.item.name.clone());
            }
            if let Some(pending_dep) = pending_items.iter().find(|p| p.id == dep_q_id) {
                stack.extend(pending_dep.linked_queue_deps.values().cloned());
            }
        }
        None
    }

    /// Streams any pending LAN-deferred chained items whose in-flight upstream outputs have now
    /// completed and downloaded (Option 1).
    pub(crate) fn try_stream_unblocked_deferred_lan_items(&mut self) {
        if self.deferred_lan_queue_ids.is_empty() || !self.can_submit_remote_batch() {
            return;
        }
        let Some(handle) = self.active_project.as_ref() else {
            return;
        };
        let ready: Vec<QueuedWorkItem> = handle
            .project
            .queued_items
            .iter()
            .filter(|q| {
                self.deferred_lan_queue_ids.contains(&q.id)
                    && self.in_flight_upstream_name(q).is_none()
            })
            .cloned()
            .collect();
        if ready.is_empty() {
            return;
        }
        for q in &ready {
            self.deferred_lan_queue_ids.remove(&q.id);
        }
        self.spawn_run_queued_subset(ready);
    }

    pub(crate) fn spawn_run_queued_subset(&mut self, items: Vec<QueuedWorkItem>) {
        if items.is_empty() {
            return;
        }
        self.spawn_run_target(PreflightRunTarget::PendingQueue(items));
    }

    pub(crate) fn cancel_on_demand_gpu_task(&mut self) {
        if let Some(flag) = self.on_demand_gpu_cancel.as_ref() {
            flag.store(true, Ordering::Relaxed);
            self.status_text = "Cancelling GPU task...".to_owned();
        }
    }

    pub(crate) fn toggle_vision_llm_enabled(&mut self) {
        let first_llm_id = self.default_vision_llm_model_id();
        let Some(handle) = self.active_project.as_mut() else {
            return;
        };
        let next = !handle.project.system.vision_llm.enabled;
        handle.project.system.vision_llm.enabled = next;
        if next
            && handle.project.system.vision_llm.model_id.trim().is_empty()
            && let Some(id) = first_llm_id
        {
            handle.project.system.vision_llm.model_id = id;
        }
        self.sync_simple_edits_from_selection();
        self.sync_json_editor_from_selection();
        self.mark_project_dirty();
        self.status_text = if next {
            "Vision LLM (Image-to-Text) enabled".to_owned()
        } else {
            "Vision LLM (Image-to-Text) disabled".to_owned()
        };
        self.spawn_save_project();
    }

    pub(crate) fn spawn_describe_reference(&mut self, work_item_id: String, input_idx: usize) {
        if self.is_gpu_busy() {
            self.status_text =
                "Another GPU task is already running — wait for it to finish or cancel it."
                    .to_owned();
            return;
        }
        self.flush_active_editor_into_project();
        let Some(handle) = self.active_project.as_ref() else {
            return;
        };
        let vision_cfg = handle.project.system.vision_llm.clone();
        if !vision_cfg.enabled || vision_cfg.model_id.trim().is_empty() {
            self.status_text =
                "Enable Vision LLM (Image-to-Text) and select a model in System Config first."
                    .to_owned();
            return;
        }
        let Some(wi) = handle
            .project
            .work_items
            .iter()
            .find(|w| w.id == work_item_id)
        else {
            return;
        };
        let Some(inp) = wi.inputs.get(input_idx) else {
            return;
        };
        let rel_path = match inp {
            crate::project::WorkInput::AssetFile { path, .. } => Some(path.clone()),
            crate::project::WorkInput::OutputRef { output_id, .. } => handle
                .project
                .output_record_by_id(output_id)
                .map(|r| r.path.clone()),
            crate::project::WorkInput::WorkItemOutput {
                work_item_id: up_id,
                ..
            } => handle
                .project
                .latest_output_for_work_item(up_id)
                .map(|r| r.path.clone())
                .or_else(|| {
                    handle
                        .project
                        .work_items
                        .iter()
                        .find(|w| &w.id == up_id)
                        .map(|w| w.output_path.clone())
                }),
        };
        let Some(rel) = rel_path else {
            self.status_text = "Selected reference has no image file yet.".to_owned();
            return;
        };
        let abs_path = handle.root.join(&rel);
        if !abs_path.is_file() {
            self.status_text = format!("Reference file not found on disk: {rel}");
            return;
        }
        let adapter = if wi.adapter.is_valid_for_kind(wi.kind) {
            wi.adapter
        } else {
            crate::project::ModelAdapter::infer_for_model(wi.kind, &wi.model_id)
        };
        let role_label = inp.role().label().to_owned();
        let remote_target = handle
            .project
            .system
            .execution_server_id
            .as_deref()
            .and_then(|id| {
                self.config
                    .remembered_servers
                    .iter()
                    .find(|s| s.id == id)
                    .map(|s| (s.host.clone(), s.port, s.name.clone(), s.auth_token.clone()))
            });
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let target_label = remote_target
            .as_ref()
            .map(|(_, _, n, _)| format!(" on {n}"))
            .unwrap_or_default();
        self.on_demand_gpu_task = Some(format!(
            "Generating reference #{} description{target_label}...",
            input_idx + 1
        ));
        self.on_demand_gpu_cancel = Some(cancel.clone());
        self.status_text = format!(
            "Analyzing reference #{} with Vision LLM{target_label}...",
            input_idx + 1
        );
        let project_root = handle.root.clone();
        let project_name = handle.project.name.clone();
        let work_item_name = wi.name.clone();
        let target_model_id = wi.model_id.clone();
        let lora_train_cfg =
            (wi.kind == WorkItemKind::LoraTrain).then(|| wi.tuning.lora_train.clone());
        let hf_home = self.config.hf_cache_dir.clone();

        let _ = rune::task::spawn("vision-describe-ref", move || {
            let source_hash = std::fs::read(&abs_path).ok().map(|bytes| {
                WorkItem::reference_description_fingerprint(
                    &bytes,
                    &role_label,
                    adapter,
                    &vision_cfg.model_id,
                )
            });
            let result = if let Some((host, port, _, token)) = remote_target {
                network::remote_describe_reference(
                    &host,
                    port,
                    token.as_deref(),
                    &vision_cfg,
                    &abs_path,
                    adapter,
                    &target_model_id,
                    input_idx,
                    &role_label,
                    &project_name,
                    &work_item_name,
                )
            } else {
                let store = rune::credentials::Credentials::system();
                let hf_token = auth::resolve_token(&store).map(|(t, _)| t);
                let hub_dir = hf::cache::resolve_hf_hub_dir(hf_home.as_deref());
                if let Some(ref lt) = lora_train_cfg {
                    crate::prompt_expand::describe_single_lora_training_image(
                        &vision_cfg,
                        &hub_dir,
                        hf_token.as_deref(),
                        &abs_path,
                        lt,
                        &cancel,
                    )
                } else {
                    crate::prompt_expand::describe_single_reference_image(
                        &vision_cfg,
                        &hub_dir,
                        hf_token.as_deref(),
                        &abs_path,
                        adapter,
                        &target_model_id,
                        input_idx,
                        &role_label,
                        &cancel,
                    )
                }
            };
            let _ = tx.send(AppEvent::OnDemandReferenceDescribed {
                project_root,
                work_item_id,
                input_idx,
                source_hash,
                result,
            });
            waker();
        });
    }

    pub(crate) fn spawn_expand_single_prompt(&mut self, work_item_id: String) {
        if self.is_gpu_busy() {
            self.status_text =
                "Another GPU task is already running — wait for it to finish or cancel it."
                    .to_owned();
            return;
        }
        self.flush_active_editor_into_project();
        let Some(handle) = self.active_project.as_ref() else {
            return;
        };
        let llm_cfg = handle.project.system.local_llm.clone();
        if !llm_cfg.enabled || llm_cfg.model_id.trim().is_empty() {
            self.status_text =
                "Enable Local LLM and select a GGUF model in System Config first.".to_owned();
            return;
        }
        let Some(mut wi) = handle
            .project
            .work_items
            .iter()
            .find(|w| w.id == work_item_id)
            .cloned()
        else {
            return;
        };
        if !wi.adapter.is_valid_for_kind(wi.kind) {
            wi.adapter = crate::project::ModelAdapter::infer_for_model(wi.kind, &wi.model_id);
        }
        let remote_target = handle
            .project
            .system
            .execution_server_id
            .as_deref()
            .and_then(|id| {
                self.config
                    .remembered_servers
                    .iter()
                    .find(|s| s.id == id)
                    .map(|s| (s.host.clone(), s.port, s.name.clone(), s.auth_token.clone()))
            });
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let target_label = remote_target
            .as_ref()
            .map(|(_, _, n, _)| format!(" on {n}"))
            .unwrap_or_default();
        self.on_demand_gpu_task =
            Some(format!("Expanding prompt for {}{target_label}...", wi.name));
        self.on_demand_gpu_cancel = Some(cancel.clone());
        self.status_text = format!(
            "Expanding prompt for {} with Local LLM{target_label}...",
            wi.name
        );
        let project_root = handle.root.clone();
        let project_name = handle.project.name.clone();
        let source_hash = wi.expansion_fingerprint(&llm_cfg.model_id);
        let hf_home = self.config.hf_cache_dir.clone();

        let _ = rune::task::spawn("llm-expand-single", move || {
            let result = if let Some((host, port, _, token)) = remote_target {
                network::remote_expand_prompt(
                    &host,
                    port,
                    token.as_deref(),
                    &llm_cfg,
                    &wi,
                    &project_name,
                )
            } else {
                let store = rune::credentials::Credentials::system();
                let hf_token = auth::resolve_token(&store).map(|(t, _)| t);
                let hub_dir = hf::cache::resolve_hf_hub_dir(hf_home.as_deref());
                crate::prompt_expand::expand_single_work_item_prompt(
                    &llm_cfg,
                    &hub_dir,
                    hf_token.as_deref(),
                    Some(&project_root),
                    &wi,
                    &cancel,
                )
            };
            let _ = tx.send(AppEvent::OnDemandPromptExpanded {
                project_root,
                work_item_id,
                source_hash,
                result,
            });
            waker();
        });
    }

    pub(crate) fn spawn_expand_single_audio_prompt(&mut self, work_item_id: String) {
        if self.is_gpu_busy() {
            self.status_text =
                "Another GPU task is already running — wait for it to finish or cancel it."
                    .to_owned();
            return;
        }
        self.flush_active_editor_into_project();
        let Some(handle) = self.active_project.as_ref() else {
            return;
        };
        let llm_cfg = handle.project.system.local_llm.clone();
        if !llm_cfg.enabled || llm_cfg.model_id.trim().is_empty() {
            self.status_text =
                "Enable Local LLM and select a GGUF model in System Config first.".to_owned();
            return;
        }
        let Some(mut wi) = handle
            .project
            .work_items
            .iter()
            .find(|w| w.id == work_item_id)
            .cloned()
        else {
            return;
        };
        wi.audio.adapter = wi.audio.effective_adapter();
        let remote_target = handle
            .project
            .system
            .execution_server_id
            .as_deref()
            .and_then(|id| {
                self.config
                    .remembered_servers
                    .iter()
                    .find(|s| s.id == id)
                    .map(|s| (s.host.clone(), s.port, s.name.clone(), s.auth_token.clone()))
            });
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let target_label = remote_target
            .as_ref()
            .map(|(_, _, n, _)| format!(" on {n}"))
            .unwrap_or_default();
        self.on_demand_gpu_task = Some(format!(
            "Expanding audio prompt for {}{target_label}...",
            wi.name
        ));
        self.on_demand_gpu_cancel = Some(cancel.clone());
        self.status_text = format!(
            "Expanding audio prompt for {} with Local LLM{target_label}...",
            wi.name
        );
        let project_root = handle.root.clone();
        let project_name = handle.project.name.clone();
        let source_hash = wi
            .audio
            .expansion_fingerprint(&wi.composite_prompt(), &llm_cfg.model_id);
        let hf_home = self.config.hf_cache_dir.clone();

        let _ = rune::task::spawn("llm-expand-single-audio", move || {
            let result = if let Some((host, port, _, token)) = remote_target {
                network::remote_expand_audio_prompt(
                    &host,
                    port,
                    token.as_deref(),
                    &llm_cfg,
                    &wi,
                    &project_name,
                )
            } else {
                let store = rune::credentials::Credentials::system();
                let hf_token = auth::resolve_token(&store).map(|(t, _)| t);
                let hub_dir = hf::cache::resolve_hf_hub_dir(hf_home.as_deref());
                crate::prompt_expand::expand_single_audio_prompt(
                    &llm_cfg,
                    &hub_dir,
                    hf_token.as_deref(),
                    &wi,
                    &cancel,
                )
            };
            let _ = tx.send(AppEvent::OnDemandAudioPromptExpanded {
                project_root,
                work_item_id,
                source_hash,
                result,
            });
            waker();
        });
    }

    pub(crate) fn spawn_run_queue(&mut self) {
        let remote_pipelining = self.can_submit_remote_batch();
        if !remote_pipelining && self.is_gpu_busy() {
            self.status_text =
                "Another GPU task is currently running — wait for it to finish or cancel it first."
                    .to_owned();
            return;
        }
        self.flush_active_editor_into_project();
        let Some(handle) = self.active_project.as_ref() else {
            self.status_text = "Open a project with work items first".to_owned();
            return;
        };
        if handle.project.queued_items.is_empty() {
            self.status_text =
                "Queue is empty — click + on a work item to add it to the queue".to_owned();
            return;
        }
        let queued = handle.project.queued_items.clone();
        if remote_pipelining && !self.active_remote_jobs.is_empty() {
            let mut ready = Vec::new();
            let mut waiting = Vec::new();
            for q in queued {
                if let Some(up_name) = self.in_flight_upstream_name(&q) {
                    waiting.push((q.id, up_name));
                } else {
                    ready.push(q);
                }
            }
            for (wait_id, _) in &waiting {
                self.deferred_lan_queue_ids.insert(wait_id.clone());
            }
            if !ready.is_empty() {
                self.spawn_run_target(PreflightRunTarget::PendingQueue(ready));
            } else if let Some((_, first_up)) = waiting.first() {
                self.status_text = format!(
                    "Waiting for '{}' to finish before streaming {} chained item(s) to server...",
                    first_up,
                    waiting.len()
                );
            }
            return;
        }
        self.spawn_run_target(PreflightRunTarget::PendingQueue(queued));
    }

    pub(crate) fn spawn_retry_failed_work_items(&mut self) {
        if self.is_gpu_busy() {
            self.status_text =
                "Another GPU task is currently running — wait for it to finish or cancel it first."
                    .to_owned();
            return;
        }
        if !self.failed_queue_snapshots.is_empty() {
            let snapshots: Vec<QueuedWorkItem> =
                self.failed_queue_snapshots.values().cloned().collect();
            self.spawn_run_target(PreflightRunTarget::RetrySnapshots(snapshots));
            return;
        }
        let Some(handle) = self.active_project.as_ref() else {
            return;
        };
        let failed_ids: Vec<String> = handle
            .project
            .work_items
            .iter()
            .filter(|w| {
                matches!(
                    self.work_item_states.get(&w.id),
                    Some(WorkItemRunState::Failed { .. })
                )
            })
            .map(|w| w.id.clone())
            .collect();
        if failed_ids.is_empty() {
            self.status_text = "No failed work items to retry".to_owned();
            return;
        }
        self.spawn_run_work_items(failed_ids);
    }

    pub(crate) fn spawn_run_single_work_item(&mut self, work_item_id: String) {
        let wi_kind = self
            .active_project
            .as_ref()
            .and_then(|h| h.project.work_items.iter().find(|w| w.id == work_item_id))
            .map(|w| w.kind);
        if wi_kind == Some(WorkItemKind::CharacterDataset) {
            self.enqueue_character_shots(work_item_id, project::CharacterRunMode::AllEnabled, true);
            return;
        }
        if wi_kind == Some(WorkItemKind::Story) {
            self.context_menu = None;
            self.spawn_synthesize_character_from_story(work_item_id);
            return;
        }
        if self.queue_running {
            self.status_text =
                "Queue is currently running — click + on the work item to add it to the queue instead."
                    .to_owned();
            return;
        }
        if self.is_gpu_busy() {
            self.status_text =
                "Another GPU task is currently running — wait for it to finish or cancel it first."
                    .to_owned();
            return;
        }
        self.flush_active_editor_into_project();
        self.context_menu = None;
        self.spawn_run_work_items(vec![work_item_id]);
    }

    pub(crate) fn open_variations_modal(&mut self, work_item_id: String) {
        self.context_menu = None;
        self.flush_active_editor_into_project();
        let Some(handle) = self.active_project.as_ref() else {
            return;
        };
        let Some(item) = handle
            .project
            .work_items
            .iter()
            .find(|w| w.id == work_item_id)
        else {
            return;
        };
        if matches!(
            item.kind,
            WorkItemKind::VideoConcat
                | WorkItemKind::LoraTrain
                | WorkItemKind::CharacterDataset
                | WorkItemKind::Story
        ) {
            self.status_text = if item.kind == WorkItemKind::LoraTrain {
                "Seed variations do not apply to LoRA training work items.".to_owned()
            } else if item.kind == WorkItemKind::CharacterDataset {
                "Use Candidates/Shot (K) or per-shot Re-roll inside the Character Dataset panel."
                    .to_owned()
            } else if item.kind == WorkItemKind::Story {
                "Seed variations do not apply to Story work items.".to_owned()
            } else {
                "Video concatenation is deterministic and does not use a seed.".to_owned()
            };
            return;
        }
        let caps = item.adapter.capabilities(&item.model_id);
        let num_images_per_prompt = if caps.uses_num_images {
            item.tuning.num_images_per_prompt.max(1)
        } else {
            1
        };
        let output_uses_uuid = Path::new(&item.output_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .is_some_and(project::is_uuid_v4_str);
        if self.variations_count_edit.text.trim().is_empty() {
            self.variations_count_edit = rune::TextEdit::new("4");
        }
        self.variations_modal = Some(GenerateVariationsModalState {
            work_item_id: item.id.clone(),
            work_item_name: item.name.clone(),
            num_images_per_prompt,
            audio_enabled: item.kind == WorkItemKind::VideoGenerate && item.audio.enabled,
            output_uses_uuid,
            error: None,
        });
    }

    pub(crate) fn close_variations_modal(&mut self) {
        self.variations_modal = None;
    }

    pub(crate) fn submit_variations_modal(&mut self) {
        let count_raw = self.variations_count_edit.text.trim().to_owned();
        let parsed = count_raw
            .parse::<usize>()
            .ok()
            .filter(|&n| (1..=100).contains(&n));
        let Some(count) = parsed else {
            if let Some(m) = self.variations_modal.as_mut() {
                m.error = Some("Enter a whole number between 1 and 100.".to_owned());
            }
            return;
        };
        let Some(modal) = self.variations_modal.take() else {
            return;
        };
        self.variations_count_edit = rune::TextEdit::new(count.to_string());
        self.enqueue_variations(modal.work_item_id, count);
    }

    pub(crate) fn enqueue_variations(&mut self, base_work_item_id: String, count: usize) {
        if !(1..=100).contains(&count) {
            self.status_text = "Variation count must be between 1 and 100.".to_owned();
            return;
        }
        self.flush_active_editor_into_project();
        self.context_menu = None;
        let active_snaps = self.active_queue_snapshots.clone();
        let added = {
            let Some(handle) = self.active_project.as_mut() else {
                self.status_text = "Open a project with work items first".to_owned();
                return;
            };
            let Some(item) = handle
                .project
                .work_items
                .iter()
                .find(|w| w.id == base_work_item_id)
                .cloned()
            else {
                self.status_text = "Selected work item no longer exists".to_owned();
                return;
            };
            if item.kind == WorkItemKind::VideoConcat {
                self.status_text =
                    "Video concatenation is deterministic and does not use a seed.".to_owned();
                return;
            }
            let seeds = crate::workspace::random_unique_seeds(count, item.tuning.seed);
            let audio_seeds = if item.kind == WorkItemKind::VideoGenerate && item.audio.enabled {
                Some(crate::workspace::random_unique_seeds(
                    count,
                    item.audio.tuning.seed,
                ))
            } else {
                None
            };
            let root = handle.root.clone();
            let history = handle.project.output_history.clone();
            let added_entries = handle.project.enqueue_variations_with_active(
                &base_work_item_id,
                &seeds,
                audio_seeds.as_deref(),
                &active_snaps,
            );
            if let Some(entries) = added_entries {
                let start_idx = handle
                    .project
                    .queued_items
                    .len()
                    .saturating_sub(entries.len());
                project::freeze_queued_items_static_inputs_to_provenance(
                    &root,
                    &history,
                    &mut handle.project.queued_items[start_idx..],
                );
                let frozen_entries = handle.project.queued_items[start_idx..].to_vec();
                Some((item.name, frozen_entries, handle.project.queued_items.len()))
            } else {
                None
            }
        };
        let Some((base_name, entries, pending)) = added else {
            return;
        };
        let count_added = entries.len();
        self.mark_project_dirty();
        self.spawn_save_project();

        if self.config.queue_behavior == crate::config::QueueBehavior::Continuous {
            // In Continuous mode targeting a LAN server, immediately bundle and stream all
            // variation snapshots together unless chained to an in-flight upstream step.
            if self.selected_remote_server().is_some()
                && self.on_demand_gpu_task.is_none()
                && self.active_local_job_id.is_none()
            {
                let blocked_upstream = entries.iter().find_map(|e| self.in_flight_upstream_name(e));
                if let Some(up_name) = blocked_upstream {
                    for e in &entries {
                        self.deferred_lan_queue_ids.insert(e.id.clone());
                    }
                    self.status_text = format!(
                        "Queued {count_added} variation(s) of '{base_name}' — waiting for '{up_name}' to finish before streaming to server"
                    );
                } else {
                    self.spawn_run_queued_subset(entries);
                }
                return;
            }
            // Locally in Continuous mode: start immediately if idle; otherwise auto-start on QueueFinished.
            if !self.queue_running && !self.is_gpu_busy() {
                self.spawn_run_queue();
                return;
            }
            self.status_text = format!(
                "Added {count_added} variation(s) of '{base_name}' to queue ({pending} pending — will auto-start when current run finishes)"
            );
            return;
        }

        // Batching (Default) mode: hold variations in the Working Queue until the user runs the queue.
        self.status_text = if self.queue_running {
            format!(
                "Added {count_added} variation(s) of '{base_name}' to queue ({pending} pending — click Run Queue after current run finishes)"
            )
        } else {
            format!("Added {count_added} variation(s) of '{base_name}' to queue ({pending} queued)")
        };
    }

    /// Expands a `WorkItemKind::CharacterDataset` stage or single-shot re-roll into standard
    /// immutable `ImageGenerate` `QueuedWorkItem` snapshots and optionally starts the queue.
    pub(crate) fn enqueue_character_shots(
        &mut self,
        work_item_id: String,
        mode: project::CharacterRunMode,
        run_immediately_if_idle: bool,
    ) {
        self.flush_active_editor_into_project();
        self.context_menu = None;
        let active_snaps = self.active_queue_snapshots.clone();
        let added = {
            let Some(handle) = self.active_project.as_mut() else {
                self.status_text = "Open a project first.".to_owned();
                return;
            };
            // Auto-apply any pending signature concept tags before enqueueing so newly added tags
            // are never silently omitted from generated Stage 1 / Stage 2 shots.
            if let Some(wi) = handle
                .project
                .work_items
                .iter_mut()
                .find(|w| w.id == work_item_id)
                && wi.tuning.character_dataset.plan_needs_rebuild
                && !wi.tuning.character_dataset.concept_tags.is_empty()
            {
                wi.tuning.character_dataset.assign_concept_tags_to_shots();
            }
            let root = handle.root.clone();
            let history = handle.project.output_history.clone();
            match handle.project.enqueue_character_shots_with_active(
                &work_item_id,
                &mode,
                &active_snaps,
            ) {
                Ok(entries) => {
                    // Create or reuse the dedicated virtual Outputs folder only after enqueue validation succeeds.
                    if let Some(wi_idx) = handle
                        .project
                        .work_items
                        .iter()
                        .position(|w| w.id == work_item_id)
                    {
                        let existing_ok = handle.project.work_items[wi_idx]
                            .tuning
                            .character_dataset
                            .output_folder_id
                            .as_deref()
                            .is_some_and(|fid| handle.project.outputs_tree.folder(fid).is_some());
                        if !existing_ok {
                            let raw_name = handle.project.work_items[wi_idx]
                                .tuning
                                .character_dataset
                                .character_name
                                .trim()
                                .to_owned();
                            let folder_label = if raw_name.is_empty() {
                                format!("Character: {}", handle.project.work_items[wi_idx].name)
                            } else {
                                format!("Character: {raw_name}")
                            };
                            let existing_by_name = handle
                                .project
                                .outputs_tree
                                .folders
                                .iter()
                                .find(|f| f.name.eq_ignore_ascii_case(&folder_label))
                                .map(|f| f.id.clone());
                            let fid = existing_by_name.unwrap_or_else(|| {
                                handle
                                    .project
                                    .outputs_tree
                                    .create_folder(None, &folder_label)
                            });
                            handle.project.work_items[wi_idx]
                                .tuning
                                .character_dataset
                                .output_folder_id = Some(fid);
                        }
                    }

                    let start_idx = handle
                        .project
                        .queued_items
                        .len()
                        .saturating_sub(entries.len());
                    project::freeze_queued_items_static_inputs_to_provenance(
                        &root,
                        &history,
                        &mut handle.project.queued_items[start_idx..],
                    );
                    let frozen = handle.project.queued_items[start_idx..].to_vec();
                    let char_name = handle
                        .project
                        .work_items
                        .iter()
                        .find(|w| w.id == work_item_id)
                        .map(|w| w.name.clone())
                        .unwrap_or_else(|| "Character".to_owned());
                    Ok((char_name, frozen, handle.project.queued_items.len()))
                }
                Err(err) => Err(err),
            }
        };

        let (char_name, entries, pending) = match added {
            Ok(v) => v,
            Err(err) => {
                self.status_text = err;
                return;
            }
        };

        let count_added = entries.len();
        self.sync_simple_edits_from_selection_preserving();
        self.sync_json_editor_if_clean();
        self.mark_project_dirty();
        self.spawn_save_project_inner(true);

        let should_start = run_immediately_if_idle
            || self.config.queue_behavior == crate::config::QueueBehavior::Continuous;
        if should_start {
            if self.can_submit_remote_batch() {
                let blocked_upstream = entries.iter().find_map(|e| self.in_flight_upstream_name(e));
                if let Some(up_name) = blocked_upstream {
                    for e in &entries {
                        self.deferred_lan_queue_ids.insert(e.id.clone());
                    }
                    self.status_text = format!(
                        "Queued {count_added} shot(s) for '{char_name}' — waiting for '{up_name}' to finish before streaming to server"
                    );
                } else {
                    self.spawn_run_queued_subset(entries);
                }
                return;
            }
            if !self.queue_running && !self.is_gpu_busy() {
                if run_immediately_if_idle
                    && self.config.queue_behavior == crate::config::QueueBehavior::Batching
                {
                    self.spawn_run_queued_subset(entries);
                } else {
                    self.spawn_run_queue();
                }
                return;
            }
        }

        self.status_text = format!(
            "Queued {count_added} shot(s) for '{char_name}' ({pending} pending in Working Queue)"
        );
    }

    /// Re-scores all generated candidates of `work_item_id` (invoked by the manual `Score` button).
    pub(crate) fn spawn_score_character_dataset(&mut self, work_item_id: String) {
        self.spawn_score_character_dataset_inner(work_item_id, true);
    }

    /// Incrementally scores only newly generated / unscored candidates of `work_item_id`
    /// (invoked by `Auto-Score After Run` so unrelated already-scored anchors are never rescored).
    pub(crate) fn spawn_auto_score_character_dataset(&mut self, work_item_id: String) {
        self.spawn_score_character_dataset_inner(work_item_id, false);
    }

    /// Runs lightweight CPU identity consistency scoring (OpenCV YuNet + SFace/ArcFace ONNX, with
    /// optional Vision LLM fallback/override) on candidates of `work_item_id`.
    fn spawn_score_character_dataset_inner(
        &mut self,
        work_item_id: String,
        force_rescore_all: bool,
    ) {
        let Some(handle) = self.active_project.as_ref() else {
            return;
        };
        let key = (handle.root.clone(), work_item_id.clone());
        if self.active_character_scoring.contains(&key) {
            return;
        }
        let Some(wi) = handle
            .project
            .work_items
            .iter()
            .find(|w| w.id == work_item_id)
        else {
            return;
        };
        if wi.kind != WorkItemKind::CharacterDataset {
            return;
        }
        let engine = wi.tuning.character_dataset.scoring_engine;
        let vision_cfg = handle.project.system.vision_llm.clone();
        let vision_ready = vision_cfg.enabled && !vision_cfg.model_id.trim().is_empty();
        let uses_gpu = engine == project::CharacterScoringEngine::VisionLlm
            || (engine == project::CharacterScoringEngine::Auto && vision_ready);
        if uses_gpu && self.is_gpu_busy() {
            self.status_text =
                "Wait for the active GPU task to finish before running Vision LLM scoring."
                    .to_owned();
            return;
        }

        let mut hero_rels: Vec<String> = Vec::new();
        for inp in &wi.inputs {
            if !matches!(
                inp.role(),
                project::InputRole::Reference | project::InputRole::Anchor
            ) {
                continue;
            }
            match inp {
                project::WorkInput::AssetFile { path, .. } => hero_rels.push(path.clone()),
                project::WorkInput::OutputRef { output_id, .. } => {
                    if let Some(rec) = handle.project.output_record_by_id(output_id) {
                        hero_rels.push(rec.path.clone());
                    }
                }
                project::WorkInput::WorkItemOutput {
                    work_item_id: up_id,
                    ..
                } => {
                    if let Some(rec) = handle.project.latest_output_for_work_item(up_id) {
                        hero_rels.push(rec.path.clone());
                    }
                }
            }
        }
        let anchor_refs: Vec<(String, String)> = wi
            .tuning
            .character_dataset
            .promoted_anchor_outputs()
            .into_iter()
            .filter(|(_, rel, _, _)| !hero_rels.contains(rel))
            .map(|(oid, rel, _, _)| (oid, rel))
            .collect();
        if hero_rels.is_empty() && anchor_refs.is_empty() {
            self.status_text =
                "Attach a Hero character reference image before scoring consistency.".to_owned();
            return;
        }
        let mut cand_inputs: Vec<crate::character_score::CharacterScoreCandidateInput> = Vec::new();
        let mut dedup_peers: Vec<crate::character_score::CharacterDedupPeerInput> = Vec::new();
        for shot in &wi.tuning.character_dataset.shots {
            let is_stage1 = shot.stage == project::CharacterStage::Stage1Anchor;
            if let Some(list) = wi.tuning.character_dataset.candidates.get(&shot.id) {
                for c in list {
                    if c.rel_path.trim().is_empty() {
                        continue;
                    }
                    if force_rescore_all || !c.is_scored_for(engine) {
                        cand_inputs.push(crate::character_score::CharacterScoreCandidateInput {
                            output_id: c.output_id.clone(),
                            rel_path: c.rel_path.clone(),
                            shot_id: shot.id.clone(),
                            is_stage1,
                            selected: c.selected,
                        });
                    } else if c.selected {
                        dedup_peers.push(crate::character_score::CharacterDedupPeerInput {
                            output_id: c.output_id.clone(),
                            shot_id: shot.id.clone(),
                            rel_path: c.rel_path.clone(),
                        });
                    }
                }
            }
        }
        if cand_inputs.is_empty() {
            if force_rescore_all {
                self.status_text = "No generated character shots to score yet.".to_owned();
            }
            return;
        }

        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        let project_root = handle.root.clone();
        let configured_python = handle.project.system.python_bin.clone();
        let hf_home = self.config.hf_cache_dir.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let wi_id = work_item_id.clone();

        self.active_character_scoring.insert(key);
        if uses_gpu {
            self.on_demand_gpu_task = Some(format!(
                "Scoring {} character shot(s) with Vision LLM...",
                cand_inputs.len()
            ));
            self.on_demand_gpu_cancel = Some(cancel.clone());
        }
        self.status_text = format!(
            "Scoring consistency across {} character shot(s)...",
            cand_inputs.len()
        );

        let _ = rune::task::spawn("character-score", move || {
            let python_bin = crate::worker::resolve_python_bin(&configured_python);
            let existing_heroes: Vec<String> = hero_rels
                .into_iter()
                .filter(|rel| project_root.join(rel).is_file())
                .collect();
            let existing_anchors: Vec<(String, String)> = anchor_refs
                .into_iter()
                .filter(|(_, rel)| project_root.join(rel).is_file())
                .collect();
            let existing_cands: Vec<crate::character_score::CharacterScoreCandidateInput> =
                cand_inputs
                    .into_iter()
                    .filter(|c| project_root.join(&c.rel_path).is_file())
                    .collect();
            let existing_peers: Vec<crate::character_score::CharacterDedupPeerInput> = dedup_peers
                .into_iter()
                .filter(|p| project_root.join(&p.rel_path).is_file())
                .collect();
            let result = if existing_cands.is_empty() {
                Err("No generated character shot files were found on disk.".to_owned())
            } else {
                let store = rune::credentials::Credentials::system();
                let hf_token = crate::hf::auth::resolve_token(&store).map(|(t, _)| t);
                let hf_hub_dir = crate::hf::cache::resolve_hf_hub_dir(hf_home.as_deref());
                crate::character_score::run_character_score_blocking(
                    &python_bin,
                    &project_root,
                    &existing_heroes,
                    &existing_anchors,
                    &existing_cands,
                    &existing_peers,
                    engine,
                    &vision_cfg,
                    &hf_hub_dir,
                    hf_token.as_deref(),
                    false,
                    &cancel,
                )
            };
            let _ = tx.send(AppEvent::CharacterScoringFinished {
                project_root,
                work_item_id: wi_id,
                uses_gpu,
                result,
            });
            waker();
        });
    }

    /// Runs Vision LLM once on the Hero character image to extract immutable identity traits and
    /// removable hero traits (clothing/background) for anti-bleed Stage 2 prompt generation.
    pub(crate) fn spawn_analyze_character_hero(&mut self, work_item_id: String) {
        self.flush_active_editor_into_project();
        if self.is_gpu_busy() {
            self.status_text =
                "Wait for the active GPU task to finish before running Vision hero analysis."
                    .to_owned();
            return;
        }
        let Some(handle) = self.active_project.as_ref() else {
            return;
        };
        let Some(wi) = handle
            .project
            .work_items
            .iter()
            .find(|w| w.id == work_item_id)
        else {
            return;
        };
        let hero_rel = wi.inputs.iter().find_map(|inp| {
            if !matches!(
                inp.role(),
                project::InputRole::Reference | project::InputRole::Anchor
            ) {
                return None;
            }
            match inp {
                project::WorkInput::AssetFile { path, .. } => Some(path.clone()),
                project::WorkInput::OutputRef { output_id, .. } => handle
                    .project
                    .output_record_by_id(output_id)
                    .map(|r| r.path.clone()),
                project::WorkInput::WorkItemOutput {
                    work_item_id: up_id,
                    ..
                } => handle
                    .project
                    .latest_output_for_work_item(up_id)
                    .map(|r| r.path.clone()),
            }
        });
        let Some(hero_rel) = hero_rel else {
            self.status_text = "Attach a Hero character reference image first.".to_owned();
            return;
        };
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        let project_root = handle.root.clone();
        let hero_abs = project_root.join(&hero_rel);
        let vision_cfg = handle.project.system.vision_llm.clone();
        let hf_home = self.config.hf_cache_dir.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        self.on_demand_gpu_task = Some("Analyzing hero character with Vision LLM...".to_owned());
        self.on_demand_gpu_cancel = Some(cancel.clone());
        self.status_text = "Analyzing Hero character traits with Vision LLM...".to_owned();

        let _ = rune::task::spawn("character-hero-analyze", move || {
            let store = rune::credentials::Credentials::system();
            let hf_token = crate::hf::auth::resolve_token(&store).map(|(t, _)| t);
            let hf_hub_dir = crate::hf::cache::resolve_hf_hub_dir(hf_home.as_deref());
            let result = crate::prompt_expand::analyze_character_hero_image(
                &vision_cfg,
                &hf_hub_dir,
                hf_token.as_deref(),
                &hero_abs,
                &cancel,
            );
            let _ = tx.send(AppEvent::CharacterHeroAnalyzed {
                project_root,
                work_item_id,
                result,
            });
            waker();
        });
    }

    /// Splits a newly rendered Stage 1 2x2 turnaround grid into 4 aligned anchor images off-thread.
    pub(crate) fn spawn_split_turnaround_sheet(
        &mut self,
        work_item_id: String,
        sheet_rel_path: String,
        seed: u64,
    ) {
        let Some(handle) = self.active_project.as_ref() else {
            return;
        };
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        let project_root = handle.root.clone();
        let configured_python = handle.project.system.python_bin.clone();
        let out_dir_rel = handle.project.output_dir.clone();
        let stem_prefix = format!(
            "turnaround_{}",
            project::new_uuid_v4().split('-').next().unwrap_or("grid")
        );
        self.status_text = "Splitting 2x2 turnaround sheet into 4 canonical anchors...".to_owned();

        let _ = rune::task::spawn("character-split-2x2", move || {
            let python_bin = crate::worker::resolve_python_bin(&configured_python);
            let result = crate::character_score::run_split_turnaround_blocking(
                &python_bin,
                &project_root,
                &sheet_rel_path,
                &out_dir_rel,
                &stem_prefix,
            );
            let _ = tx.send(AppEvent::CharacterTurnaroundSplitFinished {
                project_root,
                work_item_id,
                seed,
                result,
            });
            waker();
        });
    }

    /// Resolves the effective rewrite theme for Local LLM shot authoring: uses `theme_hint` when
    /// provided, or synthesizes a concept-focused theme from the character's domain and signature
    /// concept tags so concept-only rewrites work without requiring a genre prompt.
    fn effective_character_rewrite_theme(ch: &project::CharacterDatasetConfig) -> Option<String> {
        let explicit = ch.theme_hint.trim();
        if !explicit.is_empty() {
            return Some(explicit.to_owned());
        }
        if ch.concept_tags.is_empty() {
            return None;
        }
        let labels: Vec<String> = ch
            .concept_tags
            .iter()
            .map(|t| {
                let lbl = t.label.trim();
                if !lbl.is_empty() {
                    lbl.to_owned()
                } else {
                    t.display_name()
                }
            })
            .collect();
        Some(format!(
            "{} scenes highlighting {}",
            ch.domain.label(),
            labels.join(", ")
        ))
    }

    /// Opens the destructive confirmation dialog before authoring a brand-new Stage 2 shot list
    /// from scratch via Local LLM tailored to character, theme, and signature concept tags.
    pub(crate) fn open_rewrite_character_shots_confirm(&mut self, work_item_id: String) {
        self.flush_active_editor_into_project();
        if self.is_gpu_busy() {
            self.status_text =
                "Wait for the active GPU task to finish before rewriting shots with Local LLM."
                    .to_owned();
            return;
        }
        let Some(handle) = self.active_project.as_ref() else {
            return;
        };
        let Some(wi) = handle
            .project
            .work_items
            .iter()
            .find(|w| w.id == work_item_id)
        else {
            return;
        };
        let ch = &wi.tuning.character_dataset;
        let Some(theme) = Self::effective_character_rewrite_theme(ch) else {
            self.status_text =
                "Enter a Scene Theme (or add a Signature Concept Tag) before rewriting shots."
                    .to_owned();
            return;
        };
        let target_count = match ch.pack_size {
            project::CharacterPackSize::Compact12 => 12,
            project::CharacterPackSize::Standard20 => 20,
            project::CharacterPackSize::Comprehensive32 => 32,
            project::CharacterPackSize::Custom => (ch.custom_shot_count as usize).clamp(
                project::character_presets::MIN_STAGE2_SHOT_COUNT_OVERRIDE,
                project::character_presets::MAX_STAGE2_SHOT_COUNT_OVERRIDE,
            ),
        };
        let existing_stage2_candidates: usize = ch
            .shots
            .iter()
            .filter(|s| s.stage == project::CharacterStage::Stage2Dataset)
            .map(|s| ch.candidates.get(&s.id).map_or(0, Vec::len))
            .sum();
        let plan_summary = project::character_presets::describe_tailored_stage2_plan(
            target_count,
            &ch.concept_tags,
        );
        let character_name = if ch.character_name.trim().is_empty() {
            wi.name.clone()
        } else {
            ch.character_name.trim().to_owned()
        };
        self.rewrite_character_shots_confirm = Some(crate::RewriteCharacterShotsConfirmState {
            work_item_id,
            character_name,
            theme,
            target_count,
            plan_summary,
            existing_stage2_candidates,
            clear_stage2_candidates: existing_stage2_candidates > 0,
        });
    }

    /// Runs Local LLM once to author a brand-new Stage 2 shot distribution from scratch for
    /// `cfg.theme_hint`, character traits, and configured signature concept tags.
    pub(crate) fn spawn_tailor_character_shots(
        &mut self,
        work_item_id: String,
        clear_stage2_candidates: bool,
    ) {
        self.flush_active_editor_into_project();
        if self.is_gpu_busy() {
            self.status_text =
                "Wait for the active GPU task to finish before rewriting shots with Local LLM."
                    .to_owned();
            return;
        }
        let (
            project_root,
            llm_cfg,
            theme,
            domain,
            keep_outfit,
            class_token,
            identity_summary,
            concept_tags,
            planned_skeleton,
        ) = {
            let Some(handle) = self.active_project.as_mut() else {
                return;
            };
            let Some(wi) = handle
                .project
                .work_items
                .iter_mut()
                .find(|w| w.id == work_item_id)
            else {
                return;
            };
            let ch = &mut wi.tuning.character_dataset;
            let Some(theme) = Self::effective_character_rewrite_theme(ch) else {
                self.status_text =
                    "Enter a Scene Theme (or add a Signature Concept Tag) before rewriting shots."
                        .to_owned();
                return;
            };
            let target_count = match ch.pack_size {
                project::CharacterPackSize::Compact12 => 12,
                project::CharacterPackSize::Standard20 => 20,
                project::CharacterPackSize::Comprehensive32 => 32,
                project::CharacterPackSize::Custom => (ch.custom_shot_count as usize).clamp(
                    project::character_presets::MIN_STAGE2_SHOT_COUNT_OVERRIDE,
                    project::character_presets::MAX_STAGE2_SHOT_COUNT_OVERRIDE,
                ),
            };
            let skeleton = project::character_presets::plan_tailored_stage2_skeleton(
                target_count,
                &ch.concept_tags,
            );
            (
                handle.root.clone(),
                handle.project.system.local_llm.clone(),
                theme,
                ch.domain,
                ch.keep_signature_outfit,
                ch.class_token.clone(),
                ch.identity_summary.clone(),
                ch.concept_tags.clone(),
                skeleton,
            )
        };
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        let hf_home = self.config.hf_cache_dir.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let count = planned_skeleton.len();
        self.on_demand_gpu_task = Some(format!(
            "Rewriting {count} Stage 2 shots for '{theme}' with Local LLM..."
        ));
        self.on_demand_gpu_cancel = Some(cancel.clone());
        self.status_text = format!(
            "Authoring {count} brand-new Stage 2 shot(s) for theme '{theme}' with Local LLM..."
        );

        let _ = rune::task::spawn("character-tailor-shots", move || {
            let store = rune::credentials::Credentials::system();
            let hf_token = crate::hf::auth::resolve_token(&store).map(|(t, _)| t);
            let hf_hub_dir = crate::hf::cache::resolve_hf_hub_dir(hf_home.as_deref());
            let result = crate::prompt_expand::tailor_character_shots_with_llm(
                &llm_cfg,
                &hf_hub_dir,
                hf_token.as_deref(),
                &theme,
                domain,
                keep_outfit,
                &class_token,
                &identity_summary,
                &concept_tags,
                &planned_skeleton,
                &cancel,
            );
            let _ = tx.send(AppEvent::CharacterShotsTailored {
                project_root,
                work_item_id,
                planned_skeleton: Some(planned_skeleton),
                clear_stage2_candidates,
                result,
            });
            waker();
        });
    }

    /// Runs the 2-pass Local LLM (or remote LAN server) Story -> Character synthesis pipeline
    /// for a `WorkItemKind::Story` item, creating or updating its 1:1 linked Character item.
    pub(crate) fn spawn_synthesize_character_from_story(&mut self, story_work_item_id: String) {
        self.flush_active_editor_into_project();
        if self.is_gpu_busy() {
            self.status_text =
                "Wait for the active GPU task to finish before generating a Character from Story."
                    .to_owned();
            return;
        }
        let Some(handle) = self.active_project.as_ref() else {
            return;
        };
        let llm_cfg = handle.project.system.local_llm.clone();
        if !llm_cfg.enabled || llm_cfg.model_id.trim().is_empty() {
            self.status_text =
                "Enable Local LLM and select a GGUF model in System Config first.".to_owned();
            return;
        }
        let Some(wi) = handle
            .project
            .work_items
            .iter()
            .find(|w| w.id == story_work_item_id)
        else {
            return;
        };
        if wi.kind != WorkItemKind::Story {
            return;
        }
        let mut story_cfg = wi.tuning.story.clone();
        story_cfg.sanitize();
        if story_cfg.prose.trim().is_empty() {
            self.status_text =
                "Enter your story prose (setting, character traits, environments, outfits) first."
                    .to_owned();
            return;
        }
        let story_name = wi.name.clone();
        let pack_label =
            if story_cfg.effective_pack_size() == crate::project::CharacterPackSize::Custom {
                format!("Custom ({})", story_cfg.target_stage2_shot_count())
            } else {
                story_cfg.effective_pack_size().short_label().to_owned()
            };
        let remote_target = handle
            .project
            .system
            .execution_server_id
            .as_deref()
            .and_then(|id| {
                self.config
                    .remembered_servers
                    .iter()
                    .find(|s| s.id == id)
                    .map(|s| (s.host.clone(), s.port, s.name.clone(), s.auth_token.clone()))
            });
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        let project_root = handle.root.clone();
        let project_name = handle.project.name.clone();
        let llm_model_id = llm_cfg.model_id.clone();
        let hf_home = self.config.hf_cache_dir.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let target_label = remote_target
            .as_ref()
            .map(|(_, _, n, _)| format!(" on {n}"))
            .unwrap_or_default();

        self.on_demand_gpu_task = Some(format!(
            "Synthesizing {pack_label} Character from '{story_name}'{target_label}..."
        ));
        self.on_demand_gpu_cancel = Some(cancel.clone());
        self.status_text = format!(
            "Synthesizing {pack_label} Character shots from '{story_name}' with Local LLM{target_label}..."
        );

        let _ = rune::task::spawn("story-synthesize-character", move || {
            let result = if let Some((host, port, _, token)) = remote_target {
                network::remote_synthesize_story_character(
                    &host,
                    port,
                    token.as_deref(),
                    &llm_cfg,
                    &story_cfg,
                    &story_name,
                    &project_name,
                )
            } else {
                let store = rune::credentials::Credentials::system();
                let hf_token = auth::resolve_token(&store).map(|(t, _)| t);
                let hf_hub_dir = hf::cache::resolve_hf_hub_dir(hf_home.as_deref());
                crate::prompt_expand::synthesize_character_from_story(
                    &llm_cfg,
                    &hf_hub_dir,
                    hf_token.as_deref(),
                    &story_cfg,
                    &story_name,
                    &cancel,
                )
            };
            let _ = tx.send(AppEvent::StoryCharacterSynthesized {
                project_root,
                story_work_item_id,
                llm_model_id,
                result,
            });
            waker();
        });
    }

    /// Runs CodeFormer / GFPGAN small-face detail polish on wide/full-body character shots (`face_px < 140`).
    pub(crate) fn spawn_polish_character_faces(&mut self, work_item_id: String) {
        if self.is_gpu_busy() {
            self.status_text =
                "Wait for the active GPU task to finish before running small-face polish."
                    .to_owned();
            return;
        }
        let Some(handle) = self.active_project.as_ref() else {
            return;
        };
        let Some(wi) = handle
            .project
            .work_items
            .iter()
            .find(|w| w.id == work_item_id)
        else {
            return;
        };
        let cands = wi.tuning.character_dataset.small_face_eligible_candidates();
        if cands.is_empty() {
            self.status_text =
                "No selected shots with small (<140 px) faces need polishing.".to_owned();
            return;
        }
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        let project_root = handle.root.clone();
        let configured_python = handle.project.system.python_bin.clone();
        let system = handle.project.system.clone();
        let hf_home = self.config.hf_cache_dir.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        self.on_demand_gpu_task = Some(format!(
            "Polishing small faces across {} character shot(s)...",
            cands.len()
        ));
        self.on_demand_gpu_cancel = Some(cancel.clone());
        self.status_text = format!(
            "Polishing small (<140 px) faces across {} character shot(s)...",
            cands.len()
        );

        let _ = rune::task::spawn("character-polish-faces", move || {
            let python_bin = crate::worker::resolve_python_bin(&configured_python);
            let existing: Vec<(String, String, u32)> = cands
                .into_iter()
                .filter(|(_, rel, _)| project_root.join(rel).is_file())
                .collect();
            let result = if existing.is_empty() {
                Err("No candidate files found on disk for small-face polish.".to_owned())
            } else {
                let store = rune::credentials::Credentials::system();
                let hf_token = crate::hf::auth::resolve_token(&store).map(|(t, _)| t);
                let hf_hub_dir = crate::hf::cache::resolve_hf_hub_dir(hf_home.as_deref());
                crate::character_score::run_polish_character_faces_blocking(
                    &python_bin,
                    &project_root,
                    &existing,
                    &system,
                    &hf_hub_dir,
                    hf_token.as_deref(),
                    140,
                    &cancel,
                )
            };
            let _ = tx.send(AppEvent::CharacterFacesPolished {
                project_root,
                work_item_id,
                result,
            });
            waker();
        });
    }

    pub(crate) fn build_active_variation_runs_from_steps(
        steps: &[PlannedStep],
        fallback_base_name: Option<&str>,
    ) -> BTreeMap<String, ActiveVariationRun> {
        let mut runs: BTreeMap<String, ActiveVariationRun> = BTreeMap::new();
        for step in steps {
            let Some(var_of) = step.variation_of.as_ref() else {
                continue;
            };
            let entry = runs.entry(var_of.clone()).or_insert_with(|| {
                let stripped = project::strip_auto_name_suffixes(&step.item.name);
                let base_name = fallback_base_name
                    .map(str::to_owned)
                    .filter(|s| !s.is_empty())
                    .or_else(|| (!stripped.is_empty()).then(|| stripped.to_owned()))
                    .unwrap_or_else(|| var_of.clone());
                ActiveVariationRun {
                    base_work_item_id: var_of.clone(),
                    base_work_item_name: base_name,
                    total: 0,
                    completed: 0,
                    failed: 0,
                    step_indices: BTreeMap::new(),
                    completed_step_ids: BTreeSet::new(),
                    current_variation: None,
                }
            });
            entry.total += 1;
            entry.step_indices.insert(step.item.id.clone(), entry.total);
        }
        runs
    }

    pub(crate) fn variation_run_for_step(
        &self,
        runner_id: Option<&str>,
        step_id: &str,
    ) -> Option<&ActiveVariationRun> {
        if let Some(rid) = runner_id {
            self.active_remote_jobs
                .iter()
                .find(|j| j.runner_id == rid)
                .and_then(|j| {
                    j.variation_runs
                        .values()
                        .find(|r| r.step_indices.contains_key(step_id))
                })
        } else {
            self.active_variation_runs
                .values()
                .find(|r| r.step_indices.contains_key(step_id))
        }
    }

    pub(crate) fn variation_run_for_step_mut(
        &mut self,
        runner_id: Option<&str>,
        step_id: &str,
    ) -> Option<&mut ActiveVariationRun> {
        if let Some(rid) = runner_id {
            self.active_remote_jobs
                .iter_mut()
                .find(|j| j.runner_id == rid)
                .and_then(|j| {
                    j.variation_runs
                        .values_mut()
                        .find(|r| r.step_indices.contains_key(step_id))
                })
        } else {
            self.active_variation_runs
                .values_mut()
                .find(|r| r.step_indices.contains_key(step_id))
        }
    }

    pub(crate) fn active_variation_run_for_base(
        &self,
        base_work_item_id: &str,
    ) -> Option<&ActiveVariationRun> {
        let active_root = self.active_project.as_ref().map(|h| h.root.as_path());
        if active_root.is_some()
            && self.active_local_project_root.as_deref() == active_root
            && let Some(run) = self.active_variation_runs.get(base_work_item_id)
        {
            return Some(run);
        }
        self.active_remote_jobs
            .iter()
            .rev()
            .filter(|j| active_root.is_none_or(|r| j.project_root.as_path() == r))
            .filter_map(|j| j.variation_runs.get(base_work_item_id))
            .next()
    }

    /// Resolves the canonical source project `WorkItem::id` for a `QueuedJobItemSummary`.
    pub(crate) fn source_work_item_id_for_queue_item<'a>(
        &'a self,
        item: &'a network::QueuedJobItemSummary,
    ) -> Option<&'a str> {
        if let Some(src) = item.source_work_item_id.as_deref() {
            return Some(src);
        }
        if let Some(src) = self.active_queue_source_map.get(&item.item_id) {
            return Some(src.as_str());
        }
        if !item.item_id.contains("::dep::") {
            return Some(item.item_id.as_str());
        }
        None
    }

    /// Collects all active-job `QueuedJobItemSummary` rows belonging to the active project.
    pub(crate) fn active_project_queue_items(&self) -> Vec<&network::QueuedJobItemSummary> {
        let Some(handle) = self.active_project.as_ref() else {
            return Vec::new();
        };
        let active_root = handle.root.as_path();
        let active_name = handle.project.name.as_str();
        let mut out = Vec::new();

        for job in &self.remote_queue {
            if !job.phase.is_active() {
                continue;
            }
            let belongs = if let Some(rj) = self
                .active_remote_jobs
                .iter()
                .find(|r| r.runner_id == job.job_id)
            {
                rj.project_root.as_path() == active_root
            } else {
                job.project_name == active_name
            };
            if belongs {
                out.extend(job.items.iter());
            }
        }

        for job in &self.coordinator_queue {
            if !job.phase.is_active() || job.owner.is_remote() {
                continue;
            }
            let belongs = if self.active_local_job_id.as_deref() == Some(job.job_id.as_str()) {
                self.active_local_project_root.as_deref() == Some(active_root)
            } else {
                job.project_name == active_name
            };
            if belongs {
                out.extend(job.items.iter());
            }
        }

        out
    }

    /// Computes an accurate, per-work-item status badge for the `WORK ITEMS` tree by
    /// aggregating every snapshot/variation of `work_item_id` across active jobs for the
    /// active project (with graceful fallback to `work_item_states` once finished).
    pub(crate) fn work_item_live_badge(&self, work_item_id: &str) -> Option<WorkItemLiveBadge> {
        let matching: Vec<&network::QueuedJobItemSummary> = self
            .active_project_queue_items()
            .into_iter()
            .filter(|it| self.source_work_item_id_for_queue_item(it) == Some(work_item_id))
            .collect();

        if !matching.is_empty() {
            let total = matching.len();
            let all_variations = matching.iter().all(|it| it.is_variation);
            let mut running: Option<(u32, u32, &str)> = None;
            let mut queued = 0usize;
            let mut completed = 0usize;
            let mut skipped = 0usize;
            let mut failed = 0usize;
            let mut cancelled = 0usize;

            for it in &matching {
                match &it.state {
                    WorkItemRunState::Running {
                        step,
                        total: st_total,
                        message,
                    } => {
                        if running.is_none() {
                            running = Some((*step, *st_total, message.as_str()));
                        } else {
                            queued += 1;
                        }
                    }
                    WorkItemRunState::Queued | WorkItemRunState::Idle => queued += 1,
                    WorkItemRunState::Completed => completed += 1,
                    WorkItemRunState::Skipped => skipped += 1,
                    WorkItemRunState::Failed { .. } => failed += 1,
                    WorkItemRunState::Cancelled => cancelled += 1,
                }
            }
            let done = completed + skipped;
            let finished = done + failed + cancelled;

            if let Some((step, st_total, msg)) = running {
                let cur = (finished + 1).min(total);
                let label = if total == 1 {
                    if st_total > 0 {
                        format!("{step}/{st_total}")
                    } else {
                        "running".to_owned()
                    }
                } else if all_variations {
                    if st_total > 0 {
                        format!("var {cur}/{total} · {step}/{st_total}")
                    } else {
                        format!("var {cur}/{total}")
                    }
                } else if st_total > 0 {
                    format!("run {cur}/{total} · {step}/{st_total}")
                } else {
                    format!("run {cur}/{total}")
                };
                let step_info = if st_total > 0 {
                    format!(" ({step}/{st_total})")
                } else {
                    String::new()
                };
                let tooltip = if total == 1 {
                    format!("Running: {msg}{step_info}")
                } else {
                    let mut parts = vec![format!("Running {cur}/{total}: {msg}{step_info}")];
                    if done > 0 {
                        parts.push(format!("{done} done"));
                    }
                    if queued > 0 {
                        parts.push(format!("{queued} queued"));
                    }
                    if failed > 0 {
                        parts.push(format!("{failed} failed"));
                    }
                    if cancelled > 0 {
                        parts.push(format!("{cancelled} cancelled"));
                    }
                    parts.join(" · ")
                };
                return Some(WorkItemLiveBadge {
                    label,
                    tooltip,
                    tone: WorkItemBadgeTone::Active,
                    report_key: None,
                });
            }

            if queued > 0 {
                let mut parts = Vec::new();
                if done > 0 {
                    parts.push(format!("{done} done"));
                }
                parts.push(format!("{queued} queued"));
                if failed > 0 {
                    parts.push(format!("{failed} failed"));
                }
                if cancelled > 0 {
                    parts.push(format!("{cancelled} cancelled"));
                }
                let tooltip = format!("{total} in active queue: {}", parts.join(" · "));
                if total == 1 {
                    return Some(WorkItemLiveBadge {
                        label: "queued".to_owned(),
                        tooltip: "Waiting in active queue".to_owned(),
                        tone: WorkItemBadgeTone::Muted,
                        report_key: None,
                    });
                }
                if finished == 0 {
                    let label = if all_variations {
                        format!("var 0/{total}")
                    } else {
                        format!("queued ({total})")
                    };
                    return Some(WorkItemLiveBadge {
                        label,
                        tooltip,
                        tone: WorkItemBadgeTone::Muted,
                        report_key: None,
                    });
                }
                if failed > 0 {
                    return Some(WorkItemLiveBadge {
                        label: format!("{done}/{total} · {failed} err"),
                        tooltip: format!("{tooltip} — click to view failure report"),
                        tone: WorkItemBadgeTone::Warning,
                        report_key: self.report_key_for_work_item(work_item_id),
                    });
                }
                return Some(WorkItemLiveBadge {
                    label: format!("{done}/{total} queued"),
                    tooltip,
                    tone: WorkItemBadgeTone::Muted,
                    report_key: None,
                });
            }

            // All items of this work item in active job(s) are terminal.
            if failed > 0 {
                let label = if total == 1 {
                    "failed".to_owned()
                } else {
                    format!("{failed}/{total} failed")
                };
                let tooltip = if total == 1 {
                    "Failed — click to open the full error report & logs in the Preview panel"
                        .to_owned()
                } else {
                    format!(
                        "{failed} of {total} failed ({done} done) — click to open the error report"
                    )
                };
                return Some(WorkItemLiveBadge {
                    label,
                    tooltip,
                    tone: WorkItemBadgeTone::Danger,
                    report_key: self.report_key_for_work_item(work_item_id),
                });
            }
            if done > 0 {
                if cancelled > 0 {
                    return Some(WorkItemLiveBadge {
                        label: format!("{done}/{total} done"),
                        tooltip: format!("{done} of {total} completed ({cancelled} cancelled)"),
                        tone: WorkItemBadgeTone::Warning,
                        report_key: None,
                    });
                }
                if completed == 0 && skipped == total {
                    return Some(WorkItemLiveBadge {
                        label: if total == 1 {
                            "skipped".to_owned()
                        } else {
                            format!("{skipped}/{total} skipped")
                        },
                        tooltip: "Skipped (unchanged output already on disk)".to_owned(),
                        tone: WorkItemBadgeTone::Muted,
                        report_key: None,
                    });
                }
                return Some(WorkItemLiveBadge {
                    label: if total == 1 {
                        "done".to_owned()
                    } else {
                        format!("{done}/{total} done")
                    },
                    tooltip: if total == 1 {
                        "Completed".to_owned()
                    } else {
                        format!("All {done}/{total} completed")
                    },
                    tone: WorkItemBadgeTone::Success,
                    report_key: None,
                });
            }
            if cancelled > 0 {
                return Some(WorkItemLiveBadge {
                    label: "cancelled".to_owned(),
                    tooltip: "Cancelled".to_owned(),
                    tone: WorkItemBadgeTone::Warning,
                    report_key: None,
                });
            }
        }

        // Fallback when no active job items match (completed run, or unit test / scene state).
        let run_state = self.work_item_states.get(work_item_id)?;
        let label = if let Some(var_run) = self.active_variation_run_for_base(work_item_id) {
            match run_state {
                WorkItemRunState::Running { step, total, .. } => {
                    let v = var_run
                        .current_variation
                        .unwrap_or((var_run.completed + 1).min(var_run.total));
                    if *total > 0 {
                        format!("var {v}/{} · {step}/{total}", var_run.total)
                    } else {
                        format!("var {v}/{}", var_run.total)
                    }
                }
                WorkItemRunState::Queued => format!("var 0/{}", var_run.total),
                _ => run_state.short_label(),
            }
        } else {
            run_state.short_label()
        };
        if label.is_empty() {
            return None;
        }
        let (tone, tooltip, report_key) = match run_state {
            WorkItemRunState::Completed => {
                (WorkItemBadgeTone::Success, "Completed".to_owned(), None)
            }
            WorkItemRunState::Skipped => (
                WorkItemBadgeTone::Muted,
                "Skipped (unchanged output already on disk)".to_owned(),
                None,
            ),
            WorkItemRunState::Failed { message } => (
                WorkItemBadgeTone::Danger,
                if message.is_empty() {
                    "Failed — click to open the full error report & logs in the Preview panel"
                        .to_owned()
                } else {
                    format!("Failed: {message} — click to open the full error report")
                },
                self.report_key_for_work_item(work_item_id),
            ),
            WorkItemRunState::Running {
                step,
                total,
                message,
            } => (
                WorkItemBadgeTone::Active,
                if *total > 0 {
                    format!("Running: {message} ({step}/{total})")
                } else {
                    format!("Running: {message}")
                },
                None,
            ),
            WorkItemRunState::Queued => (
                WorkItemBadgeTone::Muted,
                "Waiting in queue".to_owned(),
                None,
            ),
            WorkItemRunState::Cancelled => {
                (WorkItemBadgeTone::Warning, "Cancelled".to_owned(), None)
            }
            WorkItemRunState::Idle => return None,
        };
        Some(WorkItemLiveBadge {
            label,
            tooltip,
            tone,
            report_key,
        })
    }

    /// Recomputes `work_item_states[source_id]` from all currently active jobs for the active
    /// project using strict priority: `Running` > `Queued` > `Failed` > `Completed`/`Skipped` > `Cancelled`.
    /// Returns `true` if `source_id` still has at least one item in an active job.
    pub(crate) fn sync_work_item_state_from_active_jobs(&mut self, source_id: &str) -> bool {
        let mut best: Option<WorkItemRunState> = None;
        let rank = |st: &WorkItemRunState| -> u8 {
            match st {
                WorkItemRunState::Running { .. } => 6,
                WorkItemRunState::Queued => 5,
                WorkItemRunState::Failed { .. } => 4,
                WorkItemRunState::Completed => 3,
                WorkItemRunState::Skipped => 2,
                WorkItemRunState::Cancelled => 1,
                WorkItemRunState::Idle => 0,
            }
        };
        let mut found_any = false;
        for it in self.active_project_queue_items() {
            if self.source_work_item_id_for_queue_item(it) == Some(source_id) {
                found_any = true;
                let replace = best.as_ref().is_none_or(|cur| rank(&it.state) > rank(cur));
                if replace {
                    best = Some(it.state.clone());
                }
            }
        }
        if let Some(st) = best
            && self
                .active_project
                .as_ref()
                .is_some_and(|h| h.project.work_items.iter().any(|w| w.id == source_id))
        {
            self.work_item_states.insert(source_id.to_owned(), st);
        }
        found_any
    }

    pub(crate) fn collect_inflight_provenance_blobs_for(
        &self,
        project_root: &Path,
    ) -> std::collections::HashSet<String> {
        let mut live = std::collections::HashSet::new();
        fn collect_queued(snap: &QueuedWorkItem, live: &mut std::collections::HashSet<String>) {
            for wi in std::iter::once(&snap.item).chain(snap.upstream_snapshots.iter()) {
                if let Some(pf) = &wi.prompt_file
                    && project::is_preserved_input_path(pf)
                {
                    live.insert(pf.clone());
                }
                for inp in wi.inputs.iter().chain(wi.audio.inputs.iter()) {
                    if let crate::project::WorkInput::AssetFile { path, .. } = inp
                        && project::is_preserved_input_path(path)
                    {
                        live.insert(path.clone());
                    }
                }
            }
        }
        let mut project_step_ids: BTreeSet<&str> = BTreeSet::new();
        let is_local_owner = self.active_local_project_root.as_deref() == Some(project_root);
        if is_local_owner {
            for step in &self.active_local_steps {
                project_step_ids.insert(step.item.id.as_str());
            }
            live.extend(project::collect_provenance_blobs_from_steps(
                &self.active_local_steps,
            ));
        }
        for rj in &self.active_remote_jobs {
            if rj.project_root.as_path() == project_root {
                for sid in &rj.step_ids {
                    project_step_ids.insert(sid.as_str());
                }
                live.extend(project::collect_provenance_blobs_from_steps(&rj.steps));
            }
        }
        let is_active = self
            .active_project
            .as_ref()
            .is_some_and(|h| h.root.as_path() == project_root);
        for (k, snap) in &self.active_queue_snapshots {
            if project_step_ids.contains(k.as_str())
                || (is_active && project_step_ids.is_empty() && self.queue_running)
            {
                collect_queued(snap, &mut live);
            }
        }
        if is_active {
            for snap in self.failed_queue_snapshots.values() {
                collect_queued(snap, &mut live);
            }
            if let Some(pf) = &self.preflight_modal {
                match &pf.target {
                    PreflightRunTarget::PendingQueue(items)
                    | PreflightRunTarget::RetrySnapshots(items) => {
                        for snap in items {
                            collect_queued(snap, &mut live);
                        }
                    }
                    PreflightRunTarget::WorkItemIds(_) => {}
                }
            }
        }
        live
    }

    /// Re-hydrates `work_item_states` (and step->source mappings) when switching back to a
    /// project that already has active in-flight local or remote queue jobs running.
    pub(crate) fn restore_inflight_work_item_states_for_active_project(&mut self) {
        let Some(handle) = self.active_project.as_ref() else {
            return;
        };
        let active_root = handle.root.clone();
        let live_ids: BTreeSet<String> = handle
            .project
            .work_items
            .iter()
            .map(|w| w.id.clone())
            .collect();

        // 1. Restore states from any active remote LAN runners belonging to this project.
        for rj in &self.active_remote_jobs {
            if rj.project_root != active_root {
                continue;
            }
            let summary_opt = self.remote_queue.iter().find(|q| q.job_id == rj.runner_id);
            for step in &rj.steps {
                let source_id = self
                    .active_queue_source_map
                    .get(&step.item.id)
                    .cloned()
                    .or_else(|| step.source_work_item_id.clone())
                    .or_else(|| step.variation_of.clone())
                    .unwrap_or_else(|| step.item.id.clone());
                self.active_queue_source_map
                    .entry(step.item.id.clone())
                    .or_insert_with(|| source_id.clone());
                self.active_queue_snapshots
                    .entry(step.item.id.clone())
                    .or_insert_with(|| QueuedWorkItem {
                        id: step.item.id.clone(),
                        source_work_item_id: source_id.clone(),
                        item: step.item.clone(),
                        upstream_snapshots: Vec::new(),
                        linked_queue_deps: BTreeMap::new(),
                        variation_of: step.variation_of.clone(),
                        variation_batch_id: None,
                        variation_index: None,
                        character_shot_id: step.character_shot_id.clone(),
                    });
                if let Some(shot_id) = &step.character_shot_id {
                    self.active_character_shot_map
                        .entry(step.item.id.clone())
                        .or_insert_with(|| ActiveCharacterShot {
                            char_work_item_id: source_id.clone(),
                            shot_id: shot_id.clone(),
                            seed: step.item.tuning.seed,
                        });
                }
                if !live_ids.contains(&source_id) {
                    continue;
                }
                let restored_state = summary_opt
                    .and_then(|q| q.items.iter().find(|it| it.item_id == step.item.id))
                    .map(|it| it.state.clone())
                    .unwrap_or_else(|| {
                        if rj.completed_step_ids.contains(&step.item.id) {
                            WorkItemRunState::Completed
                        } else {
                            WorkItemRunState::Queued
                        }
                    });
                let rank = |st: &WorkItemRunState| -> u8 {
                    match st {
                        WorkItemRunState::Running { .. } => 6,
                        WorkItemRunState::Queued => 5,
                        WorkItemRunState::Failed { .. } => 4,
                        WorkItemRunState::Completed => 3,
                        WorkItemRunState::Skipped => 2,
                        WorkItemRunState::Cancelled => 1,
                        WorkItemRunState::Idle => 0,
                    }
                };
                let overwrite = self
                    .work_item_states
                    .get(&source_id)
                    .is_none_or(|cur| rank(&restored_state) > rank(cur));
                if overwrite && !matches!(restored_state, WorkItemRunState::Idle) {
                    self.work_item_states.insert(source_id, restored_state);
                }
            }
        }

        // 2. Restore states from the active local coordinator job if it belongs to this project.
        if self.active_local_project_root.as_deref() == Some(active_root.as_path())
            && let Some(local_job_id) = self.active_local_job_id.as_deref()
        {
            let summary_opt = self
                .coordinator_queue
                .iter()
                .find(|q| q.job_id == local_job_id);
            for step in &self.active_local_steps {
                let source_id = self
                    .active_queue_source_map
                    .get(&step.item.id)
                    .cloned()
                    .or_else(|| step.source_work_item_id.clone())
                    .or_else(|| step.variation_of.clone())
                    .unwrap_or_else(|| step.item.id.clone());
                self.active_queue_source_map
                    .entry(step.item.id.clone())
                    .or_insert_with(|| source_id.clone());
                if !live_ids.contains(&source_id) {
                    continue;
                }
                let restored_state = summary_opt
                    .and_then(|q| q.items.iter().find(|it| it.item_id == step.item.id))
                    .map(|it| it.state.clone())
                    .unwrap_or(WorkItemRunState::Queued);
                let rank = |st: &WorkItemRunState| -> u8 {
                    match st {
                        WorkItemRunState::Running { .. } => 6,
                        WorkItemRunState::Queued => 5,
                        WorkItemRunState::Failed { .. } => 4,
                        WorkItemRunState::Completed => 3,
                        WorkItemRunState::Skipped => 2,
                        WorkItemRunState::Cancelled => 1,
                        WorkItemRunState::Idle => 0,
                    }
                };
                let overwrite = self
                    .work_item_states
                    .get(&source_id)
                    .is_none_or(|cur| rank(&restored_state) > rank(cur));
                if overwrite && !matches!(restored_state, WorkItemRunState::Idle) {
                    self.work_item_states.insert(source_id, restored_state);
                }
            }
        }
    }

    pub(crate) fn spawn_run_work_items(&mut self, target_ids: Vec<String>) {
        self.spawn_run_target(PreflightRunTarget::WorkItemIds(target_ids));
    }

    fn spawn_run_target(&mut self, target: PreflightRunTarget) {
        let allow_remote_pipeline = self.can_submit_remote_batch()
            && matches!(
                target,
                PreflightRunTarget::PendingQueue(_) | PreflightRunTarget::RetrySnapshots(_)
            );
        if !allow_remote_pipeline && self.is_gpu_busy() {
            self.status_text = "Another GPU task is already running".to_owned();
            return;
        }
        let Some(handle) = self.active_project.as_ref() else {
            self.status_text = "Open a project with work items first".to_owned();
            return;
        };

        let mut steps = match &target {
            PreflightRunTarget::PendingQueue(items) | PreflightRunTarget::RetrySnapshots(items) => {
                match queue::plan_queued_items_with_history(
                    items,
                    &handle.project.output_history,
                    &self.completed_queue_outputs,
                ) {
                    Ok(s) => s,
                    Err(err) => {
                        self.status_text = format!("Queue error: {err}");
                        return;
                    }
                }
            }
            PreflightRunTarget::WorkItemIds(ids) => match queue::plan_execution_with_history(
                &handle.project.work_items,
                &handle.project.output_history,
                ids,
                true,
            ) {
                Ok(s) => s,
                Err(err) => {
                    self.status_text = format!("Queue error: {err}");
                    return;
                }
            },
        };
        queue::annotate_unchanged_steps(
            &handle.root,
            &handle.project.output_history,
            &handle.project.system,
            &mut steps,
        );

        let mut warnings = Vec::new();
        let mut missing_deps = false;
        for step in &steps {
            if !step.item.has_model_selected() {
                warnings.push(PreflightWarning {
                    severity: WarningSeverity::Critical,
                    scope: step.item.name.clone(),
                    title: "No model selected".to_owned(),
                    suggestion: "Choose a cached model from the Model dropdown at the top of this work item before running.".to_owned(),
                });
            }
            if step.item.kind == crate::project::WorkItemKind::VideoGenerate
                && step.item.audio.enabled
                && !step.item.audio.has_model_selected()
            {
                warnings.push(PreflightWarning {
                    severity: WarningSeverity::Critical,
                    scope: format!("{} (Audio)", step.item.name),
                    title: "Audio is enabled but no audio model is selected".to_owned(),
                    suggestion: "Choose a cached audio model from the Audio Model dropdown (or disable Audio on this video work item).".to_owned(),
                });
            }
        }
        let uses_rife_morph = steps.iter().any(|s| {
            matches!(
                s.item.adapter,
                ModelAdapter::VideoConcat | ModelAdapter::VideoPostProcess
            ) && s
                .item
                .tuning
                .concat
                .uses_rife_morph(s.resolved_inputs.len())
        });
        let has_real_gpu_work = steps.iter().any(|s| {
            if s.item.adapter == ModelAdapter::VideoPostProcess {
                s.item.tuning.post_process.needs_gpu()
            } else {
                !matches!(
                    s.item.adapter,
                    ModelAdapter::Mock | ModelAdapter::VideoConcat
                )
            }
        });
        let has_video_work = steps.iter().any(|s| {
            matches!(
                s.item.adapter,
                ModelAdapter::Wan22
                    | ModelAdapter::MiniMaxH3
                    | ModelAdapter::LtxVideo
                    | ModelAdapter::HunyuanVideo
                    | ModelAdapter::CogVideoX
                    | ModelAdapter::VideoConcat
                    | ModelAdapter::VideoPostProcess
            )
        });
        let needs_spandrel = steps.iter().any(|s| {
            s.item.adapter == ModelAdapter::VideoPostProcess
                && s.item.tuning.post_process.needs_spandrel()
        });
        let needs_diffusion_pkg = steps.iter().any(|s| {
            if s.item.adapter == ModelAdapter::VideoPostProcess {
                s.item.tuning.post_process.needs_diffusion_vsr()
            } else {
                !matches!(
                    s.item.adapter,
                    ModelAdapter::Mock | ModelAdapter::VideoConcat
                )
            }
        });
        let has_real_audio_work = steps.iter().any(|s| {
            (s.item.kind == crate::project::WorkItemKind::AudioGenerate
                && s.item.adapter != ModelAdapter::Mock)
                || (s.item.kind == crate::project::WorkItemKind::VideoGenerate
                    && s.item.audio.enabled
                    && s.item.audio.effective_adapter() != ModelAdapter::Mock)
        });
        let needs_mmaudio = steps.iter().any(|s| {
            (s.item.kind == crate::project::WorkItemKind::AudioGenerate
                && s.item.adapter == ModelAdapter::MmAudio)
                || (s.item.kind == crate::project::WorkItemKind::VideoGenerate
                    && s.item.audio.enabled
                    && s.item.audio.effective_adapter() == ModelAdapter::MmAudio)
        });
        let needs_hunyuan_foley = steps.iter().any(|s| {
            (s.item.kind == crate::project::WorkItemKind::AudioGenerate
                && s.item.adapter == ModelAdapter::HunyuanFoley)
                || (s.item.kind == crate::project::WorkItemKind::VideoGenerate
                    && s.item.audio.enabled
                    && s.item.audio.effective_adapter() == ModelAdapter::HunyuanFoley)
        });
        let needs_tangoflux = steps.iter().any(|s| {
            (s.item.kind == crate::project::WorkItemKind::AudioGenerate
                && s.item.adapter == ModelAdapter::TangoFlux)
                || (s.item.kind == crate::project::WorkItemKind::VideoGenerate
                    && s.item.audio.enabled
                    && s.item.audio.effective_adapter() == ModelAdapter::TangoFlux)
        });
        let needs_opencv = steps.iter().any(|s| {
            s.item.adapter == ModelAdapter::Ideogram46
                || (s.item.adapter == ModelAdapter::VideoPostProcess
                    && s.item.tuning.post_process.needs_opencv())
        });
        let needs_wan_ftfy = steps.iter().any(|s| s.item.adapter == ModelAdapter::Wan22);
        let needs_bnb = has_real_gpu_work
            && handle.project.system.quantization == crate::project::QuantizationMode::BnbNf4;
        let needs_gguf_pkg = steps.iter().any(|s| {
            !matches!(
                s.item.adapter,
                ModelAdapter::Mock | ModelAdapter::VideoConcat | ModelAdapter::VideoPostProcess
            ) && (s.item.model_id.to_ascii_lowercase().contains("gguf")
                || handle.project.system.quantization == crate::project::QuantizationMode::Gguf)
        });
        let needs_llama_server = (handle.project.system.local_llm.enabled
            && steps.iter().any(|s| {
                s.item.expand_prompt
                    || (s.item.kind == crate::project::WorkItemKind::VideoGenerate
                        && s.item.audio.enabled
                        && s.item.audio.expand_prompt)
            }))
            || (handle.project.system.vision_llm.enabled
                && steps.iter().any(|s| {
                    !s.resolved_inputs.is_empty()
                        && !s.item.is_video_post_process()
                        && (s.item.kind != crate::project::WorkItemKind::LoraTrain
                            || s.item.tuning.lora_train.auto_caption_with_vision)
                        && !matches!(
                            s.item.kind,
                            crate::project::WorkItemKind::VideoConcat
                                | crate::project::WorkItemKind::AudioGenerate
                        )
                }));

        let targeting_remote = handle.project.system.execution_server_id.is_some();
        let remote_connected = self.connected_remote_info().is_some();

        if targeting_remote && !remote_connected {
            let srv_label = self
                .selected_remote_server()
                .map(|(s, _)| s.display_name())
                .unwrap_or_else(|| "selected LAN server".to_owned());
            warnings.push(PreflightWarning {
                severity: WarningSeverity::Critical,
                scope: "Remote Server".to_owned(),
                title: format!("Server `{srv_label}` is currently offline or unreachable"),
                suggestion: "Open Settings -> Client / Server Networking to refresh or reconnect the server, or switch Execution Target back to Local Machine in System Config.".to_owned(),
            });
        } else {
            let eff_deps = self.effective_deps();
            let target_noun = if let Some((srv, _)) = self.connected_remote_info() {
                format!("remote server `{}`", srv.display_name())
            } else {
                ".venv".to_owned()
            };

            if eff_deps.checked && has_real_gpu_work && !eff_deps.is_installed("torch") {
                missing_deps = !targeting_remote;
                warnings.push(PreflightWarning {
                    severity: WarningSeverity::Critical,
                    scope: "Dependencies".to_owned(),
                    title: format!("PyTorch (torch) is not installed on {target_noun}"),
                    suggestion: if targeting_remote {
                        "Install PyTorch/diffusers on the remote server machine (Settings -> Dependencies on the server).".to_owned()
                    } else {
                        "Click 'Install Deps' below (or Settings -> Dependencies -> Install Required Dependencies) to create .venv with PyTorch and diffusers.".to_owned()
                    },
                });
            } else if eff_deps.checked && needs_diffusion_pkg && !eff_deps.is_installed("diffusers")
            {
                missing_deps = !targeting_remote;
                warnings.push(PreflightWarning {
                    severity: WarningSeverity::Critical,
                    scope: "Dependencies".to_owned(),
                    title: format!("Hugging Face diffusers is not installed on {target_noun}"),
                    suggestion: if targeting_remote {
                        "Install diffusers on the remote server machine (Settings -> Dependencies on the server).".to_owned()
                    } else {
                        "Click 'Install Deps' below to install diffusers, transformers, and accelerate.".to_owned()
                    },
                });
            }
            if eff_deps.checked && needs_spandrel && !eff_deps.is_installed("spandrel") {
                missing_deps = !targeting_remote;
                warnings.push(PreflightWarning {
                    severity: WarningSeverity::Critical,
                    scope: "Dependencies".to_owned(),
                    title: format!(
                        "Spandrel (`spandrel`, required for neural video upscaling & face restoration) is not installed on {target_noun}"
                    ),
                    suggestion: if targeting_remote {
                        "Install `spandrel` and `spandrel-extra-arches` on the remote server (Settings -> Runtime Dependencies).".to_owned()
                    } else {
                        "Click 'Install Missing Deps' below (or Settings -> Runtime Dependencies) to install `spandrel` and `spandrel-extra-arches`.".to_owned()
                    },
                });
            }
            if eff_deps.checked && uses_rife_morph && !eff_deps.is_installed("torch") {
                missing_deps = !targeting_remote;
                warnings.push(PreflightWarning {
                    severity: WarningSeverity::Warning,
                    scope: "RIFE Morph".to_owned(),
                    title: format!(
                        "RIFE Optical-Flow Morph requires PyTorch (torch), which is not installed on {target_noun}"
                    ),
                    suggestion: "Install PyTorch via Settings -> Runtime Dependencies, or proceed anyway to fall back cleanly to Crossfade.".to_owned(),
                });
            }
            if eff_deps.checked
                && (has_video_work || has_real_audio_work)
                && !eff_deps.is_installed("ffmpeg")
            {
                missing_deps = !targeting_remote;
                warnings.push(PreflightWarning {
                    severity: WarningSeverity::Warning,
                    scope: "Dependencies".to_owned(),
                    title: format!("FFmpeg / imageio-ffmpeg is not installed on {target_noun}"),
                    suggestion: if targeting_remote {
                        "Install ffmpeg or imageio-ffmpeg on the remote server machine.".to_owned()
                    } else {
                        "Video export, audio muxing, and concatenation need ffmpeg or imageio-ffmpeg. Click 'Install Deps' to install it.".to_owned()
                    },
                });
            }
            if eff_deps.checked && has_real_audio_work && !eff_deps.is_installed("audio_io") {
                missing_deps = !targeting_remote;
                warnings.push(PreflightWarning {
                    severity: WarningSeverity::Warning,
                    scope: "Dependencies".to_owned(),
                    title: format!("Audio I/O packages (soundfile/scipy) are not installed on {target_noun}"),
                    suggestion: if targeting_remote {
                        "Install soundfile, scipy, and torchsde on the remote server machine.".to_owned()
                    } else {
                        "Audio generation models require soundfile & scipy (and torchsde for Stable Audio). Click 'Install Missing Deps' to install them.".to_owned()
                    },
                });
            }
            if eff_deps.checked && needs_mmaudio && !eff_deps.is_installed("mmaudio") {
                missing_deps = !targeting_remote;
                warnings.push(PreflightWarning {
                    severity: WarningSeverity::Critical,
                    scope: "Dependencies".to_owned(),
                    title: format!("MMAudio package is not installed on {target_noun}"),
                    suggestion: if targeting_remote {
                        "Install MMAudio on the remote server (Settings -> Runtime Dependencies).".to_owned()
                    } else {
                        "Click 'Install Missing Deps' below (or Settings -> Runtime Dependencies) to install `mmaudio`.".to_owned()
                    },
                });
            }
            if eff_deps.checked && needs_hunyuan_foley && !eff_deps.is_installed("hunyuan_foley") {
                missing_deps = !targeting_remote;
                warnings.push(PreflightWarning {
                    severity: WarningSeverity::Critical,
                    scope: "Dependencies".to_owned(),
                    title: format!("HunyuanVideo-Foley package is not installed on {target_noun}"),
                    suggestion: if targeting_remote {
                        "Install HunyuanVideo-Foley on the remote server (Settings -> Runtime Dependencies).".to_owned()
                    } else {
                        "Click 'Install Missing Deps' below (or Settings -> Runtime Dependencies) to install `hunyuanvideo_foley`.".to_owned()
                    },
                });
            }
            if eff_deps.checked && needs_tangoflux && !eff_deps.is_installed("tangoflux") {
                missing_deps = !targeting_remote;
                warnings.push(PreflightWarning {
                    severity: WarningSeverity::Critical,
                    scope: "Dependencies".to_owned(),
                    title: format!("TangoFlux package is not installed on {target_noun}"),
                    suggestion: if targeting_remote {
                        "Install TangoFlux on the remote server (Settings -> Runtime Dependencies).".to_owned()
                    } else {
                        "Click 'Install Missing Deps' below (or Settings -> Runtime Dependencies) to install `tangoflux`.".to_owned()
                    },
                });
            }
            if eff_deps.checked && needs_opencv && !eff_deps.is_installed("opencv") {
                missing_deps = !targeting_remote;
                warnings.push(PreflightWarning {
                    severity: WarningSeverity::Warning,
                    scope: "Dependencies".to_owned(),
                    title: format!("OpenCV (`opencv-python`, required by Ideogram 4.6 and Video Post-Processing) is not installed on {target_noun}"),
                    suggestion: "Install `opencv-python` via Settings -> Runtime Dependencies.".to_owned(),
                });
            }
            if eff_deps.checked && needs_bnb && !eff_deps.is_installed("bitsandbytes") {
                missing_deps = !targeting_remote;
                warnings.push(PreflightWarning {
                    severity: WarningSeverity::Warning,
                    scope: "Dependencies".to_owned(),
                    title: format!("bitsandbytes (4-bit NF4) is not installed on {target_noun}"),
                    suggestion: "Install bitsandbytes in Settings -> Runtime Dependencies, or switch Quantization to None in System Config.".to_owned(),
                });
            }
            if eff_deps.checked && needs_gguf_pkg && !eff_deps.is_installed("gguf") {
                missing_deps = !targeting_remote;
                warnings.push(PreflightWarning {
                    severity: WarningSeverity::Warning,
                    scope: "Dependencies".to_owned(),
                    title: format!("Python `gguf` loader package is not installed on {target_noun}"),
                    suggestion: "Install `gguf` in Settings -> Runtime Dependencies to load GGUF diffusion checkpoints.".to_owned(),
                });
            }
            if eff_deps.checked && needs_wan_ftfy && !eff_deps.is_installed("ftfy") {
                missing_deps = !targeting_remote;
                warnings.push(PreflightWarning {
                    severity: WarningSeverity::Warning,
                    scope: "Dependencies".to_owned(),
                    title: format!("`ftfy` text cleaner (required by Wan 2.2) is not installed on {target_noun}"),
                    suggestion: "Install `ftfy` via Settings -> Runtime Dependencies before running Wan 2.2.".to_owned(),
                });
            }
            if eff_deps.checked && needs_llama_server && !eff_deps.is_installed("llama_server") {
                warnings.push(PreflightWarning {
                    severity: WarningSeverity::Warning,
                    scope: "Local LLM".to_owned(),
                    title: format!("`llama-server` was not detected on PATH on {target_noun}"),
                    suggestion: "Install llama.cpp (`llama-server`) or configure its path in System Config, or disable Local LLM / Vision LLM.".to_owned(),
                });
            }
            // Warn if local Vision LLM is active with a cached GGUF repo that is missing `*mmproj*.gguf`.
            if !targeting_remote
                && handle.project.system.vision_llm.enabled
                && !handle.project.system.vision_llm.model_id.trim().is_empty()
                && steps.iter().any(|s| {
                    !s.resolved_inputs.is_empty()
                        && !s.item.is_video_post_process()
                        && !matches!(
                            s.item.kind,
                            crate::project::WorkItemKind::VideoConcat
                                | crate::project::WorkItemKind::AudioGenerate
                        )
                })
            {
                let hub_dir = hf::cache::resolve_hf_hub_dir(self.config.hf_cache_dir.as_deref());
                let vision_id = handle.project.system.vision_llm.model_id.trim();
                let is_cached = self.hf_cached_models.iter().any(|m| m.repo_id == vision_id);
                if is_cached
                    && handle
                        .project
                        .system
                        .vision_llm
                        .mmproj_file
                        .as_deref()
                        .is_none_or(|s| s.trim().is_empty())
                    && crate::prompt_expand::vision::resolve_cached_mmproj_path(
                        &hub_dir, vision_id, None,
                    )
                    .is_none()
                {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Critical,
                        scope: "Vision LLM".to_owned(),
                        title: format!("Cached Vision LLM `{vision_id}` is missing an `mmproj` projector GGUF"),
                        suggestion: "Download a multimodal Vision-Language GGUF repo that includes `*mmproj*.gguf`, or disable Vision LLM in System Config.".to_owned(),
                    });
                }
            }
            // Warn if any queued model is marked incomplete in the HF cache.
            let eff_models = self.effective_cached_models();
            for step in &steps {
                if let Some(m) = eff_models
                    .iter()
                    .find(|m| m.repo_id == step.item.model_id && m.incomplete)
                {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: step.item.name.clone(),
                        title: format!("Cached model `{}` has incomplete download shards", m.repo_id),
                        suggestion: "Re-download or resume the model in the Hugging Face drawer before running to avoid missing-weight errors.".to_owned(),
                    });
                }
                if step.item.is_video_post_process() {
                    let pp = &step.item.tuning.post_process;
                    if let Some(lut) = pp.polish.lut_path.as_deref()
                        && !lut.trim().is_empty()
                        && !handle.root.join(lut).is_file()
                    {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: step.item.name.clone(),
                            title: format!("3D LUT file not found on disk: `{lut}`"),
                            suggestion: "Re-select or clear the 3D LUT (.cube) file in Post-Process Tuning -> Look & Color Polish.".to_owned(),
                        });
                    }
                    if pp.upscale.enabled
                        && pp.upscale.engine == crate::project::UpscaleEngine::CustomSpandrel
                        && let Some(repo) = pp.upscale.custom_model_repo.as_deref()
                        && crate::project::is_local_weight_file_path(repo)
                        && !handle.root.join(repo).is_file()
                    {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: step.item.name.clone(),
                            title: format!("Custom Spandrel weight file not found: `{repo}`"),
                            suggestion: "Place the .safetensors/.pth weight inside the project directory or pick a cached Hugging Face model in Spatial Upscaling.".to_owned(),
                        });
                    }
                }
            }

            if let Some(hw) = self.effective_hardware() {
                warnings.extend(hardware::evaluate_queue_compatibility(
                    hw,
                    &handle.project.system,
                    &steps,
                ));
            }
        }

        if !warnings.is_empty() {
            let eff_hw = self.effective_hardware().cloned();
            let completed_outputs = &self.completed_queue_outputs;
            let (auto_adjust_preview, post_adjust_critical) = self
                .active_project
                .as_ref()
                .zip(eff_hw.as_ref())
                .map(|(h, hw)| match &target {
                    PreflightRunTarget::PendingQueue(items)
                    | PreflightRunTarget::RetrySnapshots(items) => {
                        let mut sim_sys = h.project.system.clone();
                        let mut sim_items = items.clone();
                        let changes = hardware::auto_adjust_queued_items_for_preflight(
                            hw,
                            &mut sim_sys,
                            &mut sim_items,
                        );
                        let remaining_crit = if changes.is_empty() {
                            warnings
                                .iter()
                                .any(|w| w.severity == WarningSeverity::Critical)
                        } else {
                            let sim_steps = queue::plan_queued_items_with_history(
                                &sim_items,
                                &h.project.output_history,
                                completed_outputs,
                            )
                            .unwrap_or_default();
                            hardware::evaluate_queue_compatibility(hw, &sim_sys, &sim_steps)
                                .iter()
                                .any(|w| w.severity == WarningSeverity::Critical)
                        };
                        (changes, remaining_crit)
                    }
                    PreflightRunTarget::WorkItemIds(ids) => {
                        let mut preview_proj = h.project.clone();
                        let changes =
                            hardware::auto_adjust_project_for_preflight(hw, &mut preview_proj, ids);
                        let remaining_crit = if changes.is_empty() {
                            warnings
                                .iter()
                                .any(|w| w.severity == WarningSeverity::Critical)
                        } else {
                            let sim_steps = queue::plan_execution_with_history(
                                &preview_proj.work_items,
                                &preview_proj.output_history,
                                ids,
                                true,
                            )
                            .unwrap_or_default();
                            hardware::evaluate_queue_compatibility(
                                hw,
                                &preview_proj.system,
                                &sim_steps,
                            )
                            .iter()
                            .any(|w| w.severity == WarningSeverity::Critical)
                        };
                        (changes, remaining_crit)
                    }
                })
                .unwrap_or_else(|| {
                    (
                        Vec::new(),
                        warnings
                            .iter()
                            .any(|w| w.severity == WarningSeverity::Critical),
                    )
                });
            let non_hw_critical = warnings.iter().any(|w| {
                w.severity == WarningSeverity::Critical
                    && !w.title.contains("VRAM")
                    && !w.title.contains("RAM")
                    && !w.title.contains("divisible")
                    && !w.title.contains("multiple")
                    && !w.title.contains("grid")
                    && !w.title.contains("frames")
                    && !w.title.contains("FPS")
                    && !w.title.contains("fps")
                    && !w.title.contains("offload")
                    && !w.title.contains("Offload")
                    && !w.title.contains("VAE")
            });
            let has_unadjustable_critical = missing_deps
                || (targeting_remote && !remote_connected)
                || post_adjust_critical
                || (!auto_adjust_preview.is_empty() && non_hw_critical);
            self.preflight_modal = Some(PreflightPromptState {
                target,
                warnings,
                missing_deps,
                auto_adjust_preview,
                has_unadjustable_critical,
            });
            self.status_text = "Review hardware & dependency warnings before running".to_owned();
            return;
        }

        self.execute_run_target(target);
    }

    fn execute_run_target(&mut self, target: PreflightRunTarget) {
        match target {
            PreflightRunTarget::PendingQueue(items) => self.execute_queued_items(items, true),
            PreflightRunTarget::RetrySnapshots(items) => self.execute_queued_items(items, false),
            PreflightRunTarget::WorkItemIds(ids) => self.execute_planned_queue(ids),
        }
    }

    pub(crate) fn run_preflight_anyway(&mut self) {
        let Some(pf) = self.preflight_modal.take() else {
            return;
        };
        self.execute_run_target(pf.target);
    }

    pub(crate) fn auto_adjust_and_run_queue(&mut self) {
        let Some(pf) = self.preflight_modal.take() else {
            return;
        };
        let eff_hw = self.effective_hardware().cloned();
        let target = match pf.target {
            PreflightRunTarget::PendingQueue(mut items) => {
                if let (Some(hw), Some(handle)) = (eff_hw, self.active_project.as_mut()) {
                    let changes = hardware::auto_adjust_queued_items_for_preflight(
                        &hw,
                        &mut handle.project.system,
                        &mut items,
                    );
                    if !changes.is_empty() {
                        self.status_text = format!("Auto-adjusted: {}", changes.join("; "));
                        self.sync_json_editor_from_selection();
                        self.mark_project_dirty();
                        self.spawn_save_project();
                    }
                }
                PreflightRunTarget::PendingQueue(items)
            }
            PreflightRunTarget::RetrySnapshots(mut items) => {
                if let (Some(hw), Some(handle)) = (eff_hw, self.active_project.as_mut()) {
                    let changes = hardware::auto_adjust_queued_items_for_preflight(
                        &hw,
                        &mut handle.project.system,
                        &mut items,
                    );
                    if !changes.is_empty() {
                        self.status_text = format!("Auto-adjusted: {}", changes.join("; "));
                        self.sync_json_editor_from_selection();
                        self.mark_project_dirty();
                        self.spawn_save_project();
                    }
                }
                PreflightRunTarget::RetrySnapshots(items)
            }
            PreflightRunTarget::WorkItemIds(ids) => {
                if let (Some(hw), Some(handle)) = (eff_hw, self.active_project.as_mut()) {
                    let changes =
                        hardware::auto_adjust_project_for_preflight(&hw, &mut handle.project, &ids);
                    if !changes.is_empty() {
                        self.status_text = format!("Auto-adjusted: {}", changes.join("; "));
                        self.sync_json_editor_from_selection();
                        self.mark_project_dirty();
                        self.spawn_save_project();
                    }
                }
                PreflightRunTarget::WorkItemIds(ids)
            }
        };
        self.execute_run_target(target);
    }

    /// Mutates a work item in-place and immediately syncs & autosaves `project.json` (#2, #3, #4, #34).
    pub(crate) fn mutate_work_item_autosave(
        &mut self,
        item_id: &str,
        f: impl FnOnce(&mut WorkItem),
    ) {
        // Flush any in-progress Simple Tuning text edits (e.g. manual LoRA trigger word,
        // seed, dimensions) BEFORE mutating so `sync_simple_edits_from_selection` never clobbers them.
        if self.editor_config_mode == crate::workspace::ConfigEditMode::Simple
            && matches!(&self.tree_selection, TreeSelection::WorkItemConfig(id) if id == item_id)
        {
            let _ = self.flush_simple_edits_into_project(false);
        }
        if let Some(h) = self.active_project.as_mut()
            && let Some(wi) = h.project.work_items.iter_mut().find(|w| w.id == item_id)
        {
            f(wi);
            self.sync_simple_edits_from_selection_preserving();
            self.sync_json_editor_from_selection();
            self.mark_project_dirty();
            self.spawn_save_project();
        }
    }

    /// Attempts to apply the currently edited Simple Tuning text fields immediately on edit (#34).
    pub(crate) fn autosave_simple_tuning_from_edits(&mut self) {
        let TreeSelection::WorkItemConfig(id) = self.tree_selection.clone() else {
            return;
        };
        if let Some(h) = self.active_project.as_mut()
            && let Some(wi) = h.project.work_items.iter_mut().find(|w| w.id == id)
        {
            match self.simple_tuning.apply_to(wi) {
                Ok(()) => {
                    self.editor_error = None;
                    self.mark_project_dirty();
                    self.spawn_save_project();
                }
                Err(err) => {
                    self.editor_error = Some(err);
                }
            }
        }
    }

    /// Attempts to apply the currently edited Simple Audio Tuning text fields immediately on edit.
    pub(crate) fn autosave_simple_audio_tuning_from_edits(&mut self) {
        let TreeSelection::WorkItemAudioConfig(id) = self.tree_selection.clone() else {
            return;
        };
        if let Some(h) = self.active_project.as_mut()
            && let Some(wi) = h.project.work_items.iter_mut().find(|w| w.id == id)
        {
            match self.simple_audio_tuning.apply_to(&mut wi.audio) {
                Ok(()) => {
                    self.editor_error = None;
                    self.mark_project_dirty();
                    self.spawn_save_project();
                }
                Err(err) => {
                    self.editor_error = Some(err);
                }
            }
        }
    }

    pub(crate) fn execute_queued_items(
        &mut self,
        items: Vec<QueuedWorkItem>,
        drain_from_pending: bool,
    ) {
        self.preflight_modal = None;
        let allow_remote_pipeline = self.can_submit_remote_batch();
        if self.queue_running && !allow_remote_pipeline {
            self.status_text = "Queue is already running".to_owned();
            return;
        }
        let Some(handle) = self.active_project.clone() else {
            self.status_text = "Open a project with work items first".to_owned();
            return;
        };

        let mut steps = match queue::plan_queued_items_with_history(
            &items,
            &handle.project.output_history,
            &self.completed_queue_outputs,
        ) {
            Ok(s) => s,
            Err(err) => {
                self.status_text = format!("Queue error: {err}");
                return;
            }
        };
        queue::annotate_unchanged_steps(
            &handle.root,
            &handle.project.output_history,
            &handle.project.system,
            &mut steps,
        );

        let launched_ids: BTreeSet<String> = items.iter().map(|q| q.id.clone()).collect();
        for id in &launched_ids {
            self.deferred_lan_queue_ids.remove(id);
        }
        if drain_from_pending && let Some(active) = self.active_project.as_mut() {
            active
                .project
                .queued_items
                .retain(|q| !launched_ids.contains(&q.id));
            self.mark_project_dirty();
        }
        if self.project_dirty {
            self.spawn_save_project_inner(true);
        }

        // Preserve active mappings for any already-running pipelined LAN jobs.
        if !self.queue_running {
            self.active_queue_source_map.clear();
            self.active_queue_snapshots.clear();
            self.active_character_shot_map.clear();
        }
        for q in items {
            self.failed_queue_snapshots.remove(&q.id);
            self.work_item_reports.remove(&q.id);
            self.active_queue_snapshots.insert(q.id.clone(), q);
        }
        for step in &steps {
            let source_id = step
                .source_work_item_id
                .clone()
                .unwrap_or_else(|| step.item.id.clone());
            self.active_queue_source_map
                .insert(step.item.id.clone(), source_id.clone());
            if !matches!(
                self.work_item_states.get(&source_id),
                Some(WorkItemRunState::Running { .. })
            ) {
                self.work_item_states
                    .insert(source_id.clone(), WorkItemRunState::Queued);
            }
            self.work_item_reports.remove(&source_id);
        }

        let updated_handle = self.active_project.clone().unwrap_or(handle);
        let active_variations = Self::build_active_variation_runs_from_steps(&steps, None);
        self.execute_planned_steps(updated_handle, steps, active_variations);
    }

    pub(crate) fn execute_planned_queue(&mut self, target_ids: Vec<String>) {
        self.preflight_modal = None;
        if self.queue_running {
            self.status_text = "Queue is already running".to_owned();
            return;
        }
        if self.project_dirty {
            self.spawn_save_project_inner(true);
        }
        let Some(handle) = self.active_project.clone() else {
            self.status_text = "Open a project with work items first".to_owned();
            return;
        };

        let mut steps = match queue::plan_execution_with_history(
            &handle.project.work_items,
            &handle.project.output_history,
            &target_ids,
            true,
        ) {
            Ok(s) => s,
            Err(err) => {
                self.status_text = format!("Queue error: {err}");
                return;
            }
        };
        queue::annotate_unchanged_steps(
            &handle.root,
            &handle.project.output_history,
            &handle.project.system,
            &mut steps,
        );

        self.active_queue_source_map.clear();
        self.active_queue_snapshots.clear();
        self.active_character_shot_map.clear();
        for step in &steps {
            self.work_item_states
                .insert(step.item.id.clone(), WorkItemRunState::Queued);
            self.work_item_reports.remove(&step.item.id);
        }
        self.execute_planned_steps(handle, steps, BTreeMap::new());
    }

    fn execute_planned_steps(
        &mut self,
        handle: ProjectHandle,
        mut steps: Vec<PlannedStep>,
        active_variations: BTreeMap<String, ActiveVariationRun>,
    ) {
        for step in &steps {
            if let Some(shot_id) = &step.character_shot_id {
                let char_id = step
                    .source_work_item_id
                    .clone()
                    .or_else(|| step.variation_of.clone())
                    .unwrap_or_else(|| step.item.id.clone());
                self.active_character_shot_map.insert(
                    step.item.id.clone(),
                    ActiveCharacterShot {
                        char_work_item_id: char_id,
                        shot_id: shot_id.clone(),
                        seed: step.item.tuning.seed,
                    },
                );
            }
        }
        project::freeze_step_static_inputs_to_provenance(&handle.root, &mut steps);
        let variation_summary =
            if active_variations.len() == 1 && steps.iter().all(|s| s.variation_of.is_some()) {
                active_variations
                    .values()
                    .next()
                    .map(|v| (v.total, v.base_work_item_name.clone()))
            } else {
                None
            };

        let remote_target = self.selected_remote_server().map(|(srv, _)| srv.clone());
        let target_output_folder_id = handle
            .project
            .queue_output_folder_id
            .as_deref()
            .filter(|fid| handle.project.outputs_tree.folder(fid).is_some())
            .map(str::to_owned);

        if let Some(srv) = remote_target {
            let cancel = Arc::new(AtomicBool::new(false));
            self.remote_runner_seq += 1;
            let runner_id = format!("client-remote-{}", self.remote_runner_seq);
            let step_ids: BTreeSet<String> = steps.iter().map(|s| s.item.id.clone()).collect();
            self.active_remote_jobs.push(ActiveRemoteJob {
                runner_id: runner_id.clone(),
                server_job_id: None,
                project_root: handle.root.clone(),
                server_conn: Some((srv.host.clone(), srv.port, srv.auth_token.clone())),
                cancel: cancel.clone(),
                step_ids,
                completed_step_ids: BTreeSet::new(),
                steps: steps.clone(),
                variation_runs: active_variations,
                target_output_folder_id: target_output_folder_id.clone(),
            });
            self.queue_running = true;
            self.queue_cancel = Some(cancel.clone());
            self.active_local_job_id = None;
            let srv_name = srv.display_name();
            let mut summary_items = network::QueuedJobItemSummary::from_planned_steps(&steps);
            if let Some(first) = summary_items.first_mut() {
                first.state = WorkItemRunState::Running {
                    step: 0,
                    total: 0,
                    message: format!("Submitting to {srv_name}..."),
                };
            }
            self.remote_queue.push(network::QueuedJobSummary {
                job_id: runner_id.clone(),
                owner: network::JobOwner::Remote {
                    client_name: srv_name.clone(),
                    client_addr: srv.address(),
                },
                project_name: handle.project.name.clone(),
                phase: network::JobPhase::Running,
                total_items: steps.len(),
                completed_items: 0,
                failed_items: 0,
                active_item_name: steps.first().map(|s| s.item.name.clone()),
                active_message: format!("Submitting to {srv_name}..."),
                active_step: 0,
                active_total: 0,
                items: summary_items,
            });
            self.status_text = if let Some((count, base_name)) = variation_summary {
                format!("Offloading {count} variation(s) of {base_name} to server {srv_name}...")
            } else {
                format!(
                    "Offloading {} work item(s) to server {}...",
                    steps.len(),
                    srv_name
                )
            };

            let Some(waker) = self.waker.clone() else {
                return;
            };
            let tx = self.event_tx.clone();
            let event_root = handle.root.clone();
            let runner_id_ev = runner_id;
            let _ = rune::task::spawn("remote-queue-runner", move || {
                network::run_remote_queue_blocking(
                    &network::RemoteQueueRequest {
                        server_id: &srv.id,
                        host: &srv.host,
                        port: srv.port,
                        auth_token: srv.auth_token.as_deref(),
                        server_display_name: &srv_name,
                        project_root: &handle.root,
                        project_name: &handle.project.name,
                        system: &handle.project.system,
                        steps: &steps,
                        target_output_folder_id: target_output_folder_id.as_deref(),
                    },
                    &cancel,
                    |ev| {
                        let _ = tx.send(AppEvent::RemoteQueueEvent {
                            project_root: event_root.clone(),
                            runner_id: runner_id_ev.clone(),
                            event: ev,
                        });
                        waker();
                    },
                );
            });
            return;
        }

        // Local execution goes through the shared `JobCoordinator` so local and incoming
        // remote LAN client jobs never contend on the GPU and both appear in the Visual Queue.
        self.active_variation_runs = active_variations;
        self.active_local_project_root = Some(handle.root.clone());
        self.active_local_steps = steps.clone();
        self.active_local_output_folder_id = target_output_folder_id;
        self.sync_node_snapshot();
        self.queue_running = true;
        self.status_text = if let Some((count, base_name)) = variation_summary {
            format!("Queued {count} variation(s) of {base_name}...")
        } else {
            format!("Queued {} local work item(s)...", steps.len())
        };

        let Some(waker) = self.waker.clone() else {
            let cancel = Arc::new(AtomicBool::new(false));
            self.queue_cancel = Some(cancel);
            return;
        };
        let tx = self.event_tx.clone();
        let event_root = handle.root.clone();
        let (job_id, cancel) = self.job_coordinator.enqueue_local(
            handle.root,
            handle.project.name,
            handle.project.system,
            steps,
            move |ev| {
                let _ = tx.send(AppEvent::QueueEvent {
                    project_root: event_root.clone(),
                    event: ev,
                });
                waker();
            },
        );
        self.queue_cancel = Some(cancel);
        self.active_local_job_id = Some(job_id);
        self.coordinator_queue = self.job_coordinator.snapshot_queue();
    }

    pub(crate) fn maybe_reattach_pending_remote_job(&mut self) {
        if rune::is_headless() || self.active_local_job_id.is_some() {
            return;
        }
        let Some(handle) = self.active_project.clone() else {
            return;
        };
        let pending_jobs = network::load_pending_remote_jobs(&handle.root);
        if pending_jobs.is_empty() {
            return;
        }
        let Some(waker) = self.waker.clone() else {
            return;
        };

        let mut reattached_count = 0usize;
        for mut pending in pending_jobs {
            let pending_step_ids: BTreeSet<&str> =
                pending.steps.iter().map(|s| s.item.id.as_str()).collect();
            let already_attached = self.active_remote_jobs.iter().any(|j| {
                j.runner_id == pending.job_id
                    || j.server_job_id.as_deref() == Some(pending.job_id.as_str())
                    || (j.project_root == handle.root
                        && j.step_ids
                            .iter()
                            .any(|sid| pending_step_ids.contains(sid.as_str())))
            });
            if already_attached {
                continue;
            }
            if !pending.server_id.is_empty()
                && let Some(srv) = self
                    .config
                    .remembered_servers
                    .iter()
                    .find(|s| s.id == pending.server_id)
            {
                pending.host = srv.host.clone();
                pending.port = srv.port;
                pending.server_name = srv.display_name();
                if pending.auth_token.is_none() {
                    pending.auth_token = srv.auth_token.clone();
                }
            }

            let mut step_ids = BTreeSet::new();
            let completed_step_ids: BTreeSet<String> = pending
                .downloaded_keys
                .iter()
                .filter_map(|k| k.split_once("::").map(|(id, _)| id.to_owned()))
                .collect();

            // Reconstruct immutable queue mappings so output attribution, tree status badges,
            // prompt sync, and Retry Failed continue working seamlessly after re-attach.
            for step in &pending.steps {
                let source_id = step
                    .source_work_item_id
                    .clone()
                    .or_else(|| step.variation_of.clone())
                    .unwrap_or_else(|| step.item.id.clone());
                step_ids.insert(step.item.id.clone());
                self.active_queue_source_map
                    .insert(step.item.id.clone(), source_id.clone());
                self.active_queue_snapshots.insert(
                    step.item.id.clone(),
                    QueuedWorkItem {
                        id: step.item.id.clone(),
                        source_work_item_id: source_id.clone(),
                        item: step.item.clone(),
                        upstream_snapshots: Vec::new(),
                        linked_queue_deps: BTreeMap::new(),
                        variation_of: step.variation_of.clone(),
                        variation_batch_id: None,
                        variation_index: None,
                        character_shot_id: step.character_shot_id.clone(),
                    },
                );
                if let Some(shot_id) = &step.character_shot_id {
                    self.active_character_shot_map.insert(
                        step.item.id.clone(),
                        ActiveCharacterShot {
                            char_work_item_id: source_id.clone(),
                            shot_id: shot_id.clone(),
                            seed: step.item.tuning.seed,
                        },
                    );
                }
                if !completed_step_ids.contains(&step.item.id)
                    && handle.project.work_items.iter().any(|w| w.id == source_id)
                {
                    self.work_item_states
                        .insert(source_id.clone(), WorkItemRunState::Queued);
                    self.work_item_reports.remove(&source_id);
                    self.work_item_reports.remove(&step.item.id);
                }
            }

            let mut variation_runs =
                Self::build_active_variation_runs_from_steps(&pending.steps, None);
            for run in variation_runs.values_mut() {
                for done_id in &completed_step_ids {
                    if run.step_indices.contains_key(done_id)
                        && run.completed_step_ids.insert(done_id.clone())
                    {
                        run.completed += 1;
                    }
                }
            }

            let cancel = Arc::new(AtomicBool::new(false));
            let runner_id = pending.job_id.clone();
            self.active_remote_jobs.push(ActiveRemoteJob {
                runner_id: runner_id.clone(),
                server_job_id: Some(pending.job_id.clone()),
                project_root: handle.root.clone(),
                server_conn: Some((
                    pending.host.clone(),
                    pending.port,
                    pending.auth_token.clone(),
                )),
                cancel: cancel.clone(),
                step_ids,
                completed_step_ids: completed_step_ids.clone(),
                steps: pending.steps.clone(),
                variation_runs,
                target_output_folder_id: pending.target_output_folder_id.clone(),
            });
            self.queue_running = true;
            self.queue_cancel = Some(cancel.clone());
            self.active_local_job_id = None;
            let mut summary_items =
                network::QueuedJobItemSummary::from_planned_steps(&pending.steps);
            for item in &mut summary_items {
                if completed_step_ids.contains(&item.item_id) {
                    self.queue_finish_seq += 1;
                    item.state = WorkItemRunState::Completed;
                    item.output_path = pending.downloaded_local_paths.get(&item.item_id).cloned();
                    item.finish_seq = self.queue_finish_seq;
                }
            }
            self.remote_queue.push(network::QueuedJobSummary {
                job_id: runner_id.clone(),
                owner: network::JobOwner::Remote {
                    client_name: pending.server_name.clone(),
                    client_addr: format!("{}:{}", pending.host, pending.port),
                },
                project_name: pending.project_name.clone(),
                phase: network::JobPhase::Running,
                total_items: pending.steps.len(),
                completed_items: completed_step_ids.len(),
                failed_items: 0,
                active_item_name: pending.steps.first().map(|s| s.item.name.clone()),
                active_message: format!("Re-attaching to {}...", pending.server_name),
                active_step: 0,
                active_total: 0,
                items: summary_items,
            });
            reattached_count += 1;
            let tx = self.event_tx.clone();
            let event_root = handle.root.clone();
            let waker_job = waker.clone();
            let _ = rune::task::spawn("remote-queue-reattach", move || {
                network::attach_remote_job_blocking(pending, &event_root, &cancel, |ev| {
                    let _ = tx.send(AppEvent::RemoteQueueEvent {
                        project_root: event_root.clone(),
                        runner_id: runner_id.clone(),
                        event: ev,
                    });
                    waker_job();
                });
            });
        }
        if reattached_count == 1
            && let Some(job) = self.remote_queue.last()
        {
            self.status_text = format!("Re-attaching to remote job {}...", job.job_id);
        } else if reattached_count > 1 {
            self.status_text = format!("Re-attaching to {reattached_count} remote job(s)...");
        }
    }

    pub(crate) fn reset_active_work_item_states(&mut self) {
        for state in self.work_item_states.values_mut() {
            if matches!(
                state,
                WorkItemRunState::Running { .. } | WorkItemRunState::Queued
            ) {
                *state = WorkItemRunState::Idle;
            }
        }
    }

    /// Cancels or force-kills a single item inside an active/queued batch without stopping
    /// independent remaining items in the same batch.
    pub(crate) fn cancel_queue_item(
        &mut self,
        job_id: &str,
        item_id: &str,
        is_client_remote: bool,
    ) {
        if !is_client_remote {
            if self.job_coordinator.cancel_job_item(job_id, item_id) {
                self.coordinator_queue = self.job_coordinator.snapshot_queue();
                let mut cancelled_set = BTreeSet::new();
                cancelled_set.insert(item_id.to_owned());
                self.clear_deferred_dependents_of(&cancelled_set);
                self.status_text = format!("Killing/cancelling item in {job_id}...");
            }
            return;
        }

        let Some(rj) = self
            .active_remote_jobs
            .iter()
            .find(|j| j.runner_id == job_id)
        else {
            self.cancel_remote_job(job_id);
            return;
        };
        if rj.step_ids.len() <= 1 {
            self.cancel_remote_job(job_id);
            return;
        }
        let Some(server_job_id) = rj.server_job_id.clone() else {
            self.cancel_remote_job(job_id);
            return;
        };

        let remote_conn = rj
            .server_conn
            .clone()
            .or_else(|| {
                self.selected_remote_server()
                    .map(|(s, _)| (s.host.clone(), s.port, s.auth_token.clone()))
            })
            .or_else(|| {
                self.config
                    .remembered_servers
                    .first()
                    .map(|s| (s.host.clone(), s.port, s.auth_token.clone()))
            });

        if let Some(summary) = self
            .remote_queue
            .iter_mut()
            .find(|j| j.job_id == job_id && j.phase.is_active())
            && let Some(item) = summary
                .items
                .iter_mut()
                .find(|i| i.item_id == item_id && !i.state.is_terminal())
        {
            match &mut item.state {
                WorkItemRunState::Running { message, .. } => {
                    *message = "Killing item on server...".to_owned();
                    summary.active_message = "Killing item on server...".to_owned();
                }
                WorkItemRunState::Queued | WorkItemRunState::Idle => {
                    self.queue_finish_seq += 1;
                    item.state = WorkItemRunState::Cancelled;
                    item.finish_seq = self.queue_finish_seq;
                }
                _ => {}
            }
        }

        let mut cancelled_set = BTreeSet::new();
        cancelled_set.insert(item_id.to_owned());
        self.clear_deferred_dependents_of(&cancelled_set);
        self.status_text = format!("Cancelling item on remote server ({job_id})...");

        if let Some((host, port, token)) = remote_conn
            && self.waker.is_some()
        {
            let item_owned = item_id.to_owned();
            let _ = rune::task::spawn("cancel-remote-job-item", move || {
                let _ = network::cancel_remote_job_item(
                    &host,
                    port,
                    token.as_deref(),
                    &server_job_id,
                    &item_owned,
                );
            });
        }
    }

    /// Cancels a single pipelined remote LAN job by its client `runner_id`.
    pub(crate) fn cancel_remote_job(&mut self, runner_id: &str) {
        let mut removed_steps = BTreeSet::new();
        if let Some(job) = self
            .active_remote_jobs
            .iter()
            .find(|j| j.runner_id == runner_id)
        {
            job.cancel.store(true, Ordering::Relaxed);
            removed_steps = job.step_ids.clone();
        }
        if let Some(summary) = self
            .remote_queue
            .iter_mut()
            .find(|j| j.job_id == runner_id && j.phase.is_active())
        {
            summary.active_message = "Cancelling...".to_owned();
        }
        if !removed_steps.is_empty() {
            self.clear_deferred_dependents_of(&removed_steps);
        }
        self.status_text = format!("Cancelling remote job {runner_id}...");
        if self.waker.is_none() {
            self.active_remote_jobs.retain(|j| j.runner_id != runner_id);
            for step_id in &removed_steps {
                self.active_queue_source_map.remove(step_id);
                self.active_queue_snapshots.remove(step_id);
            }
            if let Some(summary) = self
                .remote_queue
                .iter_mut()
                .find(|j| j.job_id == runner_id && j.phase.is_active())
            {
                summary.phase = network::JobPhase::Cancelled;
                summary.active_item_name = None;
                summary.active_message = "Cancelled".to_owned();
                for item in &mut summary.items {
                    if !item.state.is_terminal() {
                        self.queue_finish_seq += 1;
                        item.state = WorkItemRunState::Cancelled;
                        item.finish_seq = self.queue_finish_seq;
                    }
                }
            }
            self.queue_running =
                self.active_local_job_id.is_some() || !self.active_remote_jobs.is_empty();
            if !self.queue_running {
                self.queue_cancel = None;
                self.reset_active_work_item_states();
            }
            self.status_text = format!("Cancelled remote job {runner_id}");
        }
    }

    pub(crate) fn clear_deferred_dependents_of(&mut self, aborted_step_ids: &BTreeSet<String>) {
        if self.deferred_lan_queue_ids.is_empty() || aborted_step_ids.is_empty() {
            return;
        }
        let Some(handle) = self.active_project.as_ref() else {
            return;
        };
        let mut aborted: BTreeSet<String> = aborted_step_ids.clone();
        loop {
            let mut newly_removed = Vec::new();
            for q in &handle.project.queued_items {
                if self.deferred_lan_queue_ids.contains(&q.id)
                    && q.linked_queue_deps
                        .values()
                        .any(|dep| aborted.contains(dep))
                {
                    newly_removed.push(q.id.clone());
                }
            }
            if newly_removed.is_empty() {
                break;
            }
            for id in newly_removed {
                self.deferred_lan_queue_ids.remove(&id);
                aborted.insert(id);
            }
        }
    }

    pub(crate) fn cancel_queue_run(&mut self) {
        self.deferred_lan_queue_ids.clear();
        if let Some(job_id) = self.active_local_job_id.clone() {
            self.job_coordinator.cancel_job(&job_id);
        }
        for rj in &self.active_remote_jobs {
            rj.cancel.store(true, Ordering::Relaxed);
        }
        for job in &mut self.remote_queue {
            if job.phase.is_active() {
                job.active_message = "Cancelling...".to_owned();
            }
        }
        self.reset_active_work_item_states();
        if let Some(flag) = &self.queue_cancel {
            flag.store(true, Ordering::Relaxed);
            self.status_text = "Cancelling work queue...".to_owned();
            if self.waker.is_none() {
                self.queue_running = false;
                self.queue_cancel = None;
                self.active_local_job_id = None;
                self.active_local_project_root = None;
                self.active_local_steps.clear();
                self.active_local_output_folder_id = None;
                self.active_variation_runs.clear();
                self.active_remote_jobs.clear();
                self.active_queue_source_map.clear();
                self.active_queue_snapshots.clear();
                for job in &mut self.remote_queue {
                    if job.phase.is_active() {
                        job.phase = network::JobPhase::Cancelled;
                        job.active_item_name = None;
                        job.active_message = "Cancelled".to_owned();
                        for item in &mut job.items {
                            if !item.state.is_terminal() {
                                self.queue_finish_seq += 1;
                                item.state = WorkItemRunState::Cancelled;
                                item.finish_seq = self.queue_finish_seq;
                            }
                        }
                    }
                }
                self.status_text = "Queue cancelled".to_owned();
            }
        }
    }

    pub(crate) fn unlink_project(&mut self, path: &Path) {
        self.config.unlink_project(path);
        if self
            .active_project
            .as_ref()
            .is_some_and(|h| h.root.as_path() == path)
        {
            self.reset_project_scoped_state();
            self.active_project = None;
            self.tree_selection = TreeSelection::None;
            if self.active_local_job_id.is_none() {
                self.active_local_project_root = None;
                self.active_local_steps.clear();
                self.active_local_output_folder_id = None;
                self.active_variation_runs.clear();
            }
            if !self.queue_running {
                self.active_queue_source_map.clear();
                self.active_queue_snapshots.clear();
            }
            self.work_item_states.clear();
            self.work_item_reports.clear();
            self.failed_queue_snapshots.clear();
            self.completed_queue_outputs.clear();
            self.deferred_lan_queue_ids.clear();
        }
        self.status_text = format!("Unlinked project: {}", path.display());
        self.spawn_save_config();
    }
}
