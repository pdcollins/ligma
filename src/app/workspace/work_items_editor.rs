use super::*;

impl State {
    pub(crate) fn is_likely_vision_llm_repo(repo_id: &str) -> bool {
        let lower = repo_id.to_ascii_lowercase();
        [
            "-vl",
            "_vl",
            "vision",
            "llava",
            "pixtral",
            "minicpm-v",
            "internvl",
            "molmo",
            "gemma-3",
            "gemma3",
        ]
        .iter()
        .any(|marker| lower.contains(marker))
    }

    pub(crate) fn default_local_llm_model_id(&self) -> Option<String> {
        let eligible: Vec<&crate::hf::cache::CachedModel> = self
            .effective_cached_models()
            .iter()
            .filter(|m| {
                m.supports_category(crate::hf::cache::ModelCategory::LocalInference)
                    && m.supported
                    && m.detected_adapter.is_none()
            })
            .collect();
        eligible
            .iter()
            .find(|m| !m.incomplete && !Self::is_likely_vision_llm_repo(&m.repo_id))
            .or_else(|| eligible.iter().find(|m| !m.incomplete))
            .or_else(|| {
                eligible
                    .iter()
                    .find(|m| !Self::is_likely_vision_llm_repo(&m.repo_id))
            })
            .or_else(|| eligible.first())
            .map(|m| m.repo_id.clone())
    }

    pub(crate) fn default_vision_llm_model_id(&self) -> Option<String> {
        let eligible: Vec<&crate::hf::cache::CachedModel> = self
            .effective_cached_models()
            .iter()
            .filter(|m| {
                m.supports_category(crate::hf::cache::ModelCategory::LocalInference)
                    && m.supported
                    && m.detected_adapter.is_none()
            })
            .collect();
        eligible
            .iter()
            .find(|m| !m.incomplete && Self::is_likely_vision_llm_repo(&m.repo_id))
            .or_else(|| eligible.iter().find(|m| !m.incomplete))
            .or_else(|| {
                eligible
                    .iter()
                    .find(|m| Self::is_likely_vision_llm_repo(&m.repo_id))
            })
            .or_else(|| eligible.first())
            .map(|m| m.repo_id.clone())
    }

    pub(crate) fn toggle_local_llm_enabled(&mut self) {
        let first_llm_id = self.default_local_llm_model_id();
        let Some(handle) = self.active_project.as_mut() else {
            return;
        };
        let next = !handle.project.system.local_llm.enabled;
        handle.project.system.local_llm.enabled = next;
        if next
            && handle.project.system.local_llm.model_id.trim().is_empty()
            && let Some(first_llm) = first_llm_id
        {
            handle.project.system.local_llm.model_id = first_llm;
        }
        // Flag previously completed/skipped prompt-using items to re-run since prompt
        // expansion state changed (#5).
        for wi in &handle.project.work_items {
            if wi.adapter.capabilities(&wi.model_id).uses_prompt
                && matches!(
                    self.work_item_states.get(&wi.id),
                    Some(WorkItemRunState::Completed | WorkItemRunState::Skipped)
                )
            {
                self.work_item_states
                    .insert(wi.id.clone(), WorkItemRunState::Idle);
            }
        }
        self.status_text = if next {
            "Local LLM prompt expansion enabled — affected items flagged to re-run".to_owned()
        } else {
            "Local LLM prompt expansion disabled — affected items flagged to re-run".to_owned()
        };
        self.sync_json_editor_from_selection();
        self.mark_project_dirty();
        self.spawn_save_project();
    }

    pub(crate) fn clear_finished_queue_and_reports(&mut self) {
        self.job_coordinator.clear_finished();
        self.coordinator_queue = self.job_coordinator.snapshot_queue();
        self.remote_queue.retain(|j| j.phase.is_active());
        for job in &mut self.remote_queue {
            for item in &mut job.items {
                if item.state.is_terminal() {
                    item.dismissed = true;
                }
            }
        }
        self.work_item_states.retain(|_, st| !st.is_terminal());
        self.work_item_reports.clear();
        self.failed_queue_snapshots.clear();
        if matches!(self.preview, PreviewContent::Report(_)) {
            self.preview = PreviewContent::Empty;
            self.report_text_edit = TextEdit::default();
        }
        self.status_text = "Cleared finished queue entries and error reports".to_owned();
    }

    /// Resolves the report key in `work_item_reports` associated with a live project work item
    /// (matching either the live `work_item_id` directly or a failed immutable queue snapshot
    /// whose `source_work_item_id` matches).
    pub(crate) fn report_key_for_work_item(&self, work_item_id: &str) -> Option<String> {
        if self.work_item_reports.contains_key(work_item_id) {
            return Some(work_item_id.to_owned());
        }
        self.failed_queue_snapshots
            .iter()
            .rev()
            .find(|(q_id, snap)| {
                snap.source_work_item_id == work_item_id
                    && self.work_item_reports.contains_key(*q_id)
            })
            .map(|(q_id, _)| q_id.clone())
    }

    pub(crate) fn export_error_report(&mut self, report: ExecutionReport, tx: &mut Tx) {
        self.context_menu = None;
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let event_tx = self.event_tx.clone();
        let slug: String = report
            .work_item_name
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c.to_ascii_lowercase()
                } else {
                    '-'
                }
            })
            .collect();
        let default_name = format!(
            "{}-error-report.txt",
            if slug.trim_matches('-').is_empty() {
                "ligma"
            } else {
                slug.trim_matches('-')
            }
        );
        let body = report.formatted_text();
        let opts = FileDialogOptions {
            title: "Export Error Report".to_owned(),
            directory: crate::config::user_home_dir(),
            file_name: Some(default_name),
            filters: vec![(
                "Text files".to_owned(),
                vec!["txt".to_owned(), "log".to_owned()],
            )],
            ..FileDialogOptions::default()
        };
        tx.save_file::<State>(opts, move |s, result, _tx| match result {
            Ok(Some(dest)) => {
                let dest_clone = dest.clone();
                let text_to_write = body.clone();
                let tx_clone = event_tx.clone();
                let waker_clone = waker.clone();
                s.status_text = format!("Exporting error report to {}...", dest.display());
                let _ = rune::task::spawn("export-error-report", move || {
                    let res = std::fs::write(&dest_clone, text_to_write)
                        .map(|_| dest_clone)
                        .map_err(|e| e.to_string());
                    let _ = tx_clone.send(AppEvent::FileExported(res));
                    (waker_clone)();
                });
            }
            Ok(None) => {}
            Err(err) => {
                s.status_text = format!("Export dialog unavailable: {err}");
            }
        });
    }

    pub(crate) fn apply_workspace_editor(&mut self) {
        if self.active_project.is_none() {
            self.editor_error = Some("Open or create a project first.".to_owned());
            return;
        }
        if self.tree_selection.supports_simple_mode()
            && self.editor_config_mode == ConfigEditMode::Simple
        {
            if self.flush_simple_edits_into_project(true).is_ok() {
                self.sync_json_editor_from_selection();
                self.status_text = "Applied config edits".to_owned();
                self.mark_project_dirty();
                self.spawn_save_project();
            }
            return;
        }
        let Some(handle) = self.active_project.as_mut() else {
            return;
        };
        match &self.tree_selection {
            TreeSelection::PromptFile(rel) => {
                let rel = rel.clone();
                let root = handle.root.clone();
                let content = self.editor_text.text.clone();
                self.editor_error = None;
                let Some(waker) = self.waker.clone() else {
                    if let Err(err) = std::fs::write(root.join(&rel), &content) {
                        self.editor_error = Some(format!("Save failed: {err}"));
                    } else {
                        self.prompt_file_loaded_text = content;
                        self.project_dirty = false;
                        self.status_text = format!("Saved {rel}");
                    }
                    return;
                };
                let tx = self.event_tx.clone();
                let saved_text = content.clone();
                let _ = rune::task::spawn("prompt-file-save", move || {
                    let target = root.join(&rel);
                    let res = std::fs::write(&target, content)
                        .map(|()| rel)
                        .map_err(|e| e.to_string());
                    let _ = tx.send(AppEvent::PromptFileSaved {
                        project_root: root,
                        saved_text,
                        result: res,
                    });
                    waker();
                });
            }
            sel => {
                let text = self.editor_text.text.clone();
                let raw_char_shot_ids: Option<Vec<String>> =
                    if matches!(sel, TreeSelection::WorkItemConfig(_)) {
                        serde_json::from_str::<serde_json::Value>(&text)
                            .ok()
                            .and_then(|v| {
                                v.get("tuning")?
                                    .get("character_dataset")?
                                    .get("shots")?
                                    .as_array()
                                    .map(|arr| {
                                        arr.iter()
                                            .filter_map(|s| {
                                                s.get("id")?.as_str().map(str::to_owned)
                                            })
                                            .collect()
                                    })
                            })
                    } else {
                        None
                    };
                match workspace::apply_editor_text(&mut handle.project, sel, &text) {
                    Ok(()) => {
                        let shot_ids_sanitized = raw_char_shot_ids.is_some_and(|raw_ids| {
                            if let TreeSelection::WorkItemConfig(wid) = sel {
                                handle
                                    .project
                                    .work_items
                                    .iter()
                                    .find(|w| {
                                        w.id == *wid && w.kind == WorkItemKind::CharacterDataset
                                    })
                                    .is_some_and(|w| {
                                        let sanitized_ids: Vec<&str> = w
                                            .tuning
                                            .character_dataset
                                            .shots
                                            .iter()
                                            .map(|s| s.id.as_str())
                                            .collect();
                                        sanitized_ids.len() == raw_ids.len()
                                            && sanitized_ids
                                                .iter()
                                                .zip(raw_ids.iter())
                                                .any(|(a, b)| *a != b.as_str())
                                    })
                            } else {
                                false
                            }
                        });
                        self.editor_error = None;
                        if shot_ids_sanitized {
                            self.sync_json_editor_from_selection();
                        }
                        self.sync_simple_edits_from_selection();
                        self.status_text = if shot_ids_sanitized {
                            "Applied edits to project (auto-renamed duplicate shot IDs)".to_owned()
                        } else {
                            "Applied edits to project".to_owned()
                        };
                        self.mark_project_dirty();
                        self.spawn_save_project();
                    }
                    Err(err) => {
                        self.editor_error = Some(err);
                    }
                }
            }
        }
    }

    pub(crate) fn add_work_item(&mut self, item: WorkItem) {
        let Some(handle) = self.active_project.as_mut() else {
            self.status_text = "Create or open a project before adding work items".to_owned();
            return;
        };
        let id = item.id.clone();
        let name = item.name.clone();
        handle.project.work_items.push(item);
        self.expanded_items.insert(id.clone());
        self.select_tree_node(TreeSelection::WorkItemPrompt(id));
        self.status_text = format!("Added work item: {name}");
        self.spawn_save_project();
    }

    pub(crate) fn duplicate_work_item(&mut self, idx: usize) {
        self.flush_active_editor_into_project();
        let Some(handle) = self.active_project.as_mut() else {
            return;
        };
        let Some(src) = handle.project.work_items.get(idx).cloned() else {
            return;
        };
        let new_id = handle.project.next_work_item_id("wi");
        let copy_name = handle.project.next_unique_copy_name(&src.name);
        let ext = Path::new(&src.output_path)
            .extension()
            .and_then(|e| e.to_str())
            .filter(|e| !e.is_empty())
            .unwrap_or_else(|| src.kind.default_output_ext())
            .to_owned();
        let out_path = handle
            .project
            .next_uuid_output_path(Some(&handle.root), &ext);
        let mut copy = src;
        copy.name = copy_name.clone();
        copy.output_path = out_path;
        copy.id = new_id.clone();
        if copy.kind == WorkItemKind::CharacterDataset {
            let ch = &mut copy.tuning.character_dataset;
            ch.character_name = copy_name;
            ch.linked_lora_work_item_id = None;
            ch.output_folder_id = None;
            ch.candidates.clear();
        }
        let select_config = !copy.adapter.capabilities(&copy.model_id).uses_prompt
            || copy.kind == WorkItemKind::CharacterDataset;
        handle.project.work_items.insert(idx + 1, copy);
        self.expanded_items.insert(new_id.clone());
        let next_sel = if select_config {
            TreeSelection::WorkItemConfig(new_id)
        } else {
            TreeSelection::WorkItemPrompt(new_id)
        };
        self.select_tree_node(next_sel);
        self.status_text = "Duplicated work item".to_owned();
        self.spawn_save_project();
    }

    pub(crate) fn delete_work_item(&mut self, idx: usize) {
        let Some(handle) = self.active_project.as_ref() else {
            return;
        };
        let Some(target) = handle.project.work_items.get(idx) else {
            return;
        };
        // Only require cascade-delete confirmation when `target` has NOT been generated yet;
        // if its output already exists on disk, downstream items preserve an immutable copy.
        let dep_ids = handle
            .project
            .dependent_work_items_requiring_cascade(&handle.root, &target.id);
        if !dep_ids.is_empty() {
            let dep_names: Vec<String> = dep_ids
                .iter()
                .filter_map(|did| {
                    handle
                        .project
                        .work_items
                        .iter()
                        .find(|w| &w.id == did)
                        .map(|w| w.name.clone())
                })
                .collect();
            self.delete_work_item_confirm = Some(DeleteWorkItemConfirmState {
                work_item_id: target.id.clone(),
                work_item_name: target.name.clone(),
                dependent_ids: dep_ids,
                dependent_names: dep_names,
            });
            return;
        }
        let target_id = target.id.clone();
        self.delete_work_items_by_ids(std::slice::from_ref(&target_id));
    }

    pub(crate) fn confirm_delete_work_item_cascade(&mut self) {
        let Some(confirm) = self.delete_work_item_confirm.take() else {
            return;
        };
        let mut ids = vec![confirm.work_item_id];
        ids.extend(confirm.dependent_ids);
        self.delete_work_items_by_ids(&ids);
    }

    pub(crate) fn delete_work_items_by_ids(&mut self, ids: &[String]) {
        let Some(handle) = self.active_project.as_mut() else {
            return;
        };
        let root = handle.root.clone();
        let remove_set: std::collections::HashSet<&str> = ids.iter().map(String::as_str).collect();
        let removed_names: Vec<String> = handle
            .project
            .work_items
            .iter()
            .filter(|w| remove_set.contains(w.id.as_str()))
            .map(|w| w.name.clone())
            .collect();
        if removed_names.is_empty() {
            return;
        }
        // For any deleted work item that already has a generated output on disk, preserve an
        // immutable `.provenance/` copy on surviving downstream dependents before removing it.
        let mut preserved_dependents = 0usize;
        for id in ids {
            if let Some(out_rel) = handle
                .project
                .generated_output_path_for_work_item(&root, id)
            {
                preserved_dependents += handle
                    .project
                    .preserve_upstream_output_for_dependents(&root, id, &out_rel);
            }
        }
        handle
            .project
            .work_items
            .retain(|w| !remove_set.contains(w.id.as_str()));
        for item in &mut handle.project.work_items {
            for idx in (0..item.inputs.len()).rev() {
                if matches!(&item.inputs[idx], WorkInput::WorkItemOutput { work_item_id, .. } if remove_set.contains(work_item_id.as_str()))
                {
                    item.remove_input(idx);
                }
            }
            for idx in (0..item.audio.inputs.len()).rev() {
                if matches!(&item.audio.inputs[idx], WorkInput::WorkItemOutput { work_item_id, .. } if remove_set.contains(work_item_id.as_str()))
                {
                    item.audio.remove_input(idx);
                }
            }
        }
        for id in ids {
            self.expanded_items.remove(id);
            self.expanded_prompt_sections.remove(id);
            self.expanded_audio_sections.remove(id);
            self.expanded_audio_prompt_sections.remove(id);
            self.work_item_states.remove(id);
            self.work_item_reports.remove(id);
            if matches!(
                &self.active_rename,
                Some(ActiveRenameTarget::WorkItem(rid)) if rid == id
            ) {
                self.cancel_active_rename();
            }
            if self.tree_selection.work_item_id() == Some(id.as_str()) {
                self.select_tree_node(TreeSelection::SystemConfig);
            }
        }
        self.status_text = if removed_names.len() == 1 {
            if preserved_dependents > 0 {
                format!(
                    "Removed work item: {} (preserved output reference in {preserved_dependents} item(s))",
                    removed_names[0]
                )
            } else {
                format!("Removed work item: {}", removed_names[0])
            }
        } else {
            format!(
                "Removed {} work items: {}",
                removed_names.len(),
                removed_names.join(", ")
            )
        };
        self.mark_project_dirty();
        self.spawn_save_project();
        self.spawn_prune_provenance_and_rescan();
    }

    pub(crate) fn enqueue_work_item(&mut self, idx: usize) {
        // Flush any unapplied prompt or tuning edits so the frozen snapshot matches what the user sees.
        self.flush_active_editor_into_project();
        if let Some((wi_id, kind)) = self
            .active_project
            .as_ref()
            .and_then(|h| h.project.work_items.get(idx))
            .map(|w| (w.id.clone(), w.kind))
        {
            if kind == WorkItemKind::CharacterDataset {
                self.enqueue_character_shots(wi_id, project::CharacterRunMode::AllEnabled, false);
                return;
            }
            if kind == WorkItemKind::Story {
                self.status_text =
                    "Story items run via Local LLM — open Story Studio and click Generate Character."
                        .to_owned();
                return;
            }
        }
        let active_snaps = self.active_queue_snapshots.clone();
        let added = {
            let Some(handle) = self.active_project.as_mut() else {
                return;
            };
            let Some(work_item_id) = handle.project.work_items.get(idx).map(|w| w.id.clone())
            else {
                return;
            };
            let root = handle.root.clone();
            let history = handle.project.output_history.clone();
            handle
                .project
                .enqueue_work_item_with_active(&work_item_id, &active_snaps)
                .map(|_| {
                    let last_idx = handle.project.queued_items.len().saturating_sub(1);
                    project::freeze_queued_items_static_inputs_to_provenance(
                        &root,
                        &history,
                        &mut handle.project.queued_items[last_idx..],
                    );
                    let frozen = handle.project.queued_items[last_idx].clone();
                    (frozen, handle.project.queued_items.len())
                })
        };
        let Some((entry, pending)) = added else {
            return;
        };
        let name = entry.item.name.clone();
        self.mark_project_dirty();
        self.spawn_save_project();

        // Option 1: In Continuous mode targeting a LAN server with an already-started remote run,
        // immediately stream independent newly added items to the server's JobCoordinator; if the
        // new item chains from an in-flight upstream step, hold just that item until its upstream
        // downloads and auto-stream it immediately on ItemDone.
        if self.selected_remote_server().is_some()
            && self.config.queue_behavior == crate::config::QueueBehavior::Continuous
            && !self.active_remote_jobs.is_empty()
            && self.on_demand_gpu_task.is_none()
            && self.active_local_job_id.is_none()
        {
            if let Some(up_name) = self.in_flight_upstream_name(&entry) {
                self.deferred_lan_queue_ids.insert(entry.id);
                self.status_text = format!(
                    "Queued '{name}' — waiting for '{up_name}' to finish before streaming to server"
                );
            } else {
                self.spawn_run_queued_subset(vec![entry]);
            }
            return;
        }

        self.status_text = if self.queue_running {
            match self.config.queue_behavior {
                crate::config::QueueBehavior::Continuous => format!(
                    "Added '{name}' to queue ({pending} pending — will auto-start when current run finishes)"
                ),
                crate::config::QueueBehavior::Batching => format!(
                    "Added '{name}' to queue ({pending} pending — click Run Queue after current run finishes)"
                ),
            }
        } else {
            format!("Added '{name}' to queue ({pending} queued)")
        };
    }

    pub(crate) fn remove_queued_item(&mut self, queue_entry_id: &str) {
        self.deferred_lan_queue_ids.remove(queue_entry_id);
        let Some(handle) = self.active_project.as_mut() else {
            return;
        };
        if let Some(removed) = handle.project.remove_queued_item(queue_entry_id) {
            let remaining = handle.project.queued_items.len();
            self.status_text = format!(
                "Removed '{}' from queue ({remaining} remaining)",
                removed.item.name
            );
            self.mark_project_dirty();
            self.spawn_save_project();
            self.spawn_prune_provenance_and_rescan();
        }
    }

    pub(crate) fn chain_previous_work_item(&mut self, idx: usize) {
        let Some(handle) = self.active_project.as_mut() else {
            return;
        };
        if idx == 0 || idx >= handle.project.work_items.len() {
            return;
        }
        let prev_id = handle.project.work_items[idx - 1].id.clone();
        let prev_name = handle.project.work_items[idx - 1].name.clone();
        let target = &mut handle.project.work_items[idx];
        let role = workspace::default_chain_role(target);
        let input = WorkInput::WorkItemOutput {
            work_item_id: prev_id,
            role,
        };
        if !target.inputs.contains(&input) {
            target.inputs.push(input);
        }
        let target_id = target.id.clone();
        let target_name = target.name.clone();
        self.sync_json_editor_from_selection();
        self.select_tree_node(TreeSelection::WorkItemConfig(target_id));
        self.status_text = format!("Chained '{prev_name}' output -> '{target_name}'");
        self.spawn_save_project();
    }

    pub(crate) fn add_asset_to_selected_work_item(&mut self, asset_rel: String) {
        let Some(selected_id) = self.tree_selection.work_item_id().map(str::to_owned) else {
            self.status_text = "Select a work item in the tree to attach an asset".to_owned();
            return;
        };
        let Some(handle) = self.active_project.as_mut() else {
            return;
        };
        if let Some(item) = handle
            .project
            .work_items
            .iter_mut()
            .find(|w| w.id == selected_id)
        {
            let role = workspace::default_chain_role(item);
            let input = WorkInput::AssetFile {
                path: asset_rel.clone(),
                role,
            };
            if !item.inputs.contains(&input) {
                item.inputs.push(input);
            }
            let item_name = item.name.clone();
            self.sync_json_editor_from_selection();
            self.select_tree_node(TreeSelection::WorkItemConfig(selected_id.clone()));
            self.status_text = format!("Attached {asset_rel} to {item_name}");
            self.spawn_save_project();
            self.spawn_archive_work_item_input(
                selected_id,
                false,
                asset_rel.clone(),
                Some(asset_rel),
                None,
            );
        }
    }

    /// Flushes any in-progress edits from either Simple mode fields OR the bottom text editor
    /// (prompts, negative prompts, expanded prompts, or Advanced JSON) into the active project
    /// before queuing/running so unapplied prompt edits are never dropped.
    pub(crate) fn flush_active_editor_into_project(&mut self) {
        self.apply_expanded_shot_edits();
        if self.tree_selection.supports_simple_mode()
            && self.editor_config_mode == ConfigEditMode::Simple
        {
            let _ = self.flush_simple_edits_into_project(false);
            return;
        }
        let Some(handle) = self.active_project.as_mut() else {
            return;
        };
        let sel = self.tree_selection.clone();
        if matches!(
            sel,
            TreeSelection::WorkItemPrompt(_)
                | TreeSelection::WorkItemNegative(_)
                | TreeSelection::WorkItemInput { .. }
                | TreeSelection::WorkItemAudioPrompt(_)
                | TreeSelection::WorkItemAudioNegative(_)
                | TreeSelection::WorkItemAudioInput { .. }
                | TreeSelection::WorkItemAudioConfig(_)
                | TreeSelection::SystemConfig
                | TreeSelection::WorkItemConfig(_)
        ) {
            let before = workspace::serialize_selection_for_editor(&handle.project, &sel);
            if before.as_deref() != Some(self.editor_text.text.as_str())
                && workspace::apply_editor_text(&mut handle.project, &sel, &self.editor_text.text)
                    .is_ok()
            {
                self.project_dirty = true;
            }
        }
    }

    pub(crate) fn save_active_prompt_file(&mut self) {
        let TreeSelection::PromptFile(rel) = self.tree_selection.clone() else {
            return;
        };
        let Some(handle) = self.active_project.as_ref() else {
            return;
        };
        let root = handle.root.clone();
        let content = self.editor_text.text.clone();
        self.project_dirty = false;
        let Some(waker) = self.waker.clone() else {
            if let Err(err) = std::fs::write(root.join(&rel), &content) {
                self.editor_error = Some(format!("Save failed: {err}"));
            } else {
                self.prompt_file_loaded_text = content;
                self.status_text = format!("Saved {rel}");
            }
            return;
        };
        let tx = self.event_tx.clone();
        let saved_text = content.clone();
        let _ = rune::task::spawn("prompt-file-save", move || {
            let target = root.join(&rel);
            let res = std::fs::write(&target, content)
                .map(|()| rel)
                .map_err(|e| e.to_string());
            let _ = tx.send(AppEvent::PromptFileSaved {
                project_root: root,
                saved_text,
                result: res,
            });
            waker();
        });
    }

    /// Global Ctrl+S / Cmd+S handler: flushes and immediately saves whatever the user is editing (#17).
    pub(crate) fn save_current_work(&mut self) {
        if self.active_project.is_none() {
            return;
        }
        if matches!(self.tree_selection, TreeSelection::PromptFile(_)) {
            self.save_active_prompt_file();
            return;
        }
        if self.tree_selection.supports_simple_mode()
            && self.editor_config_mode == ConfigEditMode::Advanced
        {
            self.apply_workspace_editor();
            return;
        }
        self.flush_active_editor_into_project();
        self.spawn_save_project();
    }

    /// Keeps prompt edits autosaved while typing and enforces read-only Expanded Prompt fields (#6, #7, #18).
    pub(crate) fn sync_live_editor_state(&mut self) -> bool {
        if let PreviewContent::Report(report) = &self.preview {
            let expected = report.formatted_text();
            if self.report_text_edit.text != expected {
                self.report_text_edit = TextEdit::new(&expected);
                return true;
            }
        }
        let Some(handle) = self.active_project.as_mut() else {
            return false;
        };
        fn borrowed_current<'a>(
            project: &'a crate::project::Project,
            sel: &TreeSelection,
        ) -> Option<&'a str> {
            match sel {
                TreeSelection::WorkItemPrompt(id) => project
                    .work_items
                    .iter()
                    .find(|w| w.id == *id)
                    .map(|w| w.prompt.as_str()),
                TreeSelection::WorkItemNegative(id) => project
                    .work_items
                    .iter()
                    .find(|w| w.id == *id)
                    .map(|w| w.negative_prompt.as_str()),
                TreeSelection::WorkItemExpandedPrompt(id) => project
                    .work_items
                    .iter()
                    .find(|w| w.id == *id)
                    .map(|w| w.expanded_prompt.as_deref().unwrap_or("")),
                TreeSelection::WorkItemExpandedNegativePrompt(id) => project
                    .work_items
                    .iter()
                    .find(|w| w.id == *id)
                    .map(|w| w.expanded_negative_prompt.as_deref().unwrap_or("")),
                TreeSelection::WorkItemAudioPrompt(id) => project
                    .work_items
                    .iter()
                    .find(|w| w.id == *id)
                    .map(|w| w.audio.prompt.as_str()),
                TreeSelection::WorkItemAudioNegative(id) => project
                    .work_items
                    .iter()
                    .find(|w| w.id == *id)
                    .map(|w| w.audio.negative_prompt.as_str()),
                TreeSelection::WorkItemAudioExpandedPrompt(id) => project
                    .work_items
                    .iter()
                    .find(|w| w.id == *id)
                    .map(|w| w.audio.expanded_prompt.as_deref().unwrap_or("")),
                TreeSelection::WorkItemAudioExpandedNegativePrompt(id) => project
                    .work_items
                    .iter()
                    .find(|w| w.id == *id)
                    .map(|w| w.audio.expanded_negative_prompt.as_deref().unwrap_or("")),
                _ => None,
            }
        }
        match &self.tree_selection {
            TreeSelection::WorkItemExpandedPrompt(_)
            | TreeSelection::WorkItemExpandedNegativePrompt(_)
            | TreeSelection::WorkItemAudioExpandedPrompt(_)
            | TreeSelection::WorkItemAudioExpandedNegativePrompt(_) => {
                // Revert any accidental edits to read-only expanded prompts while preserving selection/copy (#6).
                if let Some(expected) = borrowed_current(&handle.project, &self.tree_selection)
                    && self.editor_text.text != expected
                {
                    self.editor_text = TextEdit::new(expected);
                    return true;
                }
                false
            }
            TreeSelection::WorkItemPrompt(_)
            | TreeSelection::WorkItemNegative(_)
            | TreeSelection::WorkItemInput { .. }
            | TreeSelection::WorkItemAudioPrompt(_)
            | TreeSelection::WorkItemAudioNegative(_)
            | TreeSelection::WorkItemAudioInput { .. } => {
                // Zero-allocation fast-path on idle frames for prompt/negative fields.
                if let Some(cur) = borrowed_current(&handle.project, &self.tree_selection)
                    && cur == self.editor_text.text
                {
                    return false;
                }
                let sel = self.tree_selection.clone();
                let current = workspace::serialize_selection_for_editor(&handle.project, &sel);
                if current.as_deref() != Some(self.editor_text.text.as_str())
                    && workspace::apply_editor_text(
                        &mut handle.project,
                        &sel,
                        &self.editor_text.text,
                    )
                    .is_ok()
                {
                    self.mark_project_dirty();
                    return true;
                }
                false
            }
            TreeSelection::WorkItemConfig(id)
                if self.editor_config_mode == ConfigEditMode::Simple =>
            {
                if let Some(wi) = handle.project.work_items.iter_mut().find(|w| w.id == *id)
                    && !self.simple_tuning.matches_item(wi)
                {
                    let mut candidate = wi.clone();
                    if self.simple_tuning.apply_to(&mut candidate).is_ok()
                        && crate::project::validate_work_item_paths(&candidate).is_ok()
                        && candidate != *wi
                    {
                        *wi = candidate;
                        self.mark_project_dirty();
                        return true;
                    }
                }
                false
            }
            TreeSelection::PromptFile(_) => {
                if self.editor_text.text != self.prompt_file_loaded_text && !self.project_dirty {
                    self.project_dirty = true;
                    return true;
                }
                false
            }
            _ => false,
        }
    }
}
