use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use rune::TextEdit;

use crate::config::{QueueBehavior, RememberedServer};
use crate::deps::DepInstallEvent;
use crate::hf::auth::HfAuthState;
use crate::hf::hub::{DownloadEvent, DownloadState};
use crate::project::{WorkInput, WorkItem};
use crate::queue::WorkItemRunState;
use crate::worker::QueueRunEvent;
use crate::workspace::{self, PreviewContent, TreeNavNode, TreeSelection};
use crate::{ActiveRenameTarget, AppEvent, MenuTab, PreviewMediaKind, RemoteServerState, State};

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

    pub(crate) fn apply_event(&mut self, event: AppEvent) -> bool {
        match event {
            AppEvent::ConfigLoaded(Ok(cfg)) => {
                let last_path = cfg.last_project_path.clone();
                let start_server = cfg.server.enabled;
                self.config = cfg;
                self.sync_settings_edits();
                self.sync_node_snapshot();
                self.sync_remote_monitor_targets();
                self.status_text = "Ready".to_owned();
                if !rune::is_headless() {
                    if !self.config.has_completed_tour {
                        self.tour_open = true;
                        self.tour_step = 0;
                    }
                    if start_server {
                        self.start_lan_server();
                    }
                    if !self.config.remembered_servers.is_empty() {
                        self.spawn_probe_all_remembered_servers();
                    }
                    if let Some(path) = last_path {
                        self.spawn_open_project(path);
                    }
                    if !self.hf_cache_loaded && !self.hf_cache_scanning {
                        self.spawn_scan_hf_cache();
                    }
                }
                true
            }
            AppEvent::ConfigLoaded(Err(err)) => {
                self.status_text = format!("Config load failed: {err}");
                true
            }
            AppEvent::ConfigSaved(Ok(())) => {
                if self.status_text == "Theme: Dark" || self.status_text == "Theme: Light" {
                    self.status_text = "Settings saved".to_owned();
                    true
                } else {
                    false
                }
            }
            AppEvent::ConfigSaved(Err(err)) => {
                self.status_text = format!("Config save failed: {err}");
                true
            }
            AppEvent::SystemUsageUpdated(usage) => {
                self.system_usage = usage;
                true
            }
            AppEvent::HardwareDetected(hw) => {
                self.hardware = Some(hw);
                self.sync_node_snapshot();
                true
            }
            AppEvent::DepsChecked(report) => {
                let was_checking_updates = self.dep_checking;
                self.dep_checking = false;
                let outdated = report.outdated_count();
                if was_checking_updates {
                    let msg = if report.has_missing_required() {
                        format!(
                            "Check complete: {} required dependency(ies) missing",
                            report.missing_required().len()
                        )
                    } else if outdated > 0 {
                        format!(
                            "Check complete: {outdated} package update(s) available — click Update Dependencies"
                        )
                    } else if report.has_missing_optional_python() {
                        "Check complete: required deps up to date (optional Python deps available)"
                            .to_owned()
                    } else {
                        "Check complete: all installed dependencies are up to date".to_owned()
                    };
                    self.dep_install_status = msg.clone();
                    self.status_text = msg;
                } else if let Some((short, _)) = report.title_bar_warning()
                    && self.status_text == "Ready"
                    && self.connected_remote_info().is_none()
                {
                    self.status_text = format!(
                        "{short} — open Settings -> Dependencies to install required packages"
                    );
                }
                self.deps = report;
                self.sync_node_snapshot();
                true
            }
            AppEvent::DepInstall(ev) => match ev {
                DepInstallEvent::Progress {
                    step,
                    total,
                    message,
                } => {
                    self.dep_install_status = format!("[{step}/{total}] {message}");
                    self.status_text = self.dep_install_status.clone();
                    true
                }
                DepInstallEvent::LogLine(line) => {
                    self.dep_install_logs.push(line);
                    if self.dep_install_logs.len() > 80 {
                        let drain = self.dep_install_logs.len() - 80;
                        self.dep_install_logs.drain(0..drain);
                    }
                    true
                }
                DepInstallEvent::Finished {
                    report,
                    ok,
                    summary,
                } => {
                    self.dep_installing = false;
                    self.dep_install_cancel = None;
                    self.deps = report;
                    self.dep_install_status = summary.clone();
                    self.status_text = if ok {
                        "Dependencies installed and verified".to_owned()
                    } else {
                        summary
                    };
                    self.sync_node_snapshot();
                    true
                }
            },
            AppEvent::ProjectOpened(Ok(handle)) => {
                self.project_open_path = TextEdit::default();
                self.activate_project(handle, "Opened");
                true
            }
            AppEvent::ProjectOpened(Err(err)) => {
                self.status_text = format!("Open project failed: {err}");
                true
            }
            AppEvent::ProjectCreated(Ok(handle)) => {
                self.project_new_name = TextEdit::default();
                self.new_project_modal_open = false;
                self.new_project_error = None;
                self.activate_project(handle, "Created");
                true
            }
            AppEvent::ProjectCreated(Err(err)) => {
                self.new_project_error = Some(err.clone());
                self.status_text = format!("Create project failed: {err}");
                true
            }
            AppEvent::ProjectDeleted { path, result } => {
                match result {
                    Ok(msg) => {
                        let is_active =
                            self.active_project.as_ref().is_some_and(|h| h.root == path);
                        if is_active {
                            self.reset_project_scoped_state();
                            self.active_project = None;
                            self.tree_selection = TreeSelection::None;
                            self.work_item_states.clear();
                            self.work_item_reports.clear();
                            if !self.queue_running {
                                self.active_queue_source_map.clear();
                                self.active_queue_snapshots.clear();
                            }
                            self.failed_queue_snapshots.clear();
                            self.completed_queue_outputs.clear();
                            self.deferred_lan_queue_ids.clear();
                        }
                        self.config.unlink_project(&path);
                        self.spawn_save_config();
                        self.status_text = msg;
                    }
                    Err(err) => {
                        self.notice_modal = Some(("Delete Project Failed".to_owned(), err.clone()));
                        self.status_text = err;
                    }
                }
                true
            }
            AppEvent::ProjectSaved { autosave, result } => {
                if autosave {
                    self.autosave_in_flight = false;
                }
                match result {
                    Ok(name) => {
                        self.status_text = if autosave {
                            format!("Autosaved project: {name}")
                        } else {
                            format!("Saved project: {name}")
                        };
                        if self.project_dirty {
                            self.schedule_autosave();
                        }
                    }
                    Err(err) => {
                        self.project_dirty = true;
                        self.status_text = format!("Save project failed: {err}");
                    }
                }
                true
            }
            AppEvent::AutosaveTick(epoch) => {
                self.autosave_timer_active = false;
                if !self.project_dirty || self.autosave_in_flight || !self.config.autosave_enabled {
                    self.autosave_deadline = None;
                    return false;
                }
                if let Some(deadline) = self.autosave_deadline {
                    let now = std::time::Instant::now();
                    if now < deadline {
                        let remaining = deadline.saturating_duration_since(now);
                        self.spawn_autosave_timer(remaining);
                        return false;
                    }
                }
                if epoch == self.autosave_gen {
                    self.autosave_deadline = None;
                    self.spawn_save_project_inner(true);
                    true
                } else {
                    false
                }
            }
            AppEvent::ProjectFilesScanned {
                project_root,
                snapshot,
            } => {
                if self
                    .active_project
                    .as_ref()
                    .is_some_and(|h| h.root == project_root)
                {
                    self.project_files = snapshot;
                    true
                } else {
                    false
                }
            }
            AppEvent::PromptFileLoaded {
                project_root,
                rel_path,
                result,
            } => {
                if self.active_project.as_ref().map(|h| &h.root) != Some(&project_root) {
                    return false;
                }
                if self.tree_selection != TreeSelection::PromptFile(rel_path.clone()) {
                    return false;
                }
                match result {
                    Ok(content) => {
                        self.prompt_file_loaded_text = content.clone();
                        self.editor_text = TextEdit::new(&content);
                        self.editor_error = None;
                    }
                    Err(err) => {
                        self.editor_error = Some(format!("Read {rel_path} failed: {err}"));
                    }
                }
                true
            }
            AppEvent::PromptFileSaved {
                project_root,
                saved_text,
                result,
            } => match result {
                Ok(rel) => {
                    if self.active_project.as_ref().map(|h| &h.root) == Some(&project_root)
                        && self.tree_selection == TreeSelection::PromptFile(rel.clone())
                    {
                        self.prompt_file_loaded_text = saved_text;
                    }
                    self.status_text = format!("Saved {rel}");
                    true
                }
                Err(err) => {
                    self.editor_error = Some(format!("Save failed: {err}"));
                    true
                }
            },
            AppEvent::AssetImported {
                project_root,
                work_item_id,
                is_audio,
                target_folder_id,
                result,
            } => {
                if self.active_project.as_ref().map(|h| &h.root) != Some(&project_root) {
                    return false;
                }
                match result {
                    Ok(rels) => {
                        let count = rels.len();
                        let last_rel = rels.last().cloned();
                        if let Some(wi_id) = work_item_id {
                            let mut last_idx = None;
                            if let Some(handle) = self.active_project.as_mut()
                                && let Some(item) =
                                    handle.project.work_items.iter_mut().find(|w| w.id == wi_id)
                            {
                                for rel in &rels {
                                    if is_audio {
                                        let input = WorkInput::AssetFile {
                                            path: rel.clone(),
                                            role: crate::project::InputRole::AudioReference,
                                        };
                                        if !item.audio.inputs.contains(&input) {
                                            item.audio.inputs.push(input);
                                        }
                                        last_idx = item.audio.inputs.len().checked_sub(1);
                                    } else {
                                        let role = workspace::default_chain_role(item);
                                        let input = WorkInput::AssetFile {
                                            path: rel.clone(),
                                            role,
                                        };
                                        if !item.inputs.contains(&input) {
                                            item.inputs.push(input);
                                        }
                                        last_idx = item.inputs.len().checked_sub(1);
                                    }
                                }
                            }
                            self.expanded_items.insert(wi_id.clone());
                            if is_audio {
                                self.expanded_audio_sections.insert(wi_id.clone());
                            }
                            self.sync_json_editor_from_selection();
                            if let Some(idx) = last_idx {
                                if is_audio {
                                    self.select_tree_node(TreeSelection::WorkItemAudioInput {
                                        work_item_id: wi_id,
                                        input_idx: idx,
                                    });
                                } else {
                                    self.select_tree_node(TreeSelection::WorkItemInput {
                                        work_item_id: wi_id,
                                        input_idx: idx,
                                    });
                                }
                            }
                            self.mark_project_dirty();
                            self.spawn_save_project();
                        } else if let Some(handle) = self.active_project.as_mut() {
                            let placed_in_tree = target_folder_id.is_some()
                                || !handle.project.assets_tree.is_empty();
                            if placed_in_tree {
                                for rel in &rels {
                                    handle.project.assets_tree.insert_item_in_folder(
                                        rel.clone(),
                                        target_folder_id.as_deref(),
                                        false,
                                    );
                                }
                                self.mark_project_dirty();
                                self.spawn_save_project();
                            }
                        }
                        if let Some(rel) = last_rel {
                            self.spawn_load_preview(rel);
                        }
                        self.status_text =
                            format!("Imported {count} reference file(s) into project");
                        self.spawn_scan_project_files();
                        true
                    }
                    Err(err) => {
                        self.status_text = err;
                        true
                    }
                }
            }
            AppEvent::FileExported(Ok(dest)) => {
                self.status_text = format!("Exported output to {}", dest.display());
                true
            }
            AppEvent::FileExported(Err(err)) => {
                self.status_text = format!("Export failed: {err}");
                true
            }
            AppEvent::WorkItemInputArchived {
                project_root,
                work_item_id,
                is_audio,
                match_path,
                match_output_id,
                blob_path,
            } => {
                let mut updated = false;
                if let Some(handle) = self.active_project.as_mut()
                    && handle.root == project_root
                {
                    let rewrite = |inputs: &mut Vec<WorkInput>| -> bool {
                        let mut changed = false;
                        for inp in inputs.iter_mut() {
                            let role = match inp {
                                WorkInput::AssetFile { path, role }
                                    if match_path.as_deref() == Some(path.as_str()) =>
                                {
                                    Some(*role)
                                }
                                WorkInput::OutputRef { output_id, role }
                                    if match_output_id.as_deref() == Some(output_id.as_str()) =>
                                {
                                    Some(*role)
                                }
                                _ => None,
                            };
                            if let Some(role) = role {
                                *inp = WorkInput::AssetFile {
                                    path: blob_path.clone(),
                                    role,
                                };
                                changed = true;
                            }
                        }
                        if changed {
                            let mut seen = Vec::with_capacity(inputs.len());
                            inputs.retain(|inp| {
                                if seen.contains(inp) {
                                    false
                                } else {
                                    seen.push(inp.clone());
                                    true
                                }
                            });
                        }
                        changed
                    };
                    if let Some(wi) = handle
                        .project
                        .work_items
                        .iter_mut()
                        .find(|w| w.id == work_item_id)
                    {
                        if is_audio {
                            updated |= rewrite(&mut wi.audio.inputs);
                        } else {
                            updated |= rewrite(&mut wi.inputs);
                        }
                    }
                    // Also update any immutable queued snapshot taken during the async archive window.
                    for q in &mut handle.project.queued_items {
                        if q.source_work_item_id == work_item_id {
                            if is_audio {
                                updated |= rewrite(&mut q.item.audio.inputs);
                            } else {
                                updated |= rewrite(&mut q.item.inputs);
                            }
                        }
                    }
                }
                if updated {
                    self.sync_json_editor_from_selection();
                    self.mark_project_dirty();
                    self.spawn_save_project();
                    self.spawn_scan_project_files();
                }
                updated
            }
            AppEvent::OutputsCleared {
                project_root,
                result,
            } => {
                if self.active_project.as_ref().map(|h| &h.root) != Some(&project_root) {
                    return false;
                }
                match result {
                    Ok(count) => {
                        let output_dir = self
                            .active_project
                            .as_ref()
                            .map(|h| h.project.output_dir.clone())
                            .unwrap_or_else(|| "outputs".to_owned());
                        let out_prefix = format!("{}/", output_dir.trim_end_matches('/'));
                        if let Some(handle) = self.active_project.as_mut() {
                            handle.project.output_history.clear();
                            for list in handle.project.outputs_tree.children.values_mut() {
                                list.retain(|e| {
                                    matches!(e, crate::project::OrganizedEntry::Folder { .. })
                                });
                            }
                            handle.project.outputs_tree.display_names.clear();
                        }
                        self.preview_image_lru
                            .retain(|e| !e.abs_path.starts_with(project_root.join(&output_dir)));
                        let preview_is_output = match &self.preview {
                            PreviewContent::Image { rel_path, .. }
                            | PreviewContent::Video { rel_path, .. }
                            | PreviewContent::Audio { rel_path, .. }
                            | PreviewContent::Missing(rel_path) => {
                                rel_path.starts_with(&out_prefix)
                            }
                            _ => false,
                        };
                        if preview_is_output {
                            self.clear_media_preview();
                            self.preview = PreviewContent::Empty;
                        }
                        if matches!(self.tree_selection, TreeSelection::OutputFile(_)) {
                            self.tree_selection = TreeSelection::SystemConfig;
                            self.tree_nav_focus = None;
                        }
                        if matches!(self.active_rename, Some(ActiveRenameTarget::Output { .. })) {
                            self.cancel_active_rename();
                        }
                        self.completed_queue_outputs.clear();
                        self.restore_output_modal = None;
                        self.status_text =
                            format!("Cleared {count} output file(s) and output history");
                        self.mark_project_dirty();
                        self.spawn_save_project();
                        self.spawn_prune_provenance_and_rescan();
                        true
                    }
                    Err(err) => {
                        self.status_text = format!("Clear outputs failed: {err}");
                        true
                    }
                }
            }
            AppEvent::FileRevealed(Ok(msg)) => {
                self.status_text = msg;
                true
            }
            AppEvent::FileRevealed(Err(err)) => {
                self.status_text = format!("Show in file browser failed: {err}");
                true
            }
            AppEvent::PreviewLoaded {
                project_root,
                rel_path,
                abs_path,
                result,
            } => {
                if !self.config.preview_enabled {
                    return false;
                }
                if self.active_project.as_ref().map(|h| &h.root) != Some(&project_root) {
                    return false;
                }
                if let Some(expected) = self.pending_preview_path.as_deref()
                    && expected != rel_path.as_str()
                {
                    return false;
                }
                let prev_rel = match &self.preview {
                    PreviewContent::Image { rel_path, .. }
                    | PreviewContent::Video { rel_path, .. }
                    | PreviewContent::Audio { rel_path, .. } => Some(rel_path.clone()),
                    _ => None,
                };
                if prev_rel.as_deref() != Some(rel_path.as_str()) {
                    self.reset_preview_view();
                }
                match result {
                    None => {
                        self.clear_media_preview();
                        self.preview = PreviewContent::Missing(rel_path);
                    }
                    Some((bytes_len, mtime_nanos, PreviewMediaKind::Image)) => {
                        self.clear_media_preview();
                        if let Some(img) =
                            self.lookup_or_load_preview_image(&abs_path, bytes_len, mtime_nanos)
                        {
                            self.preview = PreviewContent::Image {
                                rel_path,
                                image: img,
                                bytes_len,
                            };
                        } else {
                            self.preview = PreviewContent::Missing(rel_path);
                        }
                    }
                    Some((bytes_len, mtime_nanos, PreviewMediaKind::Video)) => {
                        self.preview = PreviewContent::Video {
                            rel_path: rel_path.clone(),
                            bytes_len,
                        };
                        self.open_native_media_preview(rel_path, abs_path, mtime_nanos, false);
                    }
                    Some((bytes_len, mtime_nanos, PreviewMediaKind::Audio)) => {
                        self.preview = PreviewContent::Audio {
                            rel_path: rel_path.clone(),
                            bytes_len,
                        };
                        self.open_native_media_preview(rel_path, abs_path, mtime_nanos, true);
                    }
                }
                true
            }
            AppEvent::QueueEvent {
                project_root,
                event: ev,
            } => self.handle_queue_event(project_root, None, ev),
            AppEvent::RemoteQueueEvent {
                project_root,
                runner_id,
                event: ev,
            } => self.handle_queue_event(project_root, Some(runner_id), ev),
            AppEvent::BackgroundOutputRecorded {
                project_root,
                record,
            } => {
                let mut changed = false;
                if let Some(handle) = self.active_project.as_mut()
                    && handle.root == project_root
                    && !handle
                        .project
                        .output_history
                        .iter()
                        .any(|r| r.id == record.id)
                {
                    let rec_id = record.id.clone();
                    handle.project.output_history.insert(0, *record);
                    if !handle.project.outputs_tree.is_empty() {
                        handle
                            .project
                            .outputs_tree
                            .insert_item_in_folder(rec_id, None, true);
                    }
                    changed = true;
                }
                if changed {
                    self.spawn_scan_project_files();
                }
                changed
            }
            AppEvent::OnDemandReferenceDescribed {
                project_root,
                work_item_id,
                input_idx,
                source_hash,
                result,
            } => {
                self.on_demand_gpu_task = None;
                self.on_demand_gpu_cancel = None;
                let is_active_project = self
                    .active_project
                    .as_ref()
                    .is_some_and(|h| h.root == project_root);
                if !is_active_project {
                    return true;
                }
                match result {
                    Ok(desc) => {
                        if let Some(handle) = self.active_project.as_mut()
                            && let Some(item) = handle
                                .project
                                .work_items
                                .iter_mut()
                                .find(|w| w.id == work_item_id)
                        {
                            if let Some(hash) = source_hash {
                                item.set_input_description_with_hash(input_idx, desc, hash);
                            } else {
                                item.set_input_description(input_idx, desc);
                            }
                            if self.tree_selection
                                == (TreeSelection::WorkItemInput {
                                    work_item_id: work_item_id.clone(),
                                    input_idx,
                                })
                            {
                                self.sync_json_editor_from_selection();
                            }
                            self.mark_project_dirty();
                            self.spawn_save_project_inner(true);
                        }
                        self.status_text =
                            format!("Generated reference #{} description", input_idx + 1);
                    }
                    Err(failure) => {
                        self.status_text = format!("Vision LLM failed: {}", failure.summary);
                        self.notice_modal = Some((
                            "Vision LLM Reference Description Failed".to_owned(),
                            format!("{}\n\n{}", failure.summary, failure.details),
                        ));
                    }
                }
                true
            }
            AppEvent::OnDemandPromptExpanded {
                project_root,
                work_item_id,
                source_hash,
                result,
            } => {
                self.on_demand_gpu_task = None;
                self.on_demand_gpu_cancel = None;
                let is_active_project = self
                    .active_project
                    .as_ref()
                    .is_some_and(|h| h.root == project_root);
                if !is_active_project {
                    return true;
                }
                match result {
                    Ok(exp) => {
                        if let Some(handle) = self.active_project.as_mut()
                            && let Some(item) = handle
                                .project
                                .work_items
                                .iter_mut()
                                .find(|w| w.id == work_item_id)
                        {
                            item.expanded_prompt = Some(exp.prompt);
                            item.expanded_negative_prompt = exp.negative_prompt;
                            item.expanded_source_hash = Some(source_hash);
                            self.expanded_prompt_sections.insert(work_item_id.clone());
                            if self.tree_selection
                                == TreeSelection::WorkItemExpandedPrompt(work_item_id.clone())
                                || self.tree_selection
                                    == TreeSelection::WorkItemExpandedNegativePrompt(
                                        work_item_id.clone(),
                                    )
                            {
                                self.sync_json_editor_from_selection();
                            }
                            self.mark_project_dirty();
                            self.spawn_save_project_inner(true);
                        }
                        self.status_text = format!("Expanded prompt ready for {work_item_id}");
                    }
                    Err(failure) => {
                        self.status_text = format!("Prompt expansion failed: {}", failure.summary);
                        self.notice_modal = Some((
                            "Prompt Expansion Failed".to_owned(),
                            format!("{}\n\n{}", failure.summary, failure.details),
                        ));
                    }
                }
                true
            }
            AppEvent::OnDemandAudioPromptExpanded {
                project_root,
                work_item_id,
                source_hash,
                result,
            } => {
                self.on_demand_gpu_task = None;
                self.on_demand_gpu_cancel = None;
                let is_active_project = self
                    .active_project
                    .as_ref()
                    .is_some_and(|h| h.root == project_root);
                if !is_active_project {
                    return true;
                }
                match result {
                    Ok(exp) => {
                        if let Some(handle) = self.active_project.as_mut()
                            && let Some(item) = handle
                                .project
                                .work_items
                                .iter_mut()
                                .find(|w| w.id == work_item_id)
                        {
                            item.audio.expanded_prompt = Some(exp.prompt);
                            item.audio.expanded_negative_prompt = exp.negative_prompt;
                            item.audio.expanded_source_hash = Some(source_hash);
                            self.expanded_audio_prompt_sections
                                .insert(work_item_id.clone());
                            if self.tree_selection
                                == TreeSelection::WorkItemAudioExpandedPrompt(work_item_id.clone())
                                || self.tree_selection
                                    == TreeSelection::WorkItemAudioExpandedNegativePrompt(
                                        work_item_id.clone(),
                                    )
                            {
                                self.sync_json_editor_from_selection();
                            }
                            self.mark_project_dirty();
                            self.spawn_save_project_inner(true);
                        }
                        self.status_text =
                            format!("Expanded audio prompt ready for {work_item_id}");
                    }
                    Err(failure) => {
                        self.status_text =
                            format!("Audio prompt expansion failed: {}", failure.summary);
                        self.notice_modal = Some((
                            "Audio Prompt Expansion Failed".to_owned(),
                            format!("{}\n\n{}", failure.summary, failure.details),
                        ));
                    }
                }
                true
            }
            AppEvent::HfAuthUpdated(next) => {
                match &next {
                    HfAuthState::SignedIn { username, .. } => {
                        self.hf_oauth_cancel = None;
                        self.hf_show_token_fallback = false;
                        self.status_text = format!("Hugging Face: signed in as {username}");
                        self.spawn_sync_node_hf_token();
                    }
                    HfAuthState::Error(err) => {
                        self.hf_oauth_cancel = None;
                        self.status_text = format!("Hugging Face auth error: {err}");
                    }
                    HfAuthState::SignedOut => {
                        self.hf_oauth_cancel = None;
                    }
                    HfAuthState::SigningIn | HfAuthState::Verifying => {}
                }
                self.hf_auth = next;
                true
            }
            AppEvent::HfSignedOut(Ok(())) => {
                self.hf_auth = HfAuthState::SignedOut;
                if let Ok(mut snap) = self.node_snapshot.write() {
                    snap.hf_token = None;
                }
                self.status_text = "Signed out of Hugging Face".to_owned();
                true
            }
            AppEvent::HfSignedOut(Err(err)) => {
                self.hf_auth = HfAuthState::Error(err.clone());
                self.status_text = format!("Hugging Face sign-out failed: {err}");
                true
            }
            AppEvent::HfCacheScanned(Ok(models)) => {
                let count = models.len();
                self.hf_cached_models = models;
                self.hf_cache_loaded = true;
                self.hf_cache_scanning = false;
                self.sync_node_snapshot();
                self.status_text = format!("HF cache: {count} models found");
                true
            }
            AppEvent::HfCacheScanned(Err(err)) => {
                self.hf_cache_scanning = false;
                self.status_text = format!("HF cache scan failed: {err}");
                true
            }
            AppEvent::HfModelDeleted(Ok(repo_id)) => {
                self.hf_cached_models.retain(|m| m.repo_id != repo_id);
                self.hf_expanded_cached_repos.remove(&repo_id);
                if self.hf_inspected_cached_repo.as_deref() == Some(repo_id.as_str()) {
                    self.hf_inspected_cached_repo = None;
                }
                self.status_text = format!("Deleted cached model: {repo_id}");
                self.spawn_scan_hf_cache();
                true
            }
            AppEvent::HfModelDeleted(Err(err)) => {
                self.status_text = format!("Delete model failed: {err}");
                true
            }
            AppEvent::HfVariantDeleted {
                repo_id,
                variant_label,
                result: Ok(removed_repo),
            } => {
                if removed_repo {
                    self.hf_cached_models.retain(|m| m.repo_id != repo_id);
                    self.hf_expanded_cached_repos.remove(&repo_id);
                }
                self.status_text = format!("Deleted cached variant: {repo_id} · {variant_label}");
                self.spawn_scan_hf_cache();
                true
            }
            AppEvent::HfVariantDeleted {
                repo_id,
                variant_label,
                result: Err(err),
            } => {
                self.status_text =
                    format!("Delete variant failed ({repo_id} · {variant_label}): {err}");
                true
            }
            AppEvent::HfIncompleteCleaned {
                repo_id,
                result: Ok((removed, freed)),
            } => {
                self.status_text = format!(
                    "Cleaned {removed} partial blob(s) ({}) from {repo_id}",
                    crate::hf::cache::format_bytes(freed)
                );
                self.spawn_scan_hf_cache();
                true
            }
            AppEvent::HfIncompleteCleaned {
                repo_id,
                result: Err(err),
            } => {
                self.status_text = format!("Clean partial blobs failed ({repo_id}): {err}");
                true
            }
            AppEvent::HfManifestFetched { repo_id, result } => {
                match result {
                    Ok(manifest) => {
                        let count = manifest.variants.len();
                        let total = crate::hf::cache::format_bytes(manifest.total_repo_bytes);
                        self.hf_manifests
                            .insert(repo_id.clone(), crate::RepoManifestState::Ready(manifest));
                        self.status_text =
                            format!("Inspected {repo_id}: {count} variant(s), {total} total");
                    }
                    Err(err) => {
                        self.hf_manifests.insert(
                            repo_id.clone(),
                            crate::RepoManifestState::Error(err.clone()),
                        );
                        self.status_text = format!("Failed inspecting {repo_id}: {err}");
                    }
                }
                true
            }
            AppEvent::HfDownload(ev) => match ev {
                DownloadEvent::Progress {
                    repo_id,
                    detail,
                    progress,
                } => {
                    if let DownloadState::Downloading {
                        repo_id: active,
                        detail: cur,
                        progress: cur_prog,
                        ..
                    } = &mut self.hf_download
                        && active == &repo_id
                    {
                        *cur = detail.clone();
                        if progress.is_some() {
                            *cur_prog = progress;
                        }
                    }
                    self.status_text = detail;
                    true
                }
                DownloadEvent::Done { repo_id } => {
                    self.hf_download = DownloadState::Idle;
                    self.status_text = format!("Downloaded {repo_id}");
                    self.spawn_scan_hf_cache();
                    true
                }
                DownloadEvent::Cancelled { repo_id } => {
                    self.hf_download = DownloadState::Idle;
                    self.status_text = format!("Cancelled download: {repo_id}");
                    true
                }
                DownloadEvent::Error { repo_id, message } => {
                    self.hf_download = DownloadState::Idle;
                    self.status_text = format!("Download failed ({repo_id}): {message}");
                    true
                }
            },
            AppEvent::LanSetupChecked(report) => {
                self.lan_initializing = false;
                self.status_text = report.summary.clone();
                self.lan_setup = report;
                true
            }
            AppEvent::LanDiscoveryFinished(found) => {
                self.lan_scanning = false;
                let count = found.len();
                self.discovered_servers = found;
                self.status_text = if count == 0 {
                    "No LAN ligma servers discovered (ensure Server Mode is enabled or add host:port manually)".to_owned()
                } else {
                    format!("Discovered {count} LAN ligma server(s)")
                };
                true
            }
            AppEvent::RemoteServerProbed {
                remembered_id,
                host,
                port,
                auth_token,
                save_remembered,
                silent,
                result,
            } => match result {
                Ok(info) => {
                    let srv_id = info.server_id.clone();
                    let existing_remembered = self
                        .config
                        .remembered_servers
                        .iter()
                        .find(|s| s.id == srv_id)
                        .cloned();
                    let preserved_token = auth_token.or_else(|| {
                        existing_remembered
                            .as_ref()
                            .and_then(|s| s.auth_token.clone())
                    });
                    let remembered = RememberedServer {
                        id: srv_id.clone(),
                        name: info.server_name.clone(),
                        host,
                        port: info.port,
                        last_gpu_summary: info.hardware.summary(),
                        auth_token: preserved_token,
                    };
                    let remembered_changed = existing_remembered.as_ref() != Some(&remembered);
                    let prev_state = self.remote_server_states.get(&srv_id);
                    let was_connected = matches!(prev_state, Some(RemoteServerState::Connected(_)));
                    let info_unchanged = matches!(
                        prev_state,
                        Some(RemoteServerState::Connected(prev)) if prev.as_ref() == &info
                    );
                    if silent && info_unchanged && !remembered_changed {
                        return false;
                    }
                    if save_remembered && (!silent || remembered_changed) {
                        self.config.upsert_remembered_server(remembered.clone());
                        self.sync_remote_monitor_targets();
                        if !silent || self.active_menu != Some(MenuTab::Settings) {
                            self.sync_settings_edits();
                        }
                        self.spawn_save_config();
                    }
                    if let Some(old_id) = remembered_id.as_deref()
                        && old_id != srv_id
                    {
                        self.remote_server_states.remove(old_id);
                    }
                    self.remote_server_states
                        .insert(srv_id.clone(), RemoteServerState::Connected(Box::new(info)));
                    if !silent && remembered_id.is_none() {
                        self.client_manual_addr_edit = TextEdit::default();
                        self.client_manual_token_edit = TextEdit::default();
                    }
                    if !silent || !was_connected {
                        self.status_text =
                            format!("Connected to LAN server: {}", remembered.display_name());
                    }
                    if !was_connected
                        && self
                            .active_project
                            .as_ref()
                            .and_then(|h| h.project.system.execution_server_id.as_deref())
                            == Some(srv_id.as_str())
                    {
                        self.maybe_reattach_pending_remote_job();
                    }
                    true
                }
                Err(err) => {
                    if let Some(id) = remembered_id {
                        let was_connected = matches!(
                            self.remote_server_states.get(&id),
                            Some(RemoteServerState::Connected(_))
                        );
                        let already_same_offline = matches!(
                            self.remote_server_states.get(&id),
                            Some(RemoteServerState::Offline(prev)) if prev == &err
                        );
                        if silent && already_same_offline {
                            return false;
                        }
                        self.remote_server_states
                            .insert(id.clone(), RemoteServerState::Offline(err.clone()));
                        if !silent {
                            self.status_text = format!("Server {host}:{port} unreachable: {err}");
                        } else if was_connected {
                            let display = self
                                .config
                                .remembered_servers
                                .iter()
                                .find(|s| s.id == id)
                                .map(|s| s.display_name())
                                .unwrap_or_else(|| format!("{host}:{port}"));
                            self.status_text = format!("LAN server {display} went offline");
                        }
                        true
                    } else {
                        self.status_text = format!("Server {host}:{port} unreachable: {err}");
                        true
                    }
                }
            },
            AppEvent::QueueCoordinatorUpdated(snapshot) => {
                self.coordinator_queue = snapshot;
                true
            }
            AppEvent::BundleExported(Ok((dest, file_count))) => {
                self.status_text = format!(
                    "Exported project bundle ({file_count} asset/file(s)) to {}",
                    dest.display()
                );
                true
            }
            AppEvent::BundleExported(Err(err)) => {
                self.status_text = format!("Export bundle failed: {err}");
                true
            }
            AppEvent::BundleImported(Ok(handle)) => {
                self.activate_project(handle, "Imported bundle");
                true
            }
            AppEvent::BundleImported(Err(err)) => {
                self.status_text = format!("Import bundle failed: {err}");
                true
            }
        }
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

    fn handle_queue_event(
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
