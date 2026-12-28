use rune::TextEdit;

use crate::config::RememberedServer;
use crate::deps::DepInstallEvent;
use crate::hf::auth::HfAuthState;
use crate::hf::hub::{DownloadEvent, DownloadState};
use crate::project::WorkInput;
use crate::workspace::{self, PreviewContent, TreeSelection};
use crate::{ActiveRenameTarget, AppEvent, MenuTab, PreviewMediaKind, RemoteServerState, State};

impl State {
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
            AppEvent::LutImported {
                project_root,
                work_item_id,
                result,
            } => {
                if self.active_project.as_ref().map(|h| &h.root) != Some(&project_root) {
                    return false;
                }
                match result {
                    Ok(rel_path) => {
                        self.mutate_work_item_autosave(&work_item_id, |wi| {
                            wi.tuning.post_process.polish.lut_path = Some(rel_path.clone());
                            wi.tuning.post_process.sanitize();
                            wi.tuning.post_process.sync_preset_match();
                        });
                        self.sync_simple_edits_from_selection();
                        self.spawn_scan_project_files();
                        self.status_text = format!("Attached 3D LUT: {rel_path}");
                    }
                    Err(err) => {
                        self.status_text = format!("Failed to import LUT: {err}");
                    }
                }
                true
            }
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
                            let mut target_is_post_process = false;
                            let mut target_is_character = false;
                            let mut target_is_story = false;
                            let mut rejected_non_video = false;
                            let mut rejected_non_image = false;
                            let mut attached_count = 0usize;
                            let mut last_attached_rel: Option<String> = None;
                            if let Some(handle) = self.active_project.as_mut()
                                && let Some(item) =
                                    handle.project.work_items.iter_mut().find(|w| w.id == wi_id)
                            {
                                target_is_post_process = item.is_video_post_process();
                                target_is_character =
                                    item.kind == crate::project::WorkItemKind::CharacterDataset;
                                target_is_story = item.kind == crate::project::WorkItemKind::Story;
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
                                        attached_count += 1;
                                        last_attached_rel = Some(rel.clone());
                                    } else if target_is_post_process
                                        || item.kind == crate::project::WorkItemKind::VideoConcat
                                    {
                                        if !crate::project::is_video_path(rel) {
                                            rejected_non_video = true;
                                            continue;
                                        }
                                        let role = workspace::default_chain_role(item);
                                        let input = WorkInput::AssetFile {
                                            path: rel.clone(),
                                            role,
                                        };
                                        if !item.inputs.contains(&input) {
                                            item.inputs.push(input);
                                        }
                                        last_idx = item.inputs.len().checked_sub(1);
                                        attached_count += 1;
                                        last_attached_rel = Some(rel.clone());
                                    } else if item.kind == crate::project::WorkItemKind::LoraTrain {
                                        if !crate::project::is_image_path(rel) {
                                            rejected_non_image = true;
                                            continue;
                                        }
                                        let role = workspace::default_chain_role(item);
                                        let input = WorkInput::AssetFile {
                                            path: rel.clone(),
                                            role,
                                        };
                                        if !item.inputs.contains(&input) {
                                            item.inputs.push(input);
                                        }
                                        last_idx = item.inputs.len().checked_sub(1);
                                        attached_count += 1;
                                        last_attached_rel = Some(rel.clone());
                                    } else if target_is_story {
                                        if !crate::project::is_image_path(rel) {
                                            rejected_non_image = true;
                                            continue;
                                        }
                                        let input = WorkInput::AssetFile {
                                            path: rel.clone(),
                                            role: crate::project::InputRole::Reference,
                                        };
                                        if !item.inputs.contains(&input) {
                                            item.inputs.push(input);
                                        }
                                        last_idx = item.inputs.len().checked_sub(1);
                                        attached_count += 1;
                                        last_attached_rel = Some(rel.clone());
                                    } else if target_is_character {
                                        let is_img = crate::project::is_image_path(rel);
                                        let is_lora = crate::project::is_safetensors_path(rel);
                                        if !is_img && !is_lora {
                                            rejected_non_image = true;
                                            continue;
                                        }
                                        let role = if is_lora {
                                            crate::project::InputRole::Lora
                                        } else {
                                            workspace::default_chain_role(item)
                                        };
                                        let input = WorkInput::AssetFile {
                                            path: rel.clone(),
                                            role,
                                        };
                                        if !item.inputs.contains(&input) {
                                            item.inputs.push(input);
                                        }
                                        last_idx = item.inputs.len().checked_sub(1);
                                        attached_count += 1;
                                        last_attached_rel = Some(rel.clone());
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
                                        attached_count += 1;
                                        last_attached_rel = Some(rel.clone());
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
                                } else if target_is_post_process
                                    || target_is_character
                                    || target_is_story
                                {
                                    // Keep the Post-Process / Character / Story Simple Settings form focused after picking media.
                                    self.select_tree_node(TreeSelection::WorkItemConfig(wi_id));
                                } else {
                                    self.select_tree_node(TreeSelection::WorkItemInput {
                                        work_item_id: wi_id,
                                        input_idx: idx,
                                    });
                                }
                                if let Some(rel) = last_attached_rel {
                                    self.spawn_load_preview(rel);
                                }
                                self.status_text = format!(
                                    "Imported {attached_count} reference file(s) into project"
                                );
                            } else if rejected_non_video {
                                self.status_text =
                                    "Video Post-Process requires a video file (.mp4, .mov, .mkv, .webm, .avi, .m4v)"
                                        .to_owned();
                            } else if rejected_non_image {
                                self.status_text = if target_is_character {
                                    "Character Dataset requires an image file (.png, .jpg, .jpeg, .webp) or LoRA (.safetensors)"
                                        .to_owned()
                                } else {
                                    "LoRA Trainer requires an image file (.png, .jpg, .jpeg, .webp)"
                                        .to_owned()
                                };
                            } else {
                                self.status_text =
                                    format!("Imported {count} reference file(s) into project");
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
                            if let Some(rel) = last_rel {
                                self.spawn_load_preview(rel);
                            }
                            self.status_text =
                                format!("Imported {count} reference file(s) into project");
                        }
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
            AppEvent::StatusMessage(msg) => {
                self.status_text = msg;
                true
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
                            for wi in &mut handle.project.work_items {
                                if wi.kind == crate::project::WorkItemKind::CharacterDataset {
                                    wi.tuning.character_dataset.candidates.clear();
                                    wi.tuning.character_dataset.manually_curated_shots.clear();
                                }
                            }
                        }
                        self.inspected_character_candidates.clear();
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
                        self.selected_outputs.clear();
                        self.output_selection_anchor = None;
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
                lora_payload,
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
                    Some((bytes_len, _, PreviewMediaKind::Lora)) => {
                        self.clear_media_preview();
                        let (summary, preview_image, preview_image_rel) = match lora_payload {
                            Some(payload) => {
                                let (img, img_rel) = match payload.sample_image {
                                    Some((srel, sabs, sbytes, smtime)) => {
                                        let img = self
                                            .lookup_or_load_preview_image(&sabs, sbytes, smtime);
                                        (img, Some(srel))
                                    }
                                    None => (None, None),
                                };
                                (payload.summary, img, img_rel)
                            }
                            None => (None, None, None),
                        };
                        self.preview = PreviewContent::Lora {
                            rel_path,
                            bytes_len,
                            summary: summary.map(Box::new),
                            preview_image,
                            preview_image_rel,
                        };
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
                target_folder_id,
                character_shot,
            } => {
                if self
                    .active_project
                    .as_ref()
                    .is_some_and(|h| h.root == project_root)
                {
                    self.flush_active_editor_into_project();
                }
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
                    let rec_path = record.path.clone();
                    handle.project.output_history.insert(0, *record);
                    let resolved_target = target_folder_id
                        .as_deref()
                        .filter(|fid| handle.project.outputs_tree.folder(fid).is_some());
                    if resolved_target.is_some() || !handle.project.outputs_tree.is_empty() {
                        handle.project.outputs_tree.insert_item_in_folder_quiet(
                            rec_id.clone(),
                            resolved_target,
                            true,
                        );
                    }
                    if let Some(cs) = character_shot
                        && cs.shot_id != "__turnaround_grid__"
                        && let Some(char_wi) = handle
                            .project
                            .work_items
                            .iter_mut()
                            .find(|w| w.id == cs.char_work_item_id)
                    {
                        char_wi.tuning.character_dataset.record_candidate(
                            &cs.shot_id,
                            rec_id,
                            rec_path,
                            cs.seed,
                        );
                    }
                    changed = true;
                }
                if changed {
                    self.sync_json_editor_if_clean();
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
                        if let Some(handle) = self.active_project.as_mut() {
                            let llm_model = handle.project.system.local_llm.model_id.clone();
                            let mut saved = false;
                            if let Some(item) = handle
                                .project
                                .work_items
                                .iter_mut()
                                .find(|w| w.id == work_item_id)
                            {
                                item.expanded_prompt = Some(exp.prompt.clone());
                                item.expanded_negative_prompt = exp.negative_prompt.clone();
                                item.expanded_source_hash = Some(source_hash.clone());
                                saved = true;
                            }
                            // Propagate onto any pending queued snapshots for this work item
                            // sharing the exact same fingerprint so they don't re-expand redundantly.
                            for q in &mut handle.project.queued_items {
                                if q.source_work_item_id == work_item_id
                                    && q.item.expanded_prompt.is_none()
                                    && q.item.expansion_fingerprint(&llm_model) == source_hash
                                {
                                    q.item.expanded_prompt = Some(exp.prompt.clone());
                                    q.item.expanded_negative_prompt = exp.negative_prompt.clone();
                                    q.item.expanded_source_hash = Some(source_hash.clone());
                                }
                            }
                            if saved {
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
                        if let Some(handle) = self.active_project.as_mut() {
                            let llm_model = handle.project.system.local_llm.model_id.clone();
                            let mut saved = false;
                            if let Some(item) = handle
                                .project
                                .work_items
                                .iter_mut()
                                .find(|w| w.id == work_item_id)
                            {
                                item.audio.expanded_prompt = Some(exp.prompt.clone());
                                item.audio.expanded_negative_prompt = exp.negative_prompt.clone();
                                item.audio.expanded_source_hash = Some(source_hash.clone());
                                saved = true;
                            }
                            for q in &mut handle.project.queued_items {
                                if q.source_work_item_id == work_item_id
                                    && q.item.audio.expanded_prompt.is_none()
                                {
                                    let q_ctx = q.item.composite_prompt();
                                    if q.item.audio.expansion_fingerprint(&q_ctx, &llm_model)
                                        == source_hash
                                    {
                                        q.item.audio.expanded_prompt = Some(exp.prompt.clone());
                                        q.item.audio.expanded_negative_prompt =
                                            exp.negative_prompt.clone();
                                        q.item.audio.expanded_source_hash =
                                            Some(source_hash.clone());
                                    }
                                }
                            }
                            if saved {
                                self.expanded_audio_prompt_sections
                                    .insert(work_item_id.clone());
                                if self.tree_selection
                                    == TreeSelection::WorkItemAudioExpandedPrompt(
                                        work_item_id.clone(),
                                    )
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
            AppEvent::CharacterScoringFinished {
                project_root,
                work_item_id,
                uses_gpu,
                result,
            } => {
                let removed = self
                    .active_character_scoring
                    .remove(&(project_root.clone(), work_item_id.clone()));
                if uses_gpu {
                    self.on_demand_gpu_task = None;
                    self.on_demand_gpu_cancel = None;
                }
                let is_active = self
                    .active_project
                    .as_ref()
                    .is_some_and(|h| h.root == project_root);
                if !is_active {
                    return uses_gpu;
                }
                match result {
                    Ok(report) => {
                        self.flush_active_editor_into_project();
                        let mut scored_count = 0usize;
                        let mut kept_count = 0usize;
                        let mut mutated = false;
                        if let Some(handle) = self.active_project.as_mut()
                            && let Some(wi) = handle
                                .project
                                .work_items
                                .iter_mut()
                                .find(|w| w.id == work_item_id)
                        {
                            let by_id: std::collections::HashMap<
                                &str,
                                &crate::character_score::CharacterScoreEntry,
                            > = report
                                .results
                                .iter()
                                .map(|r| (r.output_id.as_str(), r))
                                .collect();
                            for cands in wi.tuning.character_dataset.candidates.values_mut() {
                                for cand in cands.iter_mut() {
                                    if let Some(entry) = by_id.get(cand.output_id.as_str()) {
                                        cand.identity_score = entry.identity_score;
                                        cand.face_detected = entry.face_detected;
                                        cand.face_px = entry.face_px;
                                        cand.sharpness = entry.sharpness;
                                        cand.yaw_bucket = entry.yaw_bucket.clone();
                                        cand.duplicate_of = entry.duplicate_of.clone();
                                        cand.scored_engine = Some(report.requested_engine);
                                        if matches!(
                                            report.requested_engine,
                                            crate::project::CharacterScoringEngine::FaceEmbedding
                                                | crate::project::CharacterScoringEngine::ArcFace
                                        ) {
                                            cand.vision_score = None;
                                            cand.vision_note = None;
                                        } else {
                                            if entry.vision_score.is_some()
                                                || report.requested_engine
                                                    == crate::project::CharacterScoringEngine::VisionLlm
                                            {
                                                cand.vision_score = entry.vision_score;
                                            }
                                            if entry.vision_note.is_some()
                                                || report.requested_engine
                                                    == crate::project::CharacterScoringEngine::VisionLlm
                                            {
                                                cand.vision_note = entry.vision_note.clone();
                                            }
                                        }
                                        scored_count += 1;
                                    }
                                }
                            }
                            wi.tuning.character_dataset.apply_best_of_k_selection();
                            kept_count = wi
                                .tuning
                                .character_dataset
                                .coverage_summary()
                                .selected_count;
                            mutated = true;
                        }
                        if mutated {
                            self.sync_json_editor_if_clean();
                            self.mark_project_dirty();
                            self.spawn_save_project_inner(true);
                        }
                        if let Some(warn) = report.warnings.first()
                            && scored_count == 0
                        {
                            self.status_text = format!("Character scoring note: {warn}");
                        } else {
                            self.status_text = format!(
                                "Scored {scored_count} character shot(s) via {} — {kept_count} selected for LoRA",
                                report.engine
                            );
                        }
                    }
                    Err(err) => {
                        self.status_text = format!("Character consistency scoring failed: {err}");
                    }
                }
                // In Continuous mode, resume any pending queue items that waited for GPU scoring.
                if uses_gpu
                    && !self.queue_running
                    && !self.is_gpu_busy()
                    && self.config.queue_behavior == crate::config::QueueBehavior::Continuous
                    && self
                        .active_project
                        .as_ref()
                        .is_some_and(|h| !h.project.queued_items.is_empty())
                {
                    self.spawn_run_queue();
                }
                removed || uses_gpu || is_active
            }
            AppEvent::CharacterHeroAnalyzed {
                project_root,
                work_item_id,
                result,
            } => {
                self.on_demand_gpu_task = None;
                self.on_demand_gpu_cancel = None;
                let is_active = self
                    .active_project
                    .as_ref()
                    .is_some_and(|h| h.root == project_root);
                if !is_active {
                    return true;
                }
                match result {
                    Ok(analysis) => {
                        // Flush any in-progress user edits BEFORE applying Vision results so
                        // `spawn_save_project_inner` does not overwrite the new analysis.
                        self.flush_active_editor_into_project();
                        let mut mutated = false;
                        if let Some(handle) = self.active_project.as_mut()
                            && let Some(wi) = handle
                                .project
                                .work_items
                                .iter_mut()
                                .find(|w| w.id == work_item_id)
                        {
                            let ch = &mut wi.tuning.character_dataset;
                            ch.identity_summary = analysis.identity_summary;
                            ch.removable_traits = analysis.removable_traits;
                            if !analysis.suggested_class_token.trim().is_empty()
                                && (ch.class_token.trim().is_empty()
                                    || ch.class_token.eq_ignore_ascii_case("person"))
                            {
                                ch.class_token = analysis.suggested_class_token;
                            }
                            ch.apply_domain_preset(analysis.detected_domain);
                            mutated = true;
                        }
                        if mutated {
                            self.sync_simple_edits_from_selection_preserving();
                            self.sync_json_editor_if_clean();
                            self.mark_project_dirty();
                            self.spawn_save_project_inner(true);
                        }
                        self.status_text =
                            "Hero character traits analyzed via Vision LLM".to_owned();
                    }
                    Err(failure) => {
                        self.status_text =
                            format!("Hero character analysis failed: {}", failure.summary);
                        self.notice_modal = Some((
                            "Vision LLM Character Analysis Failed".to_owned(),
                            format!("{}\n\n{}", failure.summary, failure.details),
                        ));
                    }
                }
                true
            }
            AppEvent::CharacterTurnaroundSplitFinished {
                project_root,
                work_item_id,
                seed,
                result,
            } => {
                let is_active = self
                    .active_project
                    .as_ref()
                    .is_some_and(|h| h.root == project_root);
                if !is_active {
                    return false;
                }
                match result {
                    Ok(panels) => {
                        self.flush_active_editor_into_project();
                        let mut recorded = 0usize;
                        let mut auto_score = false;
                        if let Some(handle) = self.active_project.as_mut()
                            && let Some(wi_idx) = handle
                                .project
                                .work_items
                                .iter()
                                .position(|w| w.id == work_item_id)
                        {
                            let folder_id = handle.project.work_items[wi_idx]
                                .tuning
                                .character_dataset
                                .output_folder_id
                                .clone();
                            let char_name = handle.project.work_items[wi_idx]
                                .tuning
                                .character_dataset
                                .character_name
                                .clone();
                            auto_score = handle.project.work_items[wi_idx]
                                .tuning
                                .character_dataset
                                .auto_score_after_run;
                            let snap_base = handle.project.work_items[wi_idx].clone();
                            for panel in panels {
                                let mut panel_item = snap_base.clone();
                                panel_item.kind = crate::project::WorkItemKind::ImageGenerate;
                                panel_item.tuning.character_dataset =
                                    crate::project::CharacterDatasetConfig::default();
                                panel_item.tuning.width = panel.width;
                                panel_item.tuning.height = panel.height;
                                panel_item.tuning.seed = seed;
                                let shot_label = handle.project.work_items[wi_idx]
                                    .tuning
                                    .character_dataset
                                    .shots
                                    .iter()
                                    .find(|s| s.id == panel.shot_id)
                                    .map(|s| s.label.clone())
                                    .unwrap_or_else(|| panel.shot_id.clone());
                                let disp = Some(format!("{char_name} — {shot_label}"));
                                let rec = handle.project.record_output_into_folder(
                                    panel.rel_path.clone(),
                                    panel.size_bytes,
                                    panel_item,
                                    Vec::new(),
                                    Vec::new(),
                                    disp,
                                    folder_id.as_deref(),
                                );
                                handle.project.work_items[wi_idx]
                                    .tuning
                                    .character_dataset
                                    .record_candidate(&panel.shot_id, rec.id, panel.rel_path, seed);
                                recorded += 1;
                            }
                        }
                        if recorded > 0 {
                            self.sync_json_editor_if_clean();
                            self.mark_project_dirty();
                            self.spawn_save_project_inner(true);
                        }
                        self.spawn_scan_project_files();
                        self.status_text = format!(
                            "Auto-split 2x2 turnaround sheet into {recorded} Stage 1 anchor image(s)"
                        );
                        if auto_score && recorded > 0 {
                            if self.queue_running {
                                self.pending_character_autoscore
                                    .insert((project_root, work_item_id));
                            } else {
                                self.spawn_auto_score_character_dataset(work_item_id);
                            }
                        }
                    }
                    Err(err) => {
                        self.status_text = format!("Turnaround 2x2 auto-split failed: {err}");
                    }
                }
                true
            }
            AppEvent::CharacterShotsTailored {
                project_root,
                work_item_id,
                result,
            } => {
                self.on_demand_gpu_task = None;
                self.on_demand_gpu_cancel = None;
                let is_active = self
                    .active_project
                    .as_ref()
                    .is_some_and(|h| h.root == project_root);
                if !is_active {
                    return true;
                }
                match result {
                    Ok(patches) => {
                        self.flush_active_editor_into_project();
                        let mut applied = 0usize;
                        if let Some(handle) = self.active_project.as_mut()
                            && let Some(wi) = handle
                                .project
                                .work_items
                                .iter_mut()
                                .find(|w| w.id == work_item_id)
                        {
                            let by_id: std::collections::HashMap<
                                &str,
                                &crate::prompt_expand::TailoredShotPatch,
                            > = patches.iter().map(|p| (p.id.as_str(), p)).collect();
                            for shot in &mut wi.tuning.character_dataset.shots {
                                if let Some(patch) = by_id.get(shot.id.as_str()) {
                                    shot.prompt_body = patch.prompt_body.clone();
                                    if !patch.caption_template.is_empty() {
                                        shot.caption_template = patch.caption_template.clone();
                                    }
                                    if !wi.tuning.character_dataset.keep_signature_outfit
                                        && !patch.outfit_hint.is_empty()
                                    {
                                        shot.outfit_hint = patch.outfit_hint.clone();
                                    }
                                    applied += 1;
                                }
                            }
                            if applied > 0 {
                                wi.tuning.character_dataset.pack_size =
                                    crate::project::CharacterPackSize::Custom;
                                let s2_count = wi.tuning.character_dataset.stage2_shot_count();
                                if s2_count > 0 {
                                    wi.tuning.character_dataset.custom_shot_count =
                                        (s2_count as u32).clamp(8, 64);
                                }
                            }
                        }
                        if applied > 0 {
                            self.sync_json_editor_if_clean();
                            self.mark_project_dirty();
                            self.spawn_save_project_inner(true);
                        }
                        self.status_text =
                            format!("Tailored {applied} Stage 2 character shot(s) via Local LLM");
                    }
                    Err(failure) => {
                        self.status_text =
                            format!("Shot-list theme tailoring failed: {}", failure.summary);
                        self.notice_modal = Some((
                            "Local LLM Shot Tailoring Failed".to_owned(),
                            format!("{}\n\n{}", failure.summary, failure.details),
                        ));
                    }
                }
                true
            }
            AppEvent::CharacterFacesPolished {
                project_root,
                work_item_id,
                result,
            } => {
                self.on_demand_gpu_task = None;
                self.on_demand_gpu_cancel = None;
                let is_active = self
                    .active_project
                    .as_ref()
                    .is_some_and(|h| h.root == project_root);
                if !is_active {
                    return true;
                }
                match result {
                    Ok(report) => {
                        self.flush_active_editor_into_project();
                        let polished_count = report.polished.len();
                        let mut auto_score = false;
                        if let Some(handle) = self.active_project.as_mut()
                            && let Some(wi_idx) = handle
                                .project
                                .work_items
                                .iter()
                                .position(|w| w.id == work_item_id)
                        {
                            auto_score = handle.project.work_items[wi_idx]
                                .tuning
                                .character_dataset
                                .auto_score_after_run;
                            let folder_id = handle.project.work_items[wi_idx]
                                .tuning
                                .character_dataset
                                .output_folder_id
                                .clone();
                            let base_snap = handle.project.work_items[wi_idx].clone();
                            for entry in &report.polished {
                                let mut snap = base_snap.clone();
                                snap.kind = crate::project::WorkItemKind::ImageGenerate;
                                snap.tuning.character_dataset =
                                    crate::project::CharacterDatasetConfig::default();
                                let disp = Some(format!(
                                    "{} · polished ({}px)",
                                    base_snap.name, entry.face_px
                                ));
                                let rec = handle.project.record_output_into_folder(
                                    entry.new_rel_path.clone(),
                                    entry.size_bytes,
                                    snap,
                                    Vec::new(),
                                    Vec::new(),
                                    disp,
                                    folder_id.as_deref(),
                                );
                                for cands in handle.project.work_items[wi_idx]
                                    .tuning
                                    .character_dataset
                                    .candidates
                                    .values_mut()
                                {
                                    for c in cands.iter_mut() {
                                        if c.output_id == entry.output_id {
                                            c.output_id = rec.id.clone();
                                            c.rel_path = entry.new_rel_path.clone();
                                            c.polished = true;
                                            c.identity_score = None;
                                            c.vision_score = None;
                                            c.vision_note = None;
                                            c.scored_engine = None;
                                        }
                                    }
                                }
                                for inspected_oid in
                                    self.inspected_character_candidates.values_mut()
                                {
                                    if *inspected_oid == entry.output_id {
                                        *inspected_oid = rec.id.clone();
                                    }
                                }
                            }
                        }
                        if polished_count > 0 {
                            self.sync_json_editor_if_clean();
                            self.mark_project_dirty();
                            self.spawn_save_project_inner(true);
                        }
                        self.spawn_scan_project_files();
                        self.status_text = if polished_count > 0 {
                            format!(
                                "Polished {polished_count} small-face shot(s) via {} ({} skipped)",
                                report.engine, report.skipped
                            )
                        } else if let Some(warn) = report.warnings.first() {
                            format!("Small-face polish note: {warn}")
                        } else {
                            format!(
                                "Small-face polish complete: no shots needed polishing ({} checked)",
                                report.skipped
                            )
                        };
                        if auto_score && polished_count > 0 {
                            if self.queue_running {
                                self.pending_character_autoscore
                                    .insert((project_root, work_item_id));
                            } else {
                                self.spawn_auto_score_character_dataset(work_item_id);
                            }
                        }
                    }
                    Err(err) => {
                        self.status_text = format!("Small-face polish failed: {err}");
                    }
                }
                true
            }
            AppEvent::StoryCharacterSynthesized {
                project_root,
                story_work_item_id,
                llm_model_id,
                result,
            } => {
                self.on_demand_gpu_task = None;
                self.on_demand_gpu_cancel = None;
                let is_active = self
                    .active_project
                    .as_ref()
                    .is_some_and(|h| h.root == project_root);
                if !is_active {
                    return true;
                }
                match result {
                    Ok(synthesis) => {
                        self.flush_active_editor_into_project();
                        let best_char_model = self.best_cached_character_model();
                        let mut outcome_msg: Option<String> = None;
                        if let Some(handle) = self.active_project.as_mut()
                            && let Some(story_idx) = handle
                                .project
                                .work_items
                                .iter()
                                .position(|w| w.id == story_work_item_id)
                        {
                            let story_name = handle.project.work_items[story_idx].name.clone();
                            let story_hero_inputs: Vec<WorkInput> = handle.project.work_items
                                [story_idx]
                                .inputs
                                .iter()
                                .filter(|inp| {
                                    matches!(
                                        inp.role(),
                                        crate::project::InputRole::Reference
                                            | crate::project::InputRole::Anchor
                                    )
                                })
                                .cloned()
                                .collect();
                            let story_cfg_snapshot =
                                handle.project.work_items[story_idx].tuning.story.clone();

                            // Store extracted profile, editable hero prompt, and fallback telemetry on Story.
                            {
                                let st = &mut handle.project.work_items[story_idx].tuning.story;
                                if !synthesis.profile.hero_portrait_prompt.trim().is_empty() {
                                    st.hero_portrait_prompt =
                                        synthesis.profile.hero_portrait_prompt.clone();
                                }
                                st.extracted_profile = Some(synthesis.profile.clone());
                                st.last_summary = Some(crate::project::StoryGenerationSummary {
                                    synthesized_shots: synthesis.synthesized_shots,
                                    fallback_shots: synthesis.fallback_shots,
                                    defaulted_fields: synthesis.defaulted_fields.clone(),
                                    llm_model_id: llm_model_id.clone(),
                                });
                            }

                            // 1:1 linked CharacterDataset: update if it still exists, otherwise create new.
                            let existing_char_id = story_cfg_snapshot
                                .linked_character_work_item_id
                                .as_deref()
                                .filter(|cid| {
                                    handle.project.work_items.iter().any(|w| {
                                        w.id == *cid
                                            && w.kind
                                                == crate::project::WorkItemKind::CharacterDataset
                                    })
                                })
                                .map(str::to_owned);

                            let (char_label, was_updated) = if let Some(cid) = existing_char_id {
                                let mut label = String::new();
                                if let Some(char_wi) =
                                    handle.project.work_items.iter_mut().find(|w| w.id == cid)
                                {
                                    crate::project::apply_story_synthesis_to_character(
                                        &mut char_wi.tuning.character_dataset,
                                        &story_cfg_snapshot,
                                        &story_work_item_id,
                                        &story_name,
                                        &synthesis,
                                    );
                                    for inp in &story_hero_inputs {
                                        if !char_wi.inputs.contains(inp) {
                                            char_wi.inputs.push(inp.clone());
                                        }
                                    }
                                    label = char_wi.name.clone();
                                }
                                (label, true)
                            } else {
                                let char_id = handle.project.next_work_item_id("char");
                                let char_cfg = crate::project::build_character_config_from_story(
                                    &story_cfg_snapshot,
                                    &story_work_item_id,
                                    &story_name,
                                    &synthesis,
                                );
                                let base_name = if char_cfg.character_name.trim().is_empty() {
                                    "Character".to_owned()
                                } else {
                                    char_cfg.character_name.trim().to_owned()
                                };
                                let (label, out_path) =
                                    handle.project.next_unique_work_item_name_and_path(
                                        Some(&handle.root),
                                        &base_name,
                                        "png",
                                    );
                                let mut char_wi = crate::project::WorkItem::new_character_dataset(
                                    char_id.clone(),
                                    label.clone(),
                                );
                                char_wi.output_path = out_path;
                                char_wi.tuning.character_dataset = char_cfg;
                                if let Some((repo_id, det)) = best_char_model {
                                    char_wi.select_model(repo_id, det);
                                }
                                char_wi.inputs = story_hero_inputs;
                                handle.project.work_items.push(char_wi);
                                handle.project.work_items[story_idx]
                                    .tuning
                                    .story
                                    .linked_character_work_item_id = Some(char_id);
                                (label, false)
                            };

                            let total = synthesis.synthesized_shots + synthesis.fallback_shots;
                            let verb = if was_updated { "Updated" } else { "Created" };
                            let fb_note = if synthesis.fallback_shots > 0 {
                                format!(" ({} default fallback)", synthesis.fallback_shots)
                            } else {
                                String::new()
                            };
                            outcome_msg = Some(format!(
                                "{verb} Character '{char_label}' with {}/{total} story shots{fb_note}",
                                synthesis.synthesized_shots
                            ));
                        }
                        if let Some(msg) = outcome_msg {
                            self.sync_simple_edits_from_selection();
                            self.sync_json_editor_if_clean();
                            self.mark_project_dirty();
                            self.spawn_save_project_inner(true);
                            self.status_text = msg;
                        }
                    }
                    Err(failure) => {
                        self.status_text =
                            format!("Story Character synthesis failed: {}", failure.summary);
                        self.notice_modal = Some((
                            "Story Character Synthesis Failed".to_owned(),
                            format!("{}\n\n{}", failure.summary, failure.details),
                        ));
                    }
                }
                true
            }
            AppEvent::StoryProseImported {
                project_root,
                work_item_id,
                result,
            } => {
                let is_active = self
                    .active_project
                    .as_ref()
                    .is_some_and(|h| h.root == project_root);
                if !is_active {
                    return true;
                }
                match result {
                    Ok((fname, prose)) => {
                        self.flush_active_editor_into_project();
                        let mut updated = false;
                        if let Some(handle) = self.active_project.as_mut()
                            && let Some(wi) = handle
                                .project
                                .work_items
                                .iter_mut()
                                .find(|w| w.id == work_item_id)
                        {
                            wi.tuning.story.prose = prose;
                            updated = true;
                        }
                        if updated {
                            self.sync_simple_edits_from_selection();
                            self.sync_json_editor_if_clean();
                            self.mark_project_dirty();
                            self.spawn_save_project_inner(true);
                            self.status_text = format!("Loaded story prose from '{fname}'");
                        }
                    }
                    Err(err) => {
                        self.status_text = format!("Failed importing story prose: {err}");
                    }
                }
                true
            }
            AppEvent::ConceptTagReferenceImported {
                project_root,
                work_item_id,
                tag_id,
                result,
            } => {
                let is_active = self
                    .active_project
                    .as_ref()
                    .is_some_and(|h| h.root == project_root);
                if !is_active {
                    return true;
                }
                match result {
                    Ok(rel_path) => {
                        self.flush_active_editor_into_project();
                        let mut updated = false;
                        if let Some(handle) = self.active_project.as_mut()
                            && let Some(wi) = handle
                                .project
                                .work_items
                                .iter_mut()
                                .find(|w| w.id == work_item_id)
                            && let Some(tag) = wi
                                .tuning
                                .character_dataset
                                .concept_tags
                                .iter_mut()
                                .find(|t| t.id == tag_id)
                        {
                            tag.reference_input = Some(WorkInput::AssetFile {
                                path: rel_path.clone(),
                                role: crate::project::InputRole::Reference,
                            });
                            updated = true;
                        }
                        if updated {
                            self.spawn_scan_project_files();
                            self.sync_json_editor_if_clean();
                            self.mark_project_dirty();
                            self.spawn_save_project_inner(true);
                            self.status_text = format!("Attached concept reference '{rel_path}'");
                        }
                    }
                    Err(err) => {
                        self.status_text = format!("Failed importing concept reference: {err}");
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
}
