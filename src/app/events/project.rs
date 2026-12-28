use super::*;

impl State {
    pub(super) fn apply_project_event(&mut self, event: AppEvent) -> bool {
        match event {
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
            _ => unreachable!("non-project AppEvent routed to apply_project_event"),
        }
    }
}
