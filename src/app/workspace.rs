use std::path::{Path, PathBuf};
use std::time::Duration;

use rune::{FileDialogOptions, Key, KeyEvent, TextEdit, Tx};

use crate::bundle;
use crate::config::RestoreBehavior;
use crate::project::{
    self, InputRole, OrganizedEntry, ProjectHandle, SECTION_ROOT_KEY, TreeSectionKind, WorkInput,
    WorkItem, WorkItemKind,
};
use crate::queue::WorkItemRunState;
use crate::workspace::{
    self, ConfigEditMode, ExecutionReport, PreviewContent, ProjectFilesSnapshot, TreeNavNode,
    TreeSelection,
};
use crate::{
    ActiveRenameTarget, AppEvent, DeleteAssetConfirmState, DeleteFolderConfirmState,
    DeleteMultiConfirmState, DeleteOutputConfirmState, DeleteWorkItemConfirmState, LigmaDragItem,
    ModelChangeConfirmState, RenameOutputSource, RestoreOutputModalState, SimpleAudioTuningEdits,
    SimpleSystemEdits, SimpleTuningEdits, State, reveal_path_in_os_file_manager,
    slugify_folder_name,
};

pub(crate) type OutputCatalogEntry = (String, String, Option<String>, Option<u64>);
pub(crate) type OutputCatalogMap = std::collections::BTreeMap<String, OutputCatalogEntry>;

impl State {
    pub(crate) fn mark_project_dirty(&mut self) {
        if self.active_project.is_none() {
            return;
        }
        self.project_dirty = true;
        self.schedule_autosave();
    }

    pub(crate) fn schedule_autosave(&mut self) {
        if !self.config.autosave_enabled || self.active_project.is_none() {
            return;
        }
        self.autosave_gen = self.autosave_gen.wrapping_add(1);
        let delay = Duration::from_secs(self.config.autosave_interval_secs.clamp(5, 3600));
        self.autosave_deadline = Some(std::time::Instant::now() + delay);
        // Coalesce timers so keystrokes never spawn more than one sleeping autosave task.
        if !self.autosave_timer_active {
            self.spawn_autosave_timer(delay);
        }
    }

    pub(crate) fn spawn_autosave_timer(&mut self, delay: Duration) {
        let Some(waker) = self.waker.clone() else {
            return;
        };
        self.autosave_timer_active = true;
        let epoch = self.autosave_gen;
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("project-autosave-timer", move || {
            std::thread::sleep(delay);
            let _ = tx.send(AppEvent::AutosaveTick(epoch));
            waker();
        });
    }

    pub(crate) fn spawn_save_project(&mut self) {
        self.spawn_save_project_inner(false);
    }

    pub(crate) fn spawn_save_project_inner(&mut self, autosave: bool) {
        // Flush any in-flight prompt or simple-mode edits before writing to disk (#7, #18).
        self.flush_active_editor_into_project();
        let Some(handle) = self.active_project.clone() else {
            if !autosave {
                self.status_text = "No active project to save".to_owned();
            }
            return;
        };
        self.project_dirty = false;
        let Some(waker) = self.waker.clone() else {
            return;
        };
        if autosave {
            self.autosave_in_flight = true;
        } else {
            self.status_text = format!("Saving project '{}'...", handle.project.name);
        }
        let tx = self.event_tx.clone();
        let name = handle.project.name.clone();
        static PROJECT_SAVE_GEN: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(1);
        let save_gen = PROJECT_SAVE_GEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let _ = rune::task::spawn("project-save", move || {
            let res = handle
                .project
                .save_with_generation(&handle.root, save_gen)
                .map(|()| name)
                .map_err(|e| e.to_string());
            let _ = tx.send(AppEvent::ProjectSaved {
                autosave,
                result: res,
            });
            waker();
        });
    }

    pub(crate) fn take_dirty_outgoing_project(&mut self) -> Option<ProjectHandle> {
        self.flush_active_editor_into_project();
        if self.project_dirty {
            self.project_dirty = false;
            self.active_project.clone()
        } else {
            None
        }
    }

    pub(crate) fn reset_project_scoped_state(&mut self) {
        self.clear_media_preview();
        self.tree_selection = TreeSelection::SystemConfig;
        self.tree_nav_focus = None;
        self.selected_assets.clear();
        self.selected_outputs.clear();
        self.asset_selection_anchor = None;
        self.output_selection_anchor = None;
        self.queue_new_folder_creating = false;
        self.queue_new_folder_edit = TextEdit::default();
        self.queue_new_folder_error = None;
        self.editor_text = TextEdit::default();
        self.last_synced_editor_text.clear();
        self.editor_error = None;
        self.prompt_file_loaded_text.clear();
        self.report_text_edit = TextEdit::default();
        self.simple_sys = SimpleSystemEdits::from_system(&crate::project::SystemConfig::default());
        self.simple_tuning = SimpleTuningEdits::default();
        self.simple_audio_tuning = SimpleAudioTuningEdits::default();
        self.expanded_items.clear();
        self.expanded_prompt_sections.clear();
        self.expanded_audio_sections.clear();
        self.expanded_audio_prompt_sections.clear();
        self.preview = PreviewContent::Empty;
        self.pending_preview_path = None;
        self.preview_image_lru.clear();
        self.context_menu = None;
        self.open_dropdown = None;
        self.drag_hover_target = None;
        self.cancel_active_rename();
        self.preflight_modal = None;
        self.delete_project_confirm = None;
        self.delete_work_item_confirm = None;
        self.delete_output_confirm = None;
        self.delete_asset_confirm = None;
        self.delete_folder_confirm = None;
        self.delete_multi_confirm = None;
        self.delete_unlinked_outputs_confirm = None;
        self.model_change_confirm = None;
        self.restore_output_modal = None;
        self.variations_modal = None;
        self.expanded_character_shot_id = None;
        self.inspected_character_candidates.clear();
        self.project_files = ProjectFilesSnapshot::default();
        self.project_dirty = false;
    }

    pub(crate) fn show_report_preview(&mut self, report: crate::workspace::ExecutionReport) {
        self.report_text_edit = TextEdit::new(report.formatted_text());
        self.preview = PreviewContent::Report(report);
    }

    pub(crate) fn activate_project(&mut self, handle: ProjectHandle, action: &str) {
        let name = handle.project.name.clone();
        let root = handle.root.clone();
        let first_sel = handle
            .project
            .work_items
            .first()
            .map(|w| TreeSelection::WorkItemPrompt(w.id.clone()))
            .unwrap_or(TreeSelection::SystemConfig);
        self.reset_project_scoped_state();
        for wi in &handle.project.work_items {
            if wi.expand_prompt {
                self.expanded_prompt_sections.insert(wi.id.clone());
            }
            if wi.audio.expand_prompt {
                self.expanded_audio_prompt_sections.insert(wi.id.clone());
            }
        }
        if let Some(first) = handle.project.work_items.first() {
            self.expanded_items.insert(first.id.clone());
        }
        self.work_item_states.clear();
        self.work_item_reports.clear();
        // Preserve in-flight queue bookkeeping while local or remote jobs are still running so
        // switching A -> B -> A retains step->source ID normalization, variation tracking,
        // provenance GC protection, and live work-item badges.
        if self.active_local_job_id.is_none() {
            self.active_variation_runs.clear();
            self.active_local_project_root = None;
            self.active_local_steps.clear();
            self.active_local_output_folder_id = None;
        }
        if !self.queue_running {
            self.active_queue_source_map.clear();
            self.active_queue_snapshots.clear();
            self.active_character_shot_map.clear();
        }
        self.failed_queue_snapshots.clear();
        self.completed_queue_outputs.clear();
        self.deferred_lan_queue_ids.clear();
        self.config.link_project(name.clone(), root.clone());
        self.config.last_project_path = Some(root);
        self.sync_settings_edits();
        self.active_project = Some(handle);
        self.restore_inflight_work_item_states_for_active_project();
        self.sync_remote_monitor_targets();
        self.select_tree_node(first_sel);
        self.status_text = format!("{action} project: {name}");
        self.spawn_scan_project_files();
        self.spawn_save_config();
        self.maybe_reattach_pending_remote_job();
    }

    pub(crate) fn spawn_scan_project_files(&mut self) {
        let Some(handle) = self.active_project.clone() else {
            return;
        };
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("project-files-scan", move || {
            let snap = ProjectFilesSnapshot::scan(&handle.root, &handle.project);
            let _ = tx.send(AppEvent::ProjectFilesScanned {
                project_root: handle.root,
                snapshot: snap,
            });
            waker();
        });
    }

    pub(crate) fn sync_simple_edits_from_selection(&mut self) {
        let Some(handle) = &self.active_project else {
            return;
        };
        match &self.tree_selection {
            TreeSelection::SystemConfig => {
                self.simple_sys = SimpleSystemEdits::from_system(&handle.project.system);
            }
            TreeSelection::WorkItemConfig(id) => {
                if let Some(item) = handle.project.work_items.iter().find(|w| w.id == *id) {
                    self.simple_tuning = SimpleTuningEdits::from_item(item);
                }
            }
            TreeSelection::WorkItemAudioConfig(id) => {
                if let Some(item) = handle.project.work_items.iter().find(|w| w.id == *id) {
                    self.simple_audio_tuning = SimpleAudioTuningEdits::from_audio(&item.audio);
                }
            }
            _ => {}
        }
    }

    /// Syncs Simple Tuning edits without rebuilding `TextEdit`s whose trimmed value already
    /// matches the model, preserving cursor/selection/trailing whitespace while typing.
    pub(crate) fn sync_simple_edits_from_selection_preserving(&mut self) {
        let Some(handle) = &self.active_project else {
            return;
        };
        match &self.tree_selection {
            TreeSelection::WorkItemConfig(id) => {
                if let Some(item) = handle.project.work_items.iter().find(|w| w.id == *id) {
                    self.simple_tuning.sync_from_item_preserving_edits(item);
                }
            }
            _ => self.sync_simple_edits_from_selection(),
        }
    }

    pub(crate) fn sync_json_editor_from_selection(&mut self) {
        if let Some(handle) = &self.active_project
            && let Some(text) =
                workspace::serialize_selection_for_editor(&handle.project, &self.tree_selection)
        {
            self.last_synced_editor_text = text.clone();
            self.editor_text = TextEdit::new(&text);
        }
    }

    /// Refreshes `editor_text` from the live project only when the user does not have uncommitted
    /// edits in Advanced JSON mode.
    pub(crate) fn sync_json_editor_if_clean(&mut self) {
        let editing_dirty_advanced_json = self.tree_selection.supports_simple_mode()
            && self.editor_config_mode == ConfigEditMode::Advanced
            && self.editor_text.text != self.last_synced_editor_text;
        if !editing_dirty_advanced_json {
            self.sync_json_editor_from_selection();
        }
    }

    pub(crate) fn flush_simple_edits_into_project(
        &mut self,
        report_error: bool,
    ) -> Result<(), String> {
        if self.editor_config_mode != ConfigEditMode::Simple {
            return Ok(());
        }
        let Some(handle) = self.active_project.as_mut() else {
            return Ok(());
        };
        let mut changed = false;
        let res = match &self.tree_selection {
            TreeSelection::SystemConfig => {
                let mut candidate = handle.project.system.clone();
                self.simple_sys.apply_to(&mut candidate).map(|()| {
                    if candidate != handle.project.system {
                        handle.project.system = candidate;
                        changed = true;
                    }
                })
            }
            TreeSelection::WorkItemConfig(id) => {
                let mut candidate = handle.project.clone();
                if let Some(item) = candidate.work_items.iter_mut().find(|w| w.id == *id) {
                    self.simple_tuning.apply_to(item)?;
                    candidate.validate().map_err(|e| e.to_string())?;
                    if candidate != handle.project {
                        handle.project = candidate;
                        changed = true;
                    }
                    Ok(())
                } else {
                    Ok(())
                }
            }
            TreeSelection::WorkItemAudioConfig(id) => {
                let mut candidate = handle.project.clone();
                if let Some(item) = candidate.work_items.iter_mut().find(|w| w.id == *id) {
                    self.simple_audio_tuning.apply_to(&mut item.audio)?;
                    candidate.validate().map_err(|e| e.to_string())?;
                    if candidate != handle.project {
                        handle.project = candidate;
                        changed = true;
                    }
                    Ok(())
                } else {
                    Ok(())
                }
            }
            _ => Ok(()),
        };
        if let Err(err) = res {
            if report_error {
                self.editor_error = Some(err.clone());
            }
            return Err(err);
        }
        self.editor_error = None;
        if changed {
            self.mark_project_dirty();
        }
        Ok(())
    }

    pub(crate) fn set_editor_config_mode(&mut self, mode: ConfigEditMode) {
        if self.editor_config_mode == mode {
            return;
        }
        self.open_dropdown = None;
        if mode == ConfigEditMode::Advanced {
            // Flush current simple edits so the JSON view reflects any unapplied simple inputs.
            let _ = self.flush_simple_edits_into_project(false);
            self.sync_json_editor_from_selection();
        } else {
            // If switching back to Simple from Advanced, try parsing any valid JSON edits first.
            if let Some(handle) = self.active_project.as_mut() {
                let _ = workspace::apply_editor_text(
                    &mut handle.project,
                    &self.tree_selection,
                    &self.editor_text.text,
                );
            }
            self.sync_simple_edits_from_selection();
        }
        self.editor_error = None;
        self.editor_config_mode = mode;
    }

    pub(crate) fn select_tree_node_with_nav(&mut self, sel: TreeSelection, nav: TreeNavNode) {
        self.select_tree_node(sel);
        self.tree_nav_focus = Some(nav);
    }

    pub(crate) fn select_tree_node(&mut self, sel: TreeSelection) {
        // Persist in-flight prompt, prompt-file, or simple form edits before switching selection (#7, #18).
        let prev_sel = self.tree_selection.clone();
        self.flush_active_editor_into_project();
        if matches!(prev_sel, TreeSelection::PromptFile(_)) && self.project_dirty {
            self.save_active_prompt_file();
        } else if self.project_dirty {
            self.spawn_save_project_inner(true);
        }
        self.editor_error = None;
        self.open_dropdown = None;
        self.context_menu = None;
        self.cancel_active_rename();
        if prev_sel.work_item_id() != sel.work_item_id() {
            self.expanded_character_shot_id = None;
        }
        self.tree_selection = sel.clone();
        self.tree_nav_focus = TreeNavNode::from_selection(&sel);

        let editor_and_preview = self.active_project.as_ref().and_then(|handle| {
            let text = workspace::serialize_selection_for_editor(&handle.project, &sel)?;
            let out_path = sel.work_item_id().and_then(|id| {
                handle
                    .project
                    .latest_output_for_work_item(id)
                    .map(|r| r.path.clone())
                    .or_else(|| {
                        handle
                            .project
                            .work_items
                            .iter()
                            .find(|w| w.id == id)
                            .map(|w| w.output_path.clone())
                    })
            });
            Some((text, out_path))
        });

        if let Some((text, out_path)) = editor_and_preview {
            self.last_synced_editor_text = text.clone();
            self.editor_text = TextEdit::new(&text);
            self.sync_simple_edits_from_selection();
            if !matches!(
                sel,
                TreeSelection::WorkItemInput { .. } | TreeSelection::WorkItemAudioInput { .. }
            ) {
                if let Some(id) = sel.work_item_id() {
                    if let Some(report_key) = self.report_key_for_work_item(id)
                        && let Some(report) = self.work_item_reports.get(&report_key).cloned()
                    {
                        self.show_report_preview(report);
                        return;
                    }
                    if let Some(out) = out_path {
                        self.spawn_load_preview(out);
                    }
                }
                return;
            }
        }
        if let Some(handle) = self.active_project.clone() {
            let is_audio_sel = matches!(sel, TreeSelection::WorkItemAudioInput { .. });
            match sel {
                TreeSelection::WorkItemInput {
                    work_item_id,
                    input_idx,
                }
                | TreeSelection::WorkItemAudioInput {
                    work_item_id,
                    input_idx,
                } => {
                    if let Some(item) = handle
                        .project
                        .work_items
                        .iter()
                        .find(|w| w.id == work_item_id)
                        && let Some(inp) = if is_audio_sel {
                            item.audio.inputs.get(input_idx)
                        } else {
                            item.inputs.get(input_idx)
                        }
                    {
                        match inp {
                            WorkInput::AssetFile { path, .. } => {
                                self.spawn_load_preview(path.clone());
                            }
                            WorkInput::OutputRef { output_id, .. } => {
                                if let Some(rec) = handle.project.output_record_by_id(output_id) {
                                    let rel = rec.path.clone();
                                    self.spawn_load_preview(rel);
                                } else {
                                    self.preview =
                                        PreviewContent::Missing(format!("output ({output_id})"));
                                }
                            }
                            WorkInput::WorkItemOutput {
                                work_item_id: up_id,
                                ..
                            } => {
                                let up_name = handle
                                    .project
                                    .work_items
                                    .iter()
                                    .find(|w| w.id == *up_id)
                                    .map(|w| w.name.clone())
                                    .unwrap_or_else(|| up_id.clone());
                                let candidate_rel = handle
                                    .project
                                    .latest_output_for_work_item(up_id)
                                    .map(|r| r.path.clone())
                                    .or_else(|| {
                                        handle
                                            .project
                                            .work_items
                                            .iter()
                                            .find(|w| w.id == *up_id)
                                            .map(|w| w.output_path.clone())
                                    })
                                    .unwrap_or_default();
                                let exists = !candidate_rel.is_empty()
                                    && (self.project_files.file_sizes.contains_key(&candidate_rel)
                                        || handle.root.join(&candidate_rel).is_file());
                                if exists {
                                    self.spawn_load_preview(candidate_rel);
                                } else {
                                    self.preview = PreviewContent::PendingUpstream {
                                        upstream_name: up_name,
                                        expected_path: candidate_rel,
                                    };
                                }
                            }
                        }
                    }
                }
                TreeSelection::PromptFile(rel) => {
                    self.spawn_load_prompt_file(rel);
                }
                TreeSelection::AssetFile(rel) | TreeSelection::OutputFile(rel) => {
                    self.spawn_load_preview(rel);
                }
                _ => {}
            }
        }
    }

    pub(crate) fn open_reference_file_picker(&mut self, work_item_id: String, tx: &mut Tx) {
        let Some(handle) = &self.active_project else {
            return;
        };
        let wi_meta = handle
            .project
            .work_items
            .iter()
            .find(|w| w.id == work_item_id)
            .map(|w| (w.kind, w.is_video_post_process()));
        let filters = match wi_meta {
            Some((WorkItemKind::VideoConcat, _)) | Some((_, true)) => vec![(
                "Videos".to_owned(),
                vec![
                    "mp4".to_owned(),
                    "mov".to_owned(),
                    "mkv".to_owned(),
                    "webm".to_owned(),
                    "avi".to_owned(),
                    "m4v".to_owned(),
                ],
            )],
            Some((WorkItemKind::AudioGenerate, _)) => vec![(
                "Audio & Video".to_owned(),
                vec![
                    "wav".to_owned(),
                    "mp3".to_owned(),
                    "flac".to_owned(),
                    "ogg".to_owned(),
                    "m4a".to_owned(),
                    "mp4".to_owned(),
                    "mov".to_owned(),
                    "mkv".to_owned(),
                    "webm".to_owned(),
                ],
            )],
            _ => vec![(
                "Images".to_owned(),
                vec![
                    "png".to_owned(),
                    "jpg".to_owned(),
                    "jpeg".to_owned(),
                    "webp".to_owned(),
                ],
            )],
        };
        let opts = FileDialogOptions {
            title: "Select reference file(s) to copy into project".to_owned(),
            directory: Some(handle.root.join(&handle.project.assets_dir)),
            filters,
            ..FileDialogOptions::default()
        };
        tx.open_files::<State>(opts, move |s, result, _tx| match result {
            Ok(Some(paths)) if !paths.is_empty() => {
                s.spawn_import_reference_files(work_item_id.clone(), paths);
            }
            Ok(_) => {}
            Err(err) => {
                s.status_text = format!("File picker unavailable: {err}");
            }
        });
    }

    pub(crate) fn open_concept_tag_reference_file_picker(
        &mut self,
        work_item_id: String,
        tag_id: String,
        tx: &mut Tx,
    ) {
        let Some(handle) = &self.active_project else {
            return;
        };
        let opts = FileDialogOptions {
            title: "Select a reference photo for this signature concept tag".to_owned(),
            directory: Some(handle.root.join(&handle.project.assets_dir)),
            filters: vec![(
                "Images".to_owned(),
                vec![
                    "png".to_owned(),
                    "jpg".to_owned(),
                    "jpeg".to_owned(),
                    "webp".to_owned(),
                ],
            )],
            ..FileDialogOptions::default()
        };
        tx.open_file::<State>(opts, move |s, result, _tx| match result {
            Ok(Some(path)) => {
                s.spawn_import_concept_tag_reference_file(
                    work_item_id.clone(),
                    tag_id.clone(),
                    path,
                );
            }
            Ok(_) => {}
            Err(err) => {
                s.status_text = format!("File picker unavailable: {err}");
            }
        });
    }

    pub(crate) fn spawn_import_concept_tag_reference_file(
        &mut self,
        work_item_id: String,
        tag_id: String,
        path: PathBuf,
    ) {
        let Some(handle) = self.active_project.as_ref() else {
            return;
        };
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let project_root = handle.root.clone();
        let assets_dir = handle.project.assets_dir.clone();
        let tx = self.event_tx.clone();
        self.status_text = "Importing concept tag reference photo...".to_owned();
        let _ = rune::task::spawn("concept-tag-import-ref", move || {
            let result = project::import_asset_file(&project_root, &assets_dir, &path)
                .map_err(|e| e.to_string());
            let _ = tx.send(AppEvent::ConceptTagReferenceImported {
                project_root,
                work_item_id,
                tag_id,
                result,
            });
            waker();
        });
    }

    pub(crate) fn open_story_prose_file_picker(&mut self, work_item_id: String, tx: &mut Tx) {
        let Some(handle) = &self.active_project else {
            return;
        };
        let opts = FileDialogOptions {
            title: "Select a story text or markdown file to load".to_owned(),
            directory: Some(handle.root.join(&handle.project.prompts_dir)),
            filters: vec![(
                "Text & Markdown".to_owned(),
                vec!["txt".to_owned(), "md".to_owned()],
            )],
            ..FileDialogOptions::default()
        };
        tx.open_file::<State>(opts, move |s, result, _tx| match result {
            Ok(Some(path)) => {
                s.spawn_import_story_prose_file(work_item_id.clone(), path);
            }
            Ok(_) => {}
            Err(err) => {
                s.status_text = format!("File picker unavailable: {err}");
            }
        });
    }

    pub(crate) fn spawn_import_story_prose_file(&mut self, work_item_id: String, path: PathBuf) {
        let Some(handle) = self.active_project.as_ref() else {
            return;
        };
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let project_root = handle.root.clone();
        let tx = self.event_tx.clone();
        self.status_text = "Loading story prose file...".to_owned();
        let _ = rune::task::spawn("story-import-prose", move || {
            const MAX_STORY_FILE_BYTES: u64 = 512 * 1024;
            let result = (|| -> Result<(String, String), String> {
                let meta = std::fs::metadata(&path)
                    .map_err(|e| format!("Could not read file metadata: {e}"))?;
                if meta.len() > MAX_STORY_FILE_BYTES {
                    return Err("Story text file exceeds 512 KiB limit.".to_owned());
                }
                let text = std::fs::read_to_string(&path)
                    .map_err(|e| format!("Could not read UTF-8 text: {e}"))?;
                let fname = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("story.txt")
                    .to_owned();
                Ok((fname, text))
            })();
            let _ = tx.send(AppEvent::StoryProseImported {
                project_root,
                work_item_id,
                result,
            });
            waker();
        });
    }

    /// Creates an editable `ImageGenerate` work item populated with `story.hero_portrait_prompt`
    /// so the user can review, modify, and render a Hero portrait separately. If the Story's
    /// 1:1 linked `CharacterDataset` exists and does not yet have a Hero reference attached,
    /// chains the new Hero Image work item automatically as its Hero reference.
    pub(crate) fn create_hero_image_from_story(&mut self, story_work_item_id: String) {
        self.flush_active_editor_into_project();
        let best_model = self.best_cached_character_model().or_else(|| {
            self.effective_cached_models()
                .iter()
                .find(|m| {
                    m.supports_category(crate::hf::cache::ModelCategory::ImageGeneration)
                        && m.supported
                })
                .map(|m| (m.repo_id.clone(), m.detected_adapter))
        });
        let Some(handle) = self.active_project.as_mut() else {
            return;
        };
        let Some(story_idx) = handle
            .project
            .work_items
            .iter()
            .position(|w| w.id == story_work_item_id)
        else {
            return;
        };
        let story_wi = handle.project.work_items[story_idx].clone();
        let prompt = story_wi.tuning.story.hero_portrait_prompt.trim().to_owned();
        if prompt.is_empty() {
            self.status_text =
                "Enter or generate a Hero Portrait Prompt before creating a Hero Image work item."
                    .to_owned();
            return;
        }
        let base_name = story_wi
            .tuning
            .story
            .extracted_profile
            .as_ref()
            .map(|p| p.character_name.trim())
            .filter(|s| !s.is_empty())
            .map(|n| format!("{n} Hero"))
            .unwrap_or_else(|| format!("{} Hero", story_wi.name));
        let hero_id = handle.project.next_work_item_id("img");
        let (label, out_path) = handle.project.next_unique_work_item_name_and_path(
            Some(&handle.root),
            &base_name,
            "png",
        );
        let mut hero_wi = WorkItem::new_image(hero_id.clone(), label.clone());
        hero_wi.prompt = prompt;
        hero_wi.output_path = out_path;
        if let Some((repo_id, det)) = best_model {
            hero_wi.select_model(repo_id, det);
        } else {
            hero_wi.model_id.clear();
        }
        handle.project.work_items.push(hero_wi);
        handle.project.work_items[story_idx]
            .tuning
            .story
            .linked_hero_image_work_item_id = Some(hero_id.clone());

        // Auto-chain into the linked Character item ONLY if it has no Hero reference yet,
        // leaving existing user-selected Hero references untouched.
        let mut chained = false;
        if let Some(cid) = story_wi
            .tuning
            .story
            .linked_character_work_item_id
            .as_deref()
            && let Some(char_wi) = handle
                .project
                .work_items
                .iter_mut()
                .find(|w| w.id == cid && w.kind == WorkItemKind::CharacterDataset)
        {
            let already_has_hero = char_wi
                .inputs
                .iter()
                .any(|inp| matches!(inp.role(), InputRole::Reference | InputRole::Anchor));
            if !already_has_hero {
                char_wi.inputs.push(WorkInput::WorkItemOutput {
                    work_item_id: hero_id.clone(),
                    role: InputRole::Reference,
                });
                chained = true;
            }
        }

        self.sync_simple_edits_from_selection();
        self.sync_json_editor_from_selection();
        self.work_items_collapsed = false;
        self.expanded_items.insert(hero_id.clone());
        self.select_tree_node(TreeSelection::WorkItemPrompt(hero_id));
        self.mark_project_dirty();
        self.spawn_save_project_inner(true);
        self.status_text = if chained {
            format!(
                "Created editable Hero Image '{label}' and chained it to your Character item — tweak prompt/model & run when ready"
            )
        } else {
            format!(
                "Created editable Hero Image '{label}' — tweak prompt/model & drag onto your Character item when ready"
            )
        };
    }

    pub(crate) fn open_audio_reference_file_picker(&mut self, work_item_id: String, tx: &mut Tx) {
        let Some(handle) = &self.active_project else {
            return;
        };
        let filters = vec![(
            "Audio & Media".to_owned(),
            vec![
                "wav".to_owned(),
                "mp3".to_owned(),
                "flac".to_owned(),
                "ogg".to_owned(),
                "m4a".to_owned(),
                "mp4".to_owned(),
                "png".to_owned(),
                "jpg".to_owned(),
                "jpeg".to_owned(),
            ],
        )];
        let opts = FileDialogOptions {
            title: "Select audio reference file(s) to copy into project".to_owned(),
            directory: Some(handle.root.join(&handle.project.assets_dir)),
            filters,
            ..FileDialogOptions::default()
        };
        tx.open_files::<State>(opts, move |s, result, _tx| match result {
            Ok(Some(paths)) if !paths.is_empty() => {
                s.spawn_import_audio_reference_files(work_item_id.clone(), paths);
            }
            Ok(_) => {}
            Err(err) => {
                s.status_text = format!("File picker unavailable: {err}");
            }
        });
    }

    pub(crate) fn open_lut_file_picker(&mut self, work_item_id: String, tx: &mut Tx) {
        let Some(handle) = &self.active_project else {
            return;
        };
        let opts = FileDialogOptions {
            title: "Select 3D LUT (.cube) file".to_owned(),
            directory: Some(handle.root.join(&handle.project.assets_dir)),
            filters: vec![("3D LUT".to_owned(), vec!["cube".to_owned()])],
            ..FileDialogOptions::default()
        };
        tx.open_file::<State>(opts, move |s, result, _tx| match result {
            Ok(Some(src_path)) => {
                s.spawn_import_lut_file(work_item_id.clone(), src_path);
            }
            Ok(None) => {}
            Err(err) => {
                s.status_text = format!("LUT picker unavailable: {err}");
            }
        });
    }

    pub(crate) fn spawn_import_lut_file(&mut self, work_item_id: String, src_path: PathBuf) {
        let Some(handle) = self.active_project.as_ref() else {
            return;
        };
        let project_root = handle.root.clone();
        let assets_dir = handle.project.assets_dir.clone();
        self.status_text = "Importing 3D LUT...".to_owned();
        if let Some(waker) = self.waker.clone() {
            let tx = self.event_tx.clone();
            let _ = rune::task::spawn("import-lut", move || {
                let result = project::import_asset_file(&project_root, &assets_dir, &src_path)
                    .map_err(|e| e.to_string());
                let _ = tx.send(AppEvent::LutImported {
                    project_root,
                    work_item_id,
                    result,
                });
                waker();
            });
        } else {
            // Headless test fallback when no Runtime Waker is installed
            let result = project::import_asset_file(&project_root, &assets_dir, &src_path)
                .map_err(|e| e.to_string());
            self.apply_event(AppEvent::LutImported {
                project_root,
                work_item_id,
                result,
            });
        }
    }

    /// 1-click right-click shortcut: creates a new standalone Video Post-Process work item
    /// wired to an existing video output (`OutputRef` if tracked, otherwise `AssetFile`).
    pub(crate) fn create_post_process_work_item_for_output(
        &mut self,
        rel_path: String,
        output_record_id: Option<String>,
    ) {
        self.context_menu = None;
        let input = if let Some(oid) = output_record_id.clone() {
            WorkInput::OutputRef {
                output_id: oid,
                role: InputRole::VideoClip,
            }
        } else {
            WorkInput::AssetFile {
                path: rel_path.clone(),
                role: InputRole::VideoClip,
            }
        };
        self.create_post_process_work_item_with_input(input, rel_path, output_record_id);
    }

    /// 1-click right-click shortcut: creates a new standalone Video Post-Process work item
    /// wired to an existing project video asset.
    pub(crate) fn create_post_process_work_item_for_asset(&mut self, rel_path: String) {
        self.context_menu = None;
        let input = WorkInput::AssetFile {
            path: rel_path.clone(),
            role: InputRole::VideoClip,
        };
        self.create_post_process_work_item_with_input(input, rel_path, None);
    }

    /// 1-click shortcut from a trained `.safetensors` LoRA output or Preview card: creates a
    /// new `ImageGenerate` work item pre-wired to a compatible cached base model (preferring
    /// fast distilled `FLUX.2-klein-9b-kv` / `4B` matching the LoRA's variant) with the
    /// trained LoRA and its trigger phrase attached.
    pub(crate) fn create_image_work_item_for_lora(&mut self, rel_path: String) {
        self.context_menu = None;
        let (target_adapter, target_variant, trigger_word, base_model_hint) = self
            .active_project
            .as_ref()
            .and_then(|h| {
                h.project
                    .output_history
                    .iter()
                    .rev()
                    .find(|r| {
                        r.path == rel_path && r.work_item_snapshot.kind == WorkItemKind::LoraTrain
                    })
                    .map(|r| {
                        let bm = r.work_item_snapshot.model_id.clone();
                        let adapter = crate::models::lora_train_target_adapter(&bm);
                        let variant = adapter
                            .and_then(|a| crate::models::model_architecture_variant(a, &bm))
                            .map(str::to_owned);
                        let trig = r
                            .work_item_snapshot
                            .tuning
                            .lora_train
                            .effective_trigger_phrase();
                        let trig_opt = (!trig.is_empty()).then_some(trig);
                        (adapter, variant, trig_opt, Some(bm))
                    })
            })
            .unwrap_or_else(|| {
                let trig = if let PreviewContent::Lora {
                    rel_path: ref p,
                    summary: Some(ref s),
                    ..
                } = self.preview
                {
                    if p == &rel_path {
                        s.trigger_word.clone()
                    } else {
                        None
                    }
                } else {
                    None
                };
                (Some(project::ModelAdapter::Flux2KleinKv), None, trig, None)
            });

        // Pick the best cached compatible inference checkpoint (preferring fast `kv` variant matching 9B/4B).
        let eff = self.effective_cached_models();
        let chosen = eff
            .iter()
            .filter(|m| {
                !m.incomplete
                    && m.supported
                    && m.supports_category(crate::hf::cache::ModelCategory::ImageGeneration)
                    && target_adapter.is_none_or(|ta| {
                        m.detected_adapter == Some(ta)
                            || crate::models::detect_supported_repo_id(&m.repo_id)
                                .is_some_and(|(_, a)| a == ta)
                    })
                    && target_variant.as_deref().is_none_or(|tv| {
                        let a = target_adapter.unwrap_or(project::ModelAdapter::Flux2KleinKv);
                        crate::models::model_architecture_variant(a, &m.repo_id)
                            .is_none_or(|mv| mv == tv)
                    })
            })
            .min_by_key(|m| {
                let low = m.repo_id.to_ascii_lowercase();
                (
                    !low.contains("kv"),
                    base_model_hint.as_deref() != Some(m.repo_id.as_str()),
                    low,
                )
            })
            .map(|m| (m.repo_id.clone(), m.detected_adapter));

        let id = self
            .active_project
            .as_ref()
            .map(|h| h.project.next_work_item_id("img"))
            .unwrap_or_else(project::new_uuid_v4);
        let (label, out_path) = self
            .active_project
            .as_ref()
            .map(|h| {
                h.project
                    .next_unique_work_item_name_and_path(Some(&h.root), "Image", "png")
            })
            .unwrap_or_else(|| ("Image 1".to_owned(), "outputs/image-1.png".to_owned()));
        let mut item = WorkItem::new_image(id, label);
        item.output_path = out_path;
        if let Some((repo_id, det)) = chosen {
            item.model_id.clear();
            item.select_model(repo_id, det);
        } else {
            item.model_id.clear();
        }
        let mut lora_cfg = project::LoraConfig::new(rel_path);
        lora_cfg.trigger_word = trigger_word.clone();
        lora_cfg.auto_apply_trigger = true;
        item.tuning.loras = vec![lora_cfg];
        if let Some(trig) = trigger_word {
            item.prompt = format!(
                "Editorial photograph of {trig} in warm natural window light, crisp detail, 85mm lens."
            );
        }
        self.work_items_collapsed = false;
        self.add_work_item(item);
        self.status_text = "Created Image work item with trained LoRA attached".to_owned();
    }

    /// Picks the highest-priority cached reference-capable image model for a `CharacterDataset`.
    pub(crate) fn best_cached_character_model(
        &self,
    ) -> Option<(String, Option<project::ModelAdapter>)> {
        let eff = self.effective_cached_models();
        eff.iter()
            .filter_map(|m| {
                let prio = crate::models::character_model_priority(m)?;
                Some((prio, m.repo_id.clone(), m.detected_adapter))
            })
            .min_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)))
            .map(|(_, repo, det)| (repo, det))
    }

    /// Picks the highest-priority cached LoRA-trainable base model (preferring a matching
    /// architecture family when requested, and preferring undistilled base checkpoints).
    pub(crate) fn best_cached_lora_train_model(
        &self,
        preferred_adapter: Option<project::ModelAdapter>,
    ) -> Option<String> {
        let normalized_pref = preferred_adapter.map(|a| match a {
            project::ModelAdapter::QwenImageEdit => project::ModelAdapter::QwenImage,
            other => other,
        });
        let eff = self.effective_cached_models();
        eff.iter()
            .filter(|m| crate::models::is_lora_trainable_model(m))
            .min_by_key(|m| {
                let target =
                    crate::models::lora_train_target_adapter(&m.repo_id).or(m.detected_adapter);
                let family_mismatch = normalized_pref.is_some_and(|pref| target != Some(pref));
                let is_distilled = crate::models::is_lora_train_distilled_checkpoint(&m.repo_id);
                let low = m.repo_id.to_ascii_lowercase();
                (family_mismatch, is_distilled, !low.contains("9b"), low)
            })
            .map(|m| m.repo_id.clone())
    }

    fn create_character_dataset_with_hero(
        &mut self,
        hero_input: WorkInput,
        hero_rel: String,
        match_output_id: Option<String>,
        suggested_name: String,
    ) {
        self.flush_active_editor_into_project();
        let best_model = self.best_cached_character_model();
        let Some(handle) = self.active_project.as_mut() else {
            self.status_text = "Create or open a project before adding work items".to_owned();
            return;
        };
        let id = handle.project.next_work_item_id("char");
        let base_label = if suggested_name.trim().is_empty() {
            "Character".to_owned()
        } else {
            suggested_name
        };
        let (label, out_path) = handle.project.next_unique_work_item_name_and_path(
            Some(&handle.root),
            &base_label,
            "png",
        );
        let mut item = WorkItem::new_character_dataset(id.clone(), label.clone());
        item.output_path = out_path;
        item.tuning.character_dataset.character_name = label.clone();
        if let Some((repo_id, det)) = best_model {
            item.select_model(repo_id, det);
        }
        item.inputs.push(hero_input);
        handle.project.work_items.push(item);
        self.work_items_collapsed = false;
        self.expanded_items.insert(id.clone());
        self.select_tree_node(TreeSelection::WorkItemConfig(id.clone()));
        self.mark_project_dirty();
        self.spawn_save_project();
        let match_path = match_output_id.is_none().then(|| hero_rel.clone());
        self.spawn_archive_work_item_input(id, false, hero_rel, match_path, match_output_id);
        self.status_text = format!("Created Character Dataset '{label}' from hero image");
    }

    /// Creates a new `WorkItemKind::CharacterDataset` seeded with a generated Output image as Hero.
    pub(crate) fn create_character_dataset_from_output(
        &mut self,
        rel_path: String,
        output_record_id: Option<String>,
    ) {
        self.context_menu = None;
        let suggested = self
            .active_project
            .as_ref()
            .and_then(|h| {
                output_record_id
                    .as_deref()
                    .and_then(|oid| h.project.output_record_by_id(oid))
                    .map(|r| {
                        project::strip_auto_name_suffixes(&h.project.output_display_name(r))
                            .to_owned()
                    })
            })
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "Character".to_owned());
        let input = if let Some(oid) = output_record_id.clone() {
            WorkInput::OutputRef {
                output_id: oid,
                role: InputRole::Reference,
            }
        } else {
            WorkInput::AssetFile {
                path: rel_path.clone(),
                role: InputRole::Reference,
            }
        };
        self.create_character_dataset_with_hero(input, rel_path, output_record_id, suggested);
    }

    /// Creates a new `WorkItemKind::CharacterDataset` seeded with a project Asset image as Hero.
    pub(crate) fn create_character_dataset_from_asset(&mut self, rel_path: String) {
        self.context_menu = None;
        let suggested = Path::new(&rel_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .map(str::to_owned)
            .unwrap_or_else(|| "Character".to_owned());
        let input = WorkInput::AssetFile {
            path: rel_path.clone(),
            role: InputRole::Reference,
        };
        self.create_character_dataset_with_hero(input, rel_path, None, suggested);
    }

    /// Creates or updates a linked `WorkItemKind::LoraTrain` item populated with the Hero image,
    /// all selected Character Dataset candidates, anti-bleed captions, trigger word, and Character preset.
    pub(crate) fn create_or_update_lora_from_character(&mut self, char_work_item_id: String) {
        self.flush_active_editor_into_project();
        let preferred_adapter = self.active_project.as_ref().and_then(|h| {
            h.project
                .work_items
                .iter()
                .find(|w| w.id == char_work_item_id)
                .map(|w| w.adapter)
        });
        let best_lora_model = self.best_cached_lora_train_model(preferred_adapter);

        let Some(handle) = self.active_project.as_mut() else {
            return;
        };
        let Some(char_wi) = handle
            .project
            .work_items
            .iter()
            .find(|w| w.id == char_work_item_id)
            .cloned()
        else {
            return;
        };
        let cfg = &char_wi.tuning.character_dataset;
        let selected_pairs = cfg.selected_training_pairs();

        let mut new_inputs: Vec<WorkInput> = Vec::new();
        let mut new_descs: Vec<String> = Vec::new();

        // Include Hero reference(s) first so the original character identity is always anchored.
        let trigger_phrase = cfg.effective_trigger_phrase();
        let hero_caption = if trigger_phrase.is_empty() {
            "reference portrait of the character".to_owned()
        } else {
            format!(
                "{} {trigger_phrase}, portrait",
                cfg.domain.medium_caption_prefix()
            )
        };
        for inp in &char_wi.inputs {
            if matches!(inp.role(), InputRole::Reference | InputRole::Anchor) {
                new_inputs.push(inp.with_role(InputRole::TrainingSample));
                new_descs.push(hero_caption.clone());
            }
        }

        for (shot, cand) in &selected_pairs {
            let has_rec = handle
                .project
                .output_record_by_id(&cand.output_id)
                .is_some();
            if !has_rec && !handle.root.join(&cand.rel_path).is_file() {
                continue;
            }
            let inp = if has_rec {
                WorkInput::OutputRef {
                    output_id: cand.output_id.clone(),
                    role: InputRole::TrainingSample,
                }
            } else {
                WorkInput::AssetFile {
                    path: cand.rel_path.clone(),
                    role: InputRole::TrainingSample,
                }
            };
            if !new_inputs.contains(&inp) {
                new_inputs.push(inp);
                new_descs.push(cfg.build_anti_bleed_caption(shot));
            }
        }

        if new_inputs.is_empty() {
            self.status_text =
                "Attach a hero image and select at least one generated shot first.".to_owned();
            return;
        }

        let total_samples = new_inputs.len();
        let linked_id = cfg
            .linked_lora_work_item_id
            .as_deref()
            .filter(|lid| handle.project.work_items.iter().any(|w| w.id == *lid))
            .map(str::to_owned);

        let populate_lora_samples =
            |lora_wi: &mut WorkItem,
             is_new: bool,
             inputs: Vec<WorkInput>,
             descs: Vec<String>,
             best_model: Option<String>| {
                let count = inputs.len();
                lora_wi.inputs = inputs;
                lora_wi.input_descriptions = descs;
                lora_wi.input_description_hashes = vec![String::new(); count];
                if is_new {
                    lora_wi
                        .tuning
                        .lora_train
                        .apply_preset(project::LoraTrainPreset::Character);
                    // Scale default training steps (~35 steps/image, rounded to 100s) for larger
                    // curated datasets (>28 images) so high-count packs don't under-converge.
                    if count > 28 {
                        let scaled = (((count as u32) * 35).clamp(1000, 2400) + 50) / 100 * 100;
                        lora_wi.tuning.lora_train.steps = scaled;
                    }
                }
                if !cfg.trigger_word.trim().is_empty() {
                    lora_wi.tuning.lora_train.trigger_word = cfg.trigger_word.trim().to_owned();
                }
                if !cfg.class_token.trim().is_empty() {
                    lora_wi.tuning.lora_train.class_token = cfg.class_token.trim().to_owned();
                }
                lora_wi.tuning.lora_train.sanitize();
                lora_wi.tuning.steps = lora_wi.tuning.lora_train.steps;
                if lora_wi.model_id.trim().is_empty()
                    && let Some(bm) = best_model
                {
                    lora_wi.select_model(bm, Some(project::ModelAdapter::LoraTrain));
                }
            };

        let target_lora_id = if let Some(existing_id) = linked_id {
            if let Some(lora_wi) = handle
                .project
                .work_items
                .iter_mut()
                .find(|w| w.id == existing_id)
            {
                populate_lora_samples(lora_wi, false, new_inputs, new_descs, best_lora_model);
            }
            existing_id
        } else {
            let lora_id = handle.project.next_work_item_id("lora");
            let base_name = if cfg.character_name.trim().is_empty() {
                format!("{} LoRA", char_wi.name)
            } else {
                format!("{} LoRA", cfg.character_name.trim())
            };
            let (label, out_path) = handle.project.next_unique_work_item_name_and_path(
                Some(&handle.root),
                &base_name,
                "safetensors",
            );
            let mut lora_wi = WorkItem::new_lora_train(lora_id.clone(), label);
            lora_wi.output_path = out_path;
            populate_lora_samples(&mut lora_wi, true, new_inputs, new_descs, best_lora_model);
            handle.project.work_items.push(lora_wi);
            if let Some(cwi) = handle
                .project
                .work_items
                .iter_mut()
                .find(|w| w.id == char_work_item_id)
            {
                cwi.tuning.character_dataset.linked_lora_work_item_id = Some(lora_id.clone());
            }
            lora_id
        };

        // Sync editors before switching selection so Advanced JSON mode does not overwrite
        // `linked_lora_work_item_id` during `select_tree_node`'s flush.
        self.sync_simple_edits_from_selection();
        self.sync_json_editor_from_selection();
        self.work_items_collapsed = false;
        self.expanded_items.insert(target_lora_id.clone());
        self.select_tree_node(TreeSelection::WorkItemConfig(target_lora_id));
        self.mark_project_dirty();
        self.spawn_save_project_inner(true);
        self.status_text = format!(
            "LoRA Trainer ready with {total_samples} curated image(s) & anti-bleed captions"
        );
    }

    /// Creates a new `WorkItemKind::LoraTrain` pre-loaded with multi-selected image Assets/Outputs.
    pub(crate) fn create_lora_from_selection(
        &mut self,
        section: TreeSectionKind,
        keys: Vec<String>,
    ) {
        self.context_menu = None;
        let best_lora_model = self.best_cached_lora_train_model(None);
        let Some(handle) = self.active_project.as_mut() else {
            return;
        };
        let mut inputs: Vec<WorkInput> = Vec::new();
        for key in keys {
            match section {
                TreeSectionKind::Assets => {
                    if project::is_image_path(&key) {
                        inputs.push(WorkInput::AssetFile {
                            path: key,
                            role: InputRole::TrainingSample,
                        });
                    }
                }
                TreeSectionKind::Outputs => {
                    if let Some(rec) = handle.project.output_record_by_id(&key) {
                        if project::is_image_path(&rec.path) {
                            inputs.push(WorkInput::OutputRef {
                                output_id: rec.id.clone(),
                                role: InputRole::TrainingSample,
                            });
                        }
                    } else if project::is_image_path(&key) {
                        inputs.push(WorkInput::AssetFile {
                            path: key,
                            role: InputRole::TrainingSample,
                        });
                    }
                }
            }
        }
        if inputs.is_empty() {
            self.status_text =
                "No image files found in the selection for LoRA training.".to_owned();
            return;
        }
        let count = inputs.len();
        let lora_id = handle.project.next_work_item_id("lora");
        let (label, out_path) = handle.project.next_unique_work_item_name_and_path(
            Some(&handle.root),
            "Character LoRA",
            "safetensors",
        );
        let mut lora_wi = WorkItem::new_lora_train(lora_id.clone(), label.clone());
        lora_wi.output_path = out_path;
        lora_wi.inputs = inputs;
        if let Some(bm) = best_lora_model {
            lora_wi.select_model(bm, Some(project::ModelAdapter::LoraTrain));
        }
        handle.project.work_items.push(lora_wi);
        self.work_items_collapsed = false;
        self.expanded_items.insert(lora_id.clone());
        self.select_tree_node(TreeSelection::WorkItemConfig(lora_id));
        self.mark_project_dirty();
        self.spawn_save_project();
        self.status_text = format!("Created '{label}' with {count} training image(s)");
    }

    /// Creates a new `WorkItemKind::LoraTrain` pre-loaded with all image items inside a folder.
    pub(crate) fn create_lora_from_folder(&mut self, section: TreeSectionKind, folder_id: String) {
        let keys: Vec<String> = self
            .active_project
            .as_ref()
            .map(|h| {
                h.project
                    .section_tree(section)
                    .collect_descendant_items(&folder_id)
            })
            .unwrap_or_default();
        self.create_lora_from_selection(section, keys);
    }

    fn create_post_process_work_item_with_input(
        &mut self,
        input: WorkInput,
        src_rel: String,
        match_output_id: Option<String>,
    ) {
        let id = self
            .active_project
            .as_ref()
            .map(|h| h.project.next_work_item_id("post"))
            .unwrap_or_else(project::new_uuid_v4);
        let default_ext = project::VideoPostProcessConfig::from_preset(
            project::PostProcessPreset::RealisticCinemaUpscale,
        )
        .encoding
        .codec
        .extension();
        let (label, out_path) = self
            .active_project
            .as_ref()
            .map(|h| {
                h.project.next_unique_work_item_name_and_path(
                    Some(&h.root),
                    "Post-Process",
                    default_ext,
                )
            })
            .unwrap_or_else(|| {
                (
                    "Post-Process 1".to_owned(),
                    format!("outputs/post-process-1.{default_ext}"),
                )
            });
        let mut item = WorkItem::new_video_post_process(id.clone(), label.clone());
        item.output_path = out_path;
        item.inputs.push(input);
        self.work_items_collapsed = false;
        self.add_work_item(item);
        self.expanded_items.insert(id.clone());
        self.select_tree_node(TreeSelection::WorkItemConfig(id.clone()));
        let match_path = if match_output_id.is_none() {
            Some(src_rel.clone())
        } else {
            None
        };
        self.spawn_archive_work_item_input(id, false, src_rel, match_path, match_output_id);
        self.status_text = format!("Created '{label}' for video post-processing");
    }

    pub(crate) fn spawn_import_reference_files(
        &mut self,
        work_item_id: String,
        src_paths: Vec<PathBuf>,
    ) {
        self.spawn_import_assets_inner(Some(work_item_id), false, None, src_paths);
    }

    pub(crate) fn spawn_import_audio_reference_files(
        &mut self,
        work_item_id: String,
        src_paths: Vec<PathBuf>,
    ) {
        self.spawn_import_assets_inner(Some(work_item_id), true, None, src_paths);
    }

    pub(crate) fn spawn_import_assets_to_project(&mut self, src_paths: Vec<PathBuf>) {
        self.spawn_import_assets_inner(None, false, None, src_paths);
    }

    pub(crate) fn spawn_import_assets_to_folder(
        &mut self,
        folder_id: Option<String>,
        src_paths: Vec<PathBuf>,
    ) {
        self.spawn_import_assets_inner(None, false, folder_id, src_paths);
    }

    pub(crate) fn spawn_prune_provenance_and_rescan(&mut self) {
        let Some(handle) = self.active_project.clone() else {
            return;
        };
        let extra_live = self.collect_inflight_provenance_blobs_for(&handle.root);
        let expected_epoch = project::current_provenance_epoch();
        let Some(waker) = self.waker.clone() else {
            let _ = project::prune_project_provenance_blobs_with_extra(
                &handle.root,
                &handle.project,
                &extra_live,
                Some(expected_epoch),
            );
            let snap = ProjectFilesSnapshot::scan(&handle.root, &handle.project);
            self.apply_event(AppEvent::ProjectFilesScanned {
                project_root: handle.root,
                snapshot: snap,
            });
            return;
        };
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("prune-provenance-and-scan", move || {
            let _ = project::prune_project_provenance_blobs_with_extra(
                &handle.root,
                &handle.project,
                &extra_live,
                Some(expected_epoch),
            );
            let snap = ProjectFilesSnapshot::scan(&handle.root, &handle.project);
            let _ = tx.send(AppEvent::ProjectFilesScanned {
                project_root: handle.root,
                snapshot: snap,
            });
            waker();
        });
    }

    pub(crate) fn spawn_archive_work_item_input(
        &mut self,
        work_item_id: String,
        is_audio: bool,
        src_rel: String,
        match_path: Option<String>,
        match_output_id: Option<String>,
    ) {
        if project::is_preserved_input_path(&src_rel) {
            return;
        }
        let Some(handle) = self.active_project.clone() else {
            return;
        };
        let root = handle.root;
        let Some(waker) = self.waker.clone() else {
            if let Ok(Some(blob_path)) =
                project::archive_work_item_input_to_provenance(&root, &src_rel)
            {
                self.apply_event(AppEvent::WorkItemInputArchived {
                    project_root: root,
                    work_item_id,
                    is_audio,
                    match_path,
                    match_output_id,
                    blob_path,
                });
            }
            return;
        };
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("archive-work-item-ref", move || {
            if let Ok(Some(blob_path)) =
                project::archive_work_item_input_to_provenance(&root, &src_rel)
            {
                let _ = tx.send(AppEvent::WorkItemInputArchived {
                    project_root: root,
                    work_item_id,
                    is_audio,
                    match_path,
                    match_output_id,
                    blob_path,
                });
                waker();
            }
        });
    }

    fn spawn_import_assets_inner(
        &mut self,
        work_item_id: Option<String>,
        is_audio: bool,
        target_folder_id: Option<String>,
        src_paths: Vec<PathBuf>,
    ) {
        let Some(handle) = self.active_project.clone() else {
            return;
        };
        let root = handle.root;
        let assets_dir = handle.project.assets_dir;
        let archive_for_wi = work_item_id.is_some();
        let Some(waker) = self.waker.clone() else {
            let mut imported = Vec::new();
            for src in src_paths {
                if let Ok(rel) = project::import_asset_file(&root, &assets_dir, &src) {
                    let final_rel = if archive_for_wi {
                        project::archive_work_item_input_to_provenance(&root, &rel)
                            .ok()
                            .flatten()
                            .unwrap_or(rel)
                    } else {
                        rel
                    };
                    imported.push(final_rel);
                }
            }
            self.apply_event(AppEvent::AssetImported {
                project_root: root,
                work_item_id,
                is_audio,
                target_folder_id,
                result: Ok(imported),
            });
            return;
        };
        let tx = self.event_tx.clone();
        self.status_text = "Copying reference file(s) into project assets...".to_owned();
        let _ = rune::task::spawn("import-reference-assets", move || {
            let mut imported = Vec::new();
            for src in src_paths {
                match project::import_asset_file(&root, &assets_dir, &src) {
                    Ok(rel) => {
                        let final_rel = if archive_for_wi {
                            project::archive_work_item_input_to_provenance(&root, &rel)
                                .ok()
                                .flatten()
                                .unwrap_or(rel)
                        } else {
                            rel
                        };
                        imported.push(final_rel);
                    }
                    Err(err) => {
                        let _ = tx.send(AppEvent::AssetImported {
                            project_root: root,
                            work_item_id,
                            is_audio,
                            target_folder_id,
                            result: Err(format!("Failed copying {}: {err}", src.display())),
                        });
                        waker();
                        return;
                    }
                }
            }
            let _ = tx.send(AppEvent::AssetImported {
                project_root: root,
                work_item_id,
                is_audio,
                target_folder_id,
                result: Ok(imported),
            });
            waker();
        });
    }

    /// Attaches an in-app dragged output, asset, or work item as an audio reference to `target_work_item_id`.
    pub(crate) fn attach_dropped_item_to_work_item_audio(
        &mut self,
        target_work_item_id: &str,
        dragged: &LigmaDragItem,
    ) {
        self.drag_hover_target = None;
        match dragged {
            LigmaDragItem::MultiAssets { rel_paths } => {
                let mut attached = 0usize;
                for rel in rel_paths {
                    let single = LigmaDragItem::Asset {
                        rel_path: rel.clone(),
                    };
                    let before = self
                        .active_project
                        .as_ref()
                        .and_then(|h| {
                            h.project
                                .work_items
                                .iter()
                                .find(|w| w.id == target_work_item_id)
                        })
                        .map(|w| w.audio.inputs.len())
                        .unwrap_or(0);
                    self.attach_dropped_item_to_work_item_audio(target_work_item_id, &single);
                    let after = self
                        .active_project
                        .as_ref()
                        .and_then(|h| {
                            h.project
                                .work_items
                                .iter()
                                .find(|w| w.id == target_work_item_id)
                        })
                        .map(|w| w.audio.inputs.len())
                        .unwrap_or(0);
                    if after > before {
                        attached += 1;
                    }
                }
                if attached > 0 {
                    self.status_text = format!("Attached {attached} audio reference(s)");
                }
                return;
            }
            LigmaDragItem::MultiOutputs { items } => {
                let mut attached = 0usize;
                for (oid, rel) in items {
                    let single = LigmaDragItem::Output {
                        output_id: oid.clone(),
                        rel_path: rel.clone(),
                    };
                    let before = self
                        .active_project
                        .as_ref()
                        .and_then(|h| {
                            h.project
                                .work_items
                                .iter()
                                .find(|w| w.id == target_work_item_id)
                        })
                        .map(|w| w.audio.inputs.len())
                        .unwrap_or(0);
                    self.attach_dropped_item_to_work_item_audio(target_work_item_id, &single);
                    let after = self
                        .active_project
                        .as_ref()
                        .and_then(|h| {
                            h.project
                                .work_items
                                .iter()
                                .find(|w| w.id == target_work_item_id)
                        })
                        .map(|w| w.audio.inputs.len())
                        .unwrap_or(0);
                    if after > before {
                        attached += 1;
                    }
                }
                if attached > 0 {
                    self.status_text = format!("Attached {attached} audio reference(s)");
                }
                return;
            }
            _ => {}
        }
        let Some(handle) = self.active_project.as_mut() else {
            return;
        };
        let Some(item) = handle
            .project
            .work_items
            .iter_mut()
            .find(|w| w.id == target_work_item_id)
        else {
            return;
        };
        let role = InputRole::AudioReference;
        let mut archive_job: Option<(String, Option<String>, Option<String>)> = None;
        let next_input = match dragged {
            LigmaDragItem::Output {
                output_id: Some(oid),
                rel_path,
            } => {
                archive_job = Some((rel_path.clone(), None, Some(oid.clone())));
                WorkInput::OutputRef {
                    output_id: oid.clone(),
                    role,
                }
            }
            LigmaDragItem::Output {
                output_id: None,
                rel_path,
            }
            | LigmaDragItem::Asset { rel_path } => {
                archive_job = Some((rel_path.clone(), Some(rel_path.clone()), None));
                WorkInput::AssetFile {
                    path: rel_path.clone(),
                    role,
                }
            }
            LigmaDragItem::WorkItem { work_item_id } => {
                if work_item_id == target_work_item_id {
                    self.status_text = "Cannot chain a work item into itself".to_owned();
                    return;
                }
                WorkInput::WorkItemOutput {
                    work_item_id: work_item_id.clone(),
                    role,
                }
            }
            LigmaDragItem::Folder { .. }
            | LigmaDragItem::MultiAssets { .. }
            | LigmaDragItem::MultiOutputs { .. } => return,
        };
        let target_name = item.name.clone();
        if item.audio.inputs.contains(&next_input) {
            self.status_text = format!("Audio reference already attached to '{target_name}'");
            return;
        }
        item.audio.inputs.push(next_input);
        self.expanded_items.insert(target_work_item_id.to_owned());
        self.expanded_audio_sections
            .insert(target_work_item_id.to_owned());
        self.sync_json_editor_from_selection();
        self.status_text = format!("Attached audio reference to '{target_name}'");
        self.mark_project_dirty();
        self.spawn_save_project();
        if let Some((src_rel, match_path, match_output_id)) = archive_job {
            self.spawn_archive_work_item_input(
                target_work_item_id.to_owned(),
                true,
                src_rel,
                match_path,
                match_output_id,
            );
        } else {
            self.spawn_scan_project_files();
        }
    }

    /// Attaches an in-app dragged output, asset, or work item as an input to `target_work_item_id`.
    pub(crate) fn attach_dropped_item_to_work_item(
        &mut self,
        target_work_item_id: &str,
        dragged: &LigmaDragItem,
    ) {
        self.drag_hover_target = None;
        match dragged {
            LigmaDragItem::MultiAssets { rel_paths } => {
                let mut attached = 0usize;
                for rel in rel_paths {
                    let single = LigmaDragItem::Asset {
                        rel_path: rel.clone(),
                    };
                    let before = self
                        .active_project
                        .as_ref()
                        .and_then(|h| {
                            h.project
                                .work_items
                                .iter()
                                .find(|w| w.id == target_work_item_id)
                        })
                        .map(|w| w.inputs.len())
                        .unwrap_or(0);
                    self.attach_dropped_item_to_work_item(target_work_item_id, &single);
                    let after = self
                        .active_project
                        .as_ref()
                        .and_then(|h| {
                            h.project
                                .work_items
                                .iter()
                                .find(|w| w.id == target_work_item_id)
                        })
                        .map(|w| w.inputs.len())
                        .unwrap_or(0);
                    if after > before {
                        attached += 1;
                    }
                }
                if attached > 0 {
                    self.status_text = format!("Attached {attached} dropped input(s)");
                }
                return;
            }
            LigmaDragItem::MultiOutputs { items } => {
                let mut attached = 0usize;
                for (oid, rel) in items {
                    let single = LigmaDragItem::Output {
                        output_id: oid.clone(),
                        rel_path: rel.clone(),
                    };
                    let before = self
                        .active_project
                        .as_ref()
                        .and_then(|h| {
                            h.project
                                .work_items
                                .iter()
                                .find(|w| w.id == target_work_item_id)
                        })
                        .map(|w| w.inputs.len())
                        .unwrap_or(0);
                    self.attach_dropped_item_to_work_item(target_work_item_id, &single);
                    let after = self
                        .active_project
                        .as_ref()
                        .and_then(|h| {
                            h.project
                                .work_items
                                .iter()
                                .find(|w| w.id == target_work_item_id)
                        })
                        .map(|w| w.inputs.len())
                        .unwrap_or(0);
                    if after > before {
                        attached += 1;
                    }
                }
                if attached > 0 {
                    self.status_text = format!("Attached {attached} dropped input(s)");
                }
                return;
            }
            _ => {}
        }
        let Some(handle) = self.active_project.as_mut() else {
            return;
        };
        // If dragging an Output that belongs to an active prior work item in this project,
        // automatically link via WorkItemOutput (same as +In) (#1).
        let active_upstream_id: Option<String> = match dragged {
            LigmaDragItem::Output {
                output_id,
                rel_path,
            } => output_id
                .as_deref()
                .and_then(|oid| handle.project.output_record_by_id(oid))
                .and_then(|rec| {
                    handle
                        .project
                        .work_items
                        .iter()
                        .find(|w| w.id == rec.work_item_id && w.id != target_work_item_id)
                        .map(|w| w.id.clone())
                })
                .or_else(|| {
                    handle
                        .project
                        .work_items
                        .iter()
                        .find(|w| w.output_path == *rel_path && w.id != target_work_item_id)
                        .map(|w| w.id.clone())
                }),
            _ => None,
        };
        let target_video_only_label = handle
            .project
            .work_items
            .iter()
            .find(|w| w.id == target_work_item_id)
            .and_then(|w| {
                if w.is_video_post_process() {
                    Some("Video Post-Process")
                } else if w.kind == WorkItemKind::VideoConcat {
                    Some("Video Concat")
                } else {
                    None
                }
            });
        if let Some(kind_label) = target_video_only_label {
            let valid_video = match dragged {
                LigmaDragItem::Asset { rel_path } | LigmaDragItem::Output { rel_path, .. } => {
                    project::is_video_path(rel_path)
                }
                LigmaDragItem::WorkItem { work_item_id } => handle
                    .project
                    .work_items
                    .iter()
                    .find(|w| w.id == *work_item_id)
                    .is_some_and(|w| {
                        matches!(
                            w.kind,
                            WorkItemKind::VideoGenerate | WorkItemKind::VideoConcat
                        )
                    }),
                LigmaDragItem::Folder { .. }
                | LigmaDragItem::MultiAssets { .. }
                | LigmaDragItem::MultiOutputs { .. } => false,
            };
            if !valid_video {
                self.status_text =
                    format!("{kind_label} only accepts video files or Video/Concat work items");
                return;
            }
        }
        let target_is_story = handle
            .project
            .work_items
            .iter()
            .find(|w| w.id == target_work_item_id)
            .is_some_and(|w| w.kind == WorkItemKind::Story);
        if target_is_story {
            let valid_image = match dragged {
                LigmaDragItem::Asset { rel_path } | LigmaDragItem::Output { rel_path, .. } => {
                    project::is_image_path(rel_path)
                }
                LigmaDragItem::WorkItem { work_item_id } => handle
                    .project
                    .work_items
                    .iter()
                    .find(|w| w.id == *work_item_id)
                    .is_some_and(|w| w.kind == WorkItemKind::ImageGenerate),
                LigmaDragItem::Folder { .. }
                | LigmaDragItem::MultiAssets { .. }
                | LigmaDragItem::MultiOutputs { .. } => false,
            };
            if !valid_image {
                self.status_text =
                    "Story only accepts image files or Image work items as an optional Hero reference"
                        .to_owned();
                return;
            }
        }
        let target_is_lora_train = handle
            .project
            .work_items
            .iter()
            .find(|w| w.id == target_work_item_id)
            .is_some_and(|w| w.kind == WorkItemKind::LoraTrain);
        if target_is_lora_train {
            let valid_image = match dragged {
                LigmaDragItem::Asset { rel_path } | LigmaDragItem::Output { rel_path, .. } => {
                    project::is_image_path(rel_path)
                }
                LigmaDragItem::WorkItem { work_item_id } => handle
                    .project
                    .work_items
                    .iter()
                    .find(|w| w.id == *work_item_id)
                    .is_some_and(|w| w.kind == WorkItemKind::ImageGenerate),
                LigmaDragItem::Folder { .. }
                | LigmaDragItem::MultiAssets { .. }
                | LigmaDragItem::MultiOutputs { .. } => false,
            };
            if !valid_image {
                self.status_text =
                    "LoRA Trainer only accepts image files or Image work items".to_owned();
                return;
            }
        }
        let target_is_character = handle
            .project
            .work_items
            .iter()
            .find(|w| w.id == target_work_item_id)
            .is_some_and(|w| w.kind == WorkItemKind::CharacterDataset);
        if target_is_character {
            let valid_char_input = match dragged {
                LigmaDragItem::Asset { rel_path } | LigmaDragItem::Output { rel_path, .. } => {
                    project::is_image_path(rel_path) || project::is_safetensors_path(rel_path)
                }
                LigmaDragItem::WorkItem { work_item_id } => handle
                    .project
                    .work_items
                    .iter()
                    .find(|w| w.id == *work_item_id)
                    .is_some_and(|w| {
                        matches!(
                            w.kind,
                            WorkItemKind::ImageGenerate | WorkItemKind::LoraTrain
                        )
                    }),
                LigmaDragItem::Folder { .. }
                | LigmaDragItem::MultiAssets { .. }
                | LigmaDragItem::MultiOutputs { .. } => false,
            };
            if !valid_char_input {
                self.status_text =
                    "Character Dataset only accepts image files, LoRAs (.safetensors), or Image/LoRA work items"
                        .to_owned();
                return;
            }
        }
        let dragged_is_lora = match dragged {
            LigmaDragItem::Asset { rel_path } | LigmaDragItem::Output { rel_path, .. } => {
                project::is_safetensors_path(rel_path)
            }
            LigmaDragItem::WorkItem { work_item_id } => handle
                .project
                .work_items
                .iter()
                .find(|w| w.id == *work_item_id)
                .is_some_and(|w| w.kind == WorkItemKind::LoraTrain),
            _ => false,
        };
        let Some(item) = handle
            .project
            .work_items
            .iter_mut()
            .find(|w| w.id == target_work_item_id)
        else {
            return;
        };
        let role = if dragged_is_lora && item.adapter.capabilities(&item.model_id).uses_lora_weights
        {
            crate::project::InputRole::Lora
        } else {
            workspace::default_chain_role(item)
        };
        let mut archive_job: Option<(String, Option<String>, Option<String>)> = None;
        let next_input = if let Some(up_id) = active_upstream_id {
            WorkInput::WorkItemOutput {
                work_item_id: up_id,
                role,
            }
        } else {
            match dragged {
                LigmaDragItem::Output {
                    output_id: Some(oid),
                    rel_path,
                } => {
                    archive_job = Some((rel_path.clone(), None, Some(oid.clone())));
                    WorkInput::OutputRef {
                        output_id: oid.clone(),
                        role,
                    }
                }
                LigmaDragItem::Output {
                    output_id: None,
                    rel_path,
                }
                | LigmaDragItem::Asset { rel_path } => {
                    archive_job = Some((rel_path.clone(), Some(rel_path.clone()), None));
                    WorkInput::AssetFile {
                        path: rel_path.clone(),
                        role,
                    }
                }
                LigmaDragItem::WorkItem { work_item_id } => {
                    if work_item_id == target_work_item_id {
                        self.status_text = "Cannot chain a work item into itself".to_owned();
                        return;
                    }
                    WorkInput::WorkItemOutput {
                        work_item_id: work_item_id.clone(),
                        role,
                    }
                }
                LigmaDragItem::Folder { .. }
                | LigmaDragItem::MultiAssets { .. }
                | LigmaDragItem::MultiOutputs { .. } => return,
            }
        };

        let target_name = item.name.clone();
        if item.inputs.contains(&next_input) {
            self.status_text = format!("Input already attached to '{target_name}'");
            return;
        }
        item.inputs.push(next_input);
        self.expanded_items.insert(target_work_item_id.to_owned());
        self.sync_json_editor_from_selection();
        self.status_text = format!("Attached dropped input to '{target_name}'");
        self.mark_project_dirty();
        self.spawn_save_project();
        if let Some((src_rel, match_path, match_output_id)) = archive_job {
            self.spawn_archive_work_item_input(
                target_work_item_id.to_owned(),
                false,
                src_rel,
                match_path,
                match_output_id,
            );
        } else {
            self.spawn_scan_project_files();
        }
    }

    pub(crate) fn spawn_reveal_in_file_browser(&mut self, rel_path: String) {
        let Some(handle) = self.active_project.clone() else {
            self.context_menu = None;
            return;
        };
        let abs_path = handle.root.join(&rel_path);
        self.spawn_reveal_abs_path_in_file_browser(abs_path);
    }

    pub(crate) fn spawn_reveal_abs_path_in_file_browser(&mut self, abs_path: PathBuf) {
        self.context_menu = None;
        let Some(waker) = self.waker.clone() else {
            self.status_text = format!("Reveal in file browser: {}", abs_path.display());
            return;
        };
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("reveal-file", move || {
            let res = reveal_path_in_os_file_manager(&abs_path);
            let _ = tx.send(AppEvent::FileRevealed(res));
            waker();
        });
    }

    pub(crate) fn open_export_file_dialog(&mut self, rel_path: String, tx: &mut Tx) {
        self.context_menu = None;
        let Some(handle) = &self.active_project else {
            return;
        };
        let src_abs = handle.root.join(&rel_path);
        if !src_abs.is_file() {
            self.status_text = format!("Cannot export {rel_path}: file has not been generated yet");
            return;
        }
        let display_name = if rel_path.starts_with(&format!(
            "{}/",
            handle.project.assets_dir.trim_end_matches('/')
        )) {
            handle.project.asset_display_name(&rel_path)
        } else {
            handle.project.output_display_name_for_path(&rel_path)
        };
        let default_name = project::sanitize_export_filename(&display_name, &rel_path);
        let ext = Path::new(&rel_path)
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let filters = if !ext.is_empty() {
            vec![(format!("{} files", ext.to_ascii_uppercase()), vec![ext])]
        } else {
            Vec::new()
        };
        let opts = FileDialogOptions {
            title: "Export output to location".to_owned(),
            directory: crate::config::user_home_dir(),
            file_name: Some(default_name),
            filters,
            ..FileDialogOptions::default()
        };
        tx.save_file::<State>(opts, move |s, result, _tx| match result {
            Ok(Some(dest)) => s.spawn_export_file(src_abs.clone(), dest),
            Ok(None) => {}
            Err(err) => {
                s.status_text = format!("Export dialog unavailable: {err}");
            }
        });
    }

    pub(crate) fn spawn_export_file(&mut self, src_abs: PathBuf, dest_abs: PathBuf) {
        let Some(waker) = self.waker.clone() else {
            let res = std::fs::copy(&src_abs, &dest_abs)
                .map(|_| dest_abs)
                .map_err(|e| e.to_string());
            self.apply_event(AppEvent::FileExported(res));
            return;
        };
        let tx = self.event_tx.clone();
        self.status_text = format!("Exporting to {}...", dest_abs.display());
        let _ = rune::task::spawn("export-output-file", move || {
            if let Some(parent) = dest_abs.parent()
                && !parent.as_os_str().is_empty()
            {
                let _ = std::fs::create_dir_all(parent);
            }
            let res = std::fs::copy(&src_abs, &dest_abs)
                .map(|_| dest_abs)
                .map_err(|e| e.to_string());
            let _ = tx.send(AppEvent::FileExported(res));
            waker();
        });
    }

    pub(crate) fn restore_work_item_from_output(&mut self, record_id: String) {
        self.context_menu = None;
        // Standalone outputs (no upstream work-item chain) restore immediately without a dialog.
        let has_chain = self
            .active_project
            .as_ref()
            .and_then(|h| h.project.output_record_by_id(&record_id))
            .is_some_and(crate::project::OutputRecord::has_work_item_chain);
        if !has_chain {
            self.execute_restore_from_output(record_id, false, false);
            return;
        }
        match self.config.restore_behavior {
            RestoreBehavior::EntireChain => {
                self.execute_restore_from_output(record_id, false, false);
            }
            RestoreBehavior::SingleItem => {
                self.execute_restore_from_output(record_id, true, false);
            }
            RestoreBehavior::Ask => {
                let output_name = self
                    .active_project
                    .as_ref()
                    .and_then(|h| h.project.output_record_by_id(&record_id))
                    .map(|r| {
                        let disp = r.effective_display_name();
                        if !r.work_item_name.is_empty()
                            && !r.work_item_name.eq_ignore_ascii_case(&disp)
                        {
                            format!("{disp} (from {})", r.work_item_name)
                        } else {
                            disp
                        }
                    })
                    .unwrap_or_else(|| "Selected Output".to_owned());
                self.restore_output_modal = Some(RestoreOutputModalState {
                    record_id,
                    output_name,
                    make_default: false,
                });
            }
        }
    }

    pub(crate) fn execute_restore_from_output(
        &mut self,
        record_id: String,
        single_item: bool,
        save_as_default: bool,
    ) {
        self.restore_output_modal = None;
        if save_as_default {
            self.config.restore_behavior = if single_item {
                RestoreBehavior::SingleItem
            } else {
                RestoreBehavior::EntireChain
            };
            self.spawn_save_config();
        }
        let Some(handle) = self.active_project.as_mut() else {
            return;
        };
        let root = handle.root.clone();
        let res = if single_item {
            handle
                .project
                .restore_single_work_item_from_record(&record_id, Some(&root))
        } else {
            handle
                .project
                .restore_from_output_record(&record_id, Some(&root))
        };
        match res {
            Ok(outcome) => {
                let count = outcome.restored_work_item_ids.len();
                for id in &outcome.restored_work_item_ids {
                    self.expanded_items.insert(id.clone());
                }
                if let Some(target_id) = outcome.restored_work_item_ids.last().cloned() {
                    self.select_tree_node(TreeSelection::WorkItemConfig(target_id));
                }
                let restored_assets = outcome.restored_files.len();
                let mut status = if single_item {
                    "Restored single work item with original input references".to_owned()
                } else if count == 1 {
                    "Restored 1 work item from output snapshot".to_owned()
                } else {
                    format!("Restored {count} chained work items from output snapshot")
                };
                if restored_assets > 0 {
                    status.push_str(&format!(
                        " (recovered {restored_assets} deleted reference file(s))"
                    ));
                }
                if !outcome.missing_files.is_empty() {
                    status.push_str(&format!(" — missing: {}", outcome.missing_files.join(", ")));
                }
                self.status_text = status;
                self.mark_project_dirty();
                self.spawn_save_project();
                if restored_assets > 0 {
                    self.spawn_scan_project_files();
                }
            }
            Err(err) => {
                self.status_text = format!("Restore failed: {err}");
            }
        }
    }

    pub(crate) fn open_add_asset_file_dialog(&mut self, tx: &mut Tx) {
        self.open_add_asset_file_dialog_in_folder(None, tx);
    }

    pub(crate) fn open_add_asset_file_dialog_in_folder(
        &mut self,
        folder_id: Option<String>,
        tx: &mut Tx,
    ) {
        self.context_menu = None;
        let opts = FileDialogOptions {
            title: "Add Reference Asset(s) to Project".to_owned(),
            directory: crate::config::user_home_dir(),
            filters: vec![(
                "Images & Videos".to_owned(),
                vec![
                    "png".to_owned(),
                    "jpg".to_owned(),
                    "jpeg".to_owned(),
                    "webp".to_owned(),
                    "mp4".to_owned(),
                    "mov".to_owned(),
                    "webm".to_owned(),
                ],
            )],
            ..FileDialogOptions::default()
        };
        tx.open_files::<State>(opts, move |s, result, _tx| match result {
            Ok(Some(paths)) if !paths.is_empty() => {
                s.spawn_import_assets_to_folder(folder_id.clone(), paths);
            }
            Ok(_) => {}
            Err(err) => {
                s.status_text = format!("Asset picker unavailable: {err}");
            }
        });
    }

    pub(crate) fn request_model_change(
        &mut self,
        work_item_id: String,
        is_audio: bool,
        new_model_id: String,
        detected_adapter: Option<crate::project::ModelAdapter>,
    ) {
        self.open_dropdown = None;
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
        let current_model_id = if is_audio {
            wi.audio.model_id.clone()
        } else {
            wi.model_id.clone()
        };
        if current_model_id == new_model_id {
            return;
        }
        // First-time model selection (tuning was disabled) applies immediately without warning.
        if !current_model_id.trim().is_empty() && self.config.confirm_model_change_reset {
            self.model_change_confirm = Some(ModelChangeConfirmState {
                work_item_id,
                work_item_name: wi.name.clone(),
                is_audio,
                from_model_id: current_model_id,
                to_model_id: new_model_id,
                detected_adapter,
                dont_ask_again: false,
            });
            return;
        }
        self.execute_model_change(
            work_item_id,
            is_audio,
            new_model_id,
            detected_adapter,
            false,
        );
    }

    pub(crate) fn execute_model_change(
        &mut self,
        work_item_id: String,
        is_audio: bool,
        new_model_id: String,
        detected_adapter: Option<crate::project::ModelAdapter>,
        disable_warning: bool,
    ) {
        self.model_change_confirm = None;
        if disable_warning && self.config.confirm_model_change_reset {
            self.config.confirm_model_change_reset = false;
            self.settings_json_edit =
                TextEdit::new(serde_json::to_string_pretty(&self.config).unwrap_or_default());
            self.spawn_save_config();
        }
        let mut redirect_sel: Option<TreeSelection> = None;
        let status_label;
        if let Some(handle) = self.active_project.as_mut()
            && let Some(wi) = handle
                .project
                .work_items
                .iter_mut()
                .find(|w| w.id == work_item_id)
        {
            if is_audio {
                wi.audio
                    .select_model_with_adapter(new_model_id.clone(), detected_adapter);
                if !wi.audio.capabilities().uses_negative_prompt
                    && matches!(
                        &self.tree_selection,
                        TreeSelection::WorkItemAudioNegative(id)
                            | TreeSelection::WorkItemAudioExpandedNegativePrompt(id)
                            if id == &work_item_id
                    )
                {
                    redirect_sel = Some(TreeSelection::WorkItemAudioPrompt(work_item_id.clone()));
                }
                status_label = format!(
                    "Set {} audio model to {} (tuning reset to defaults)",
                    wi.name, new_model_id
                );
            } else {
                wi.select_model(new_model_id.clone(), detected_adapter);
                let next_caps = wi.adapter.capabilities(&wi.model_id);
                if !next_caps.uses_prompt
                    && matches!(
                        &self.tree_selection,
                        TreeSelection::WorkItemPrompt(id)
                            | TreeSelection::WorkItemExpandedPrompt(id)
                            | TreeSelection::WorkItemNegative(id)
                            | TreeSelection::WorkItemExpandedNegativePrompt(id)
                            if id == &work_item_id
                    )
                {
                    redirect_sel = Some(TreeSelection::WorkItemConfig(work_item_id.clone()));
                } else if !next_caps.uses_negative_prompt
                    && matches!(
                        &self.tree_selection,
                        TreeSelection::WorkItemNegative(id)
                            | TreeSelection::WorkItemExpandedNegativePrompt(id)
                            if id == &work_item_id
                    )
                {
                    redirect_sel = Some(TreeSelection::WorkItemPrompt(work_item_id.clone()));
                }
                status_label = if wi.is_video_post_process() {
                    format!("Switched {} to Video Post-Process mode", wi.name)
                } else {
                    format!(
                        "Set {} model to {} (tuning reset to defaults)",
                        wi.name, new_model_id
                    )
                };
            }
        } else {
            return;
        }
        if let Some(sel) = redirect_sel {
            self.tree_selection = sel;
        }
        self.sync_simple_edits_from_selection();
        self.sync_json_editor_from_selection();
        self.mark_project_dirty();
        self.schedule_autosave();
        self.status_text = status_label;
    }

    pub(crate) fn request_delete_output(
        &mut self,
        rel_path: String,
        output_record_id: Option<String>,
    ) {
        self.context_menu = None;
        if self.config.confirm_delete_output {
            self.delete_output_confirm = Some(DeleteOutputConfirmState {
                rel_path,
                output_record_id,
                dont_ask_again: false,
            });
        } else {
            self.execute_delete_output(rel_path, output_record_id, false);
        }
    }

    pub(crate) fn execute_delete_output(
        &mut self,
        rel_path: String,
        output_record_id: Option<String>,
        disable_confirm: bool,
    ) {
        self.delete_output_confirm = None;
        if disable_confirm && self.config.confirm_delete_output {
            self.config.confirm_delete_output = false;
            self.spawn_save_config();
        }
        let res = self.execute_delete_output_inner(rel_path.clone(), output_record_id, false);
        match res {
            Ok(true) => {
                self.status_text =
                    format!("Deleted output: {rel_path} (preserved work item reference)");
            }
            Ok(false) => {
                self.status_text = format!("Deleted output: {rel_path}");
            }
            Err(err) => {
                self.status_text = err;
            }
        }
    }

    fn execute_delete_output_inner(
        &mut self,
        rel_path: String,
        output_record_id: Option<String>,
        defer_save_and_scan: bool,
    ) -> Result<bool, String> {
        // Release any open media handle first so Windows does not fail with ERROR_SHARING_VIOLATION.
        let was_previewing_media = self.media_player_path.as_deref() == Some(rel_path.as_str());
        if was_previewing_media {
            self.clear_media_preview();
        }
        let Some(handle) = self.active_project.as_mut() else {
            return Ok(false);
        };
        let root = handle.root.clone();
        // Safety net: preserve any live or queued work item reference pointing at this output
        // before unlinking the file from `outputs/`.
        let preserved = handle.project.preserve_reference_on_work_items(
            &root,
            Some(&rel_path),
            output_record_id.as_deref(),
        );
        let abs = root.join(&rel_path);
        if abs.is_file()
            && let Err(err) = std::fs::remove_file(&abs)
        {
            if was_previewing_media {
                self.spawn_load_preview(rel_path.clone());
            }
            return Err(format!("Failed to delete output {rel_path}: {err}"));
        }
        // Remove matching OutputRecord(s) from history and clean up `outputs_tree`.
        let removed_ids: Vec<String> = handle
            .project
            .output_history
            .iter()
            .filter(|r| {
                r.path == rel_path || output_record_id.as_deref().is_some_and(|oid| r.id == oid)
            })
            .map(|r| r.id.clone())
            .collect();
        handle.project.output_history.retain(|r| {
            r.path != rel_path && output_record_id.as_deref().is_none_or(|oid| r.id != oid)
        });
        for rid in &removed_ids {
            handle.project.outputs_tree.remove_item(rid);
            self.selected_outputs.remove(rid);
            self.completed_queue_outputs
                .retain(|_, rec_id| rec_id != rid);
        }
        handle.project.outputs_tree.remove_item(&rel_path);
        self.selected_outputs.remove(&rel_path);
        if let Some(oid) = output_record_id.as_deref() {
            handle.project.outputs_tree.remove_item(oid);
            self.selected_outputs.remove(oid);
            self.completed_queue_outputs
                .retain(|_, rec_id| rec_id != oid);
            if self
                .restore_output_modal
                .as_ref()
                .is_some_and(|m| m.record_id == oid)
            {
                self.restore_output_modal = None;
            }
        }
        let mut all_removed_ids = removed_ids.clone();
        if let Some(oid) = output_record_id.as_deref()
            && !all_removed_ids.iter().any(|id| id == oid)
        {
            all_removed_ids.push(oid.to_owned());
        }
        let removed_paths = [rel_path.clone()];
        for wi in &mut handle.project.work_items {
            if wi.kind == WorkItemKind::CharacterDataset {
                wi.tuning
                    .character_dataset
                    .prune_missing_outputs(&all_removed_ids, &removed_paths);
            }
        }
        self.inspected_character_candidates
            .retain(|_, oid| !all_removed_ids.iter().any(|r| r == oid));
        handle.project.assets_tree.remove_item(&rel_path);
        self.selected_assets.remove(&rel_path);
        self.preview_image_lru.retain(|e| e.abs_path != abs);
        if matches!(
            &self.active_rename,
            Some(ActiveRenameTarget::Output { rel_path: rp, .. }) if rp == &rel_path
        ) {
            self.cancel_active_rename();
        }
        if self.tree_selection == TreeSelection::AssetFile(rel_path.clone())
            || self.tree_selection == TreeSelection::OutputFile(rel_path.clone())
        {
            self.select_tree_node(TreeSelection::SystemConfig);
            self.preview = PreviewContent::Empty;
        }
        match &self.preview {
            PreviewContent::Image { rel_path: p, .. }
            | PreviewContent::Video { rel_path: p, .. }
            | PreviewContent::Audio { rel_path: p, .. }
            | PreviewContent::Missing(p)
                if *p == rel_path =>
            {
                self.clear_media_preview();
                self.preview = PreviewContent::Empty;
            }
            _ => {}
        }
        self.sync_json_editor_from_selection();
        self.mark_project_dirty();
        if !defer_save_and_scan {
            self.spawn_save_project();
            self.spawn_prune_provenance_and_rescan();
        }
        Ok(preserved)
    }

    pub(crate) fn request_delete_asset(&mut self, rel_path: String) {
        self.context_menu = None;
        if self.config.confirm_delete_asset {
            self.delete_asset_confirm = Some(DeleteAssetConfirmState {
                rel_path,
                dont_ask_again: false,
            });
        } else {
            self.execute_delete_asset(rel_path, false);
        }
    }

    pub(crate) fn execute_delete_asset(&mut self, rel_path: String, disable_confirm: bool) {
        self.delete_asset_confirm = None;
        if disable_confirm && self.config.confirm_delete_asset {
            self.config.confirm_delete_asset = false;
            self.spawn_save_config();
        }
        match self.execute_delete_asset_inner(rel_path.clone(), false) {
            Ok(true) => {
                self.status_text = format!(
                    "Deleted project asset copy: {rel_path} (preserved work item reference)"
                );
            }
            Ok(false) => {
                self.status_text = format!("Deleted project asset copy: {rel_path}");
            }
            Err(err) => {
                self.status_text = err;
            }
        }
    }

    fn execute_delete_asset_inner(
        &mut self,
        rel_path: String,
        defer_save_and_scan: bool,
    ) -> Result<bool, String> {
        let was_previewing_media = self.media_player_path.as_deref() == Some(rel_path.as_str());
        if was_previewing_media {
            self.clear_media_preview();
        }
        let Some(handle) = self.active_project.as_mut() else {
            return Ok(false);
        };
        let root = handle.root.clone();
        // Safety net: if any legacy work item or in-flight attach still points directly at
        // `assets/<file>`, snapshot it into `.provenance/` before removing the `assets/` copy.
        let preserved =
            handle
                .project
                .preserve_reference_on_work_items(&root, Some(&rel_path), None);
        let abs = root.join(&rel_path);
        if abs.is_file()
            && let Err(err) = std::fs::remove_file(&abs)
        {
            if was_previewing_media {
                self.spawn_load_preview(rel_path.clone());
            }
            return Err(format!("Failed to delete asset {rel_path}: {err}"));
        }
        handle.project.assets_tree.remove_item(&rel_path);
        self.selected_assets.remove(&rel_path);
        self.preview_image_lru.retain(|e| e.abs_path != abs);
        if matches!(
            &self.active_rename,
            Some(ActiveRenameTarget::Asset { rel_path: rp, .. }) if rp == &rel_path
        ) {
            self.cancel_active_rename();
        }
        if self.tree_selection == TreeSelection::AssetFile(rel_path.clone())
            || self.tree_selection == TreeSelection::OutputFile(rel_path.clone())
        {
            self.select_tree_node(TreeSelection::SystemConfig);
            self.preview = PreviewContent::Empty;
        }
        match &self.preview {
            PreviewContent::Image { rel_path: p, .. }
            | PreviewContent::Video { rel_path: p, .. }
            | PreviewContent::Audio { rel_path: p, .. }
            | PreviewContent::Missing(p)
                if *p == rel_path =>
            {
                self.clear_media_preview();
                self.preview = PreviewContent::Empty;
            }
            _ => {}
        }
        self.sync_json_editor_from_selection();
        self.mark_project_dirty();
        if !defer_save_and_scan {
            self.spawn_save_project();
            self.spawn_scan_project_files();
        }
        Ok(preserved)
    }

    pub(crate) fn spawn_clear_all_outputs(&mut self) {
        self.clear_outputs_modal_open = false;
        let (root, output_dir, preserved_any) = {
            let Some(handle) = self.active_project.as_mut() else {
                return;
            };
            let root = handle.root.clone();
            let output_dir = handle.project.output_dir.clone();
            let output_refs: Vec<(String, String)> = handle
                .project
                .output_history
                .iter()
                .map(|r| (r.path.clone(), r.id.clone()))
                .collect();
            let mut preserved_any = false;
            for (rel, oid) in &output_refs {
                preserved_any |= handle.project.preserve_reference_on_work_items(
                    &root,
                    Some(rel.as_str()),
                    Some(oid.as_str()),
                );
            }
            let direct_output_paths: Vec<String> = handle
                .project
                .work_items
                .iter()
                .flat_map(|wi| wi.inputs.iter().chain(wi.audio.inputs.iter()))
                .filter_map(|inp| match inp {
                    WorkInput::AssetFile { path, .. }
                        if path.starts_with(&format!("{output_dir}/")) =>
                    {
                        Some(path.clone())
                    }
                    _ => None,
                })
                .collect();
            for rel in &direct_output_paths {
                preserved_any |= handle.project.preserve_reference_on_work_items(
                    &root,
                    Some(rel.as_str()),
                    None,
                );
            }
            (root, output_dir, preserved_any)
        };
        if preserved_any {
            self.mark_project_dirty();
            self.spawn_save_project();
        }
        let Some(waker) = self.waker.clone() else {
            let res = project::clear_outputs_on_disk(&root, &output_dir).map_err(|e| e.to_string());
            self.apply_event(AppEvent::OutputsCleared {
                project_root: root,
                result: res,
            });
            return;
        };
        let tx = self.event_tx.clone();
        self.status_text = "Clearing all outputs...".to_owned();
        let _ = rune::task::spawn("clear-outputs", move || {
            let res = project::clear_outputs_on_disk(&root, &output_dir).map_err(|e| e.to_string());
            let _ = tx.send(AppEvent::OutputsCleared {
                project_root: root,
                result: res,
            });
            waker();
        });
    }

    /// Authoritative catalog of all visible outputs (tracked `OutputRecord`s newest-first,
    /// followed by any untracked files in `outputs/`), keyed by `OutputRecord::id` (or `rel_path`
    /// for untracked files). Shared by `tree.rs`, `visible_tree_nodes`, and `outputs_tree` ops.
    pub(crate) fn output_catalog(&self) -> (Vec<String>, OutputCatalogMap) {
        let mut keys = Vec::new();
        let mut map = std::collections::BTreeMap::new();
        let Some(handle) = &self.active_project else {
            return (keys, map);
        };
        let mut seen_paths = std::collections::BTreeSet::new();
        for rec in &handle.project.output_history {
            if seen_paths.insert(rec.path.clone()) {
                let sz = self
                    .project_files
                    .file_sizes
                    .get(&rec.path)
                    .copied()
                    .or(Some(rec.size_bytes));
                let disp = handle.project.output_display_name(rec);
                keys.push(rec.id.clone());
                map.insert(
                    rec.id.clone(),
                    (rec.path.clone(), disp, Some(rec.id.clone()), sz),
                );
            }
        }
        for rel in &self.project_files.outputs {
            if seen_paths.insert(rel.clone()) {
                let sz = self.project_files.file_sizes.get(rel).copied();
                let disp = handle.project.output_display_name_for_path(rel);
                keys.push(rel.clone());
                map.insert(rel.clone(), (rel.clone(), disp, None, sz));
            }
        }
        (keys, map)
    }

    pub(crate) fn output_key_for_path(&self, rel_path: &str) -> String {
        self.active_project
            .as_ref()
            .and_then(|h| h.project.output_record_by_path(rel_path))
            .map(|r| r.id.clone())
            .unwrap_or_else(|| rel_path.to_owned())
    }

    pub(crate) fn reconcile_section_tree_in_place(&mut self, section: TreeSectionKind) {
        let valid_items = match section {
            TreeSectionKind::Assets => self.project_files.assets.clone(),
            TreeSectionKind::Outputs => self.output_catalog().0,
        };
        let insert_at_top = section == TreeSectionKind::Outputs;
        if let Some(handle) = self.active_project.as_mut() {
            handle
                .project
                .section_tree_mut(section)
                .reconcile(&valid_items, insert_at_top);
        }
    }

    pub(crate) fn create_folder_and_rename_tx(
        &mut self,
        section: TreeSectionKind,
        parent_id: Option<String>,
        tx: &mut Tx,
    ) {
        self.context_menu = None;
        self.open_dropdown = None;
        if self.active_project.is_none() {
            return;
        }
        match section {
            TreeSectionKind::Assets => self.assets_collapsed = false,
            TreeSectionKind::Outputs => self.outputs_collapsed = false,
        }
        self.reconcile_section_tree_in_place(section);
        let folder_id = {
            let Some(handle) = self.active_project.as_mut() else {
                return;
            };
            handle
                .project
                .section_tree_mut(section)
                .create_folder(parent_id.as_deref(), "New Folder")
        };
        self.status_text = format!("Created new {} folder", section.label());
        self.mark_project_dirty();
        self.spawn_save_project();
        self.begin_rename_folder_tx(section, folder_id, tx);
    }

    pub(crate) fn toggle_folder_collapsed(&mut self, section: TreeSectionKind, folder_id: &str) {
        let mut changed = false;
        if let Some(handle) = self.active_project.as_mut()
            && let Some(f) = handle
                .project
                .section_tree_mut(section)
                .folder_mut(folder_id)
        {
            f.collapsed = !f.collapsed;
            changed = true;
        }
        self.tree_nav_focus = Some(match section {
            TreeSectionKind::Assets => TreeNavNode::AssetFolder(folder_id.to_owned()),
            TreeSectionKind::Outputs => TreeNavNode::OutputFolder(folder_id.to_owned()),
        });
        if changed {
            self.mark_project_dirty();
        }
    }

    pub(crate) fn set_all_folders_collapsed(
        &mut self,
        section: TreeSectionKind,
        subtree_root: Option<&str>,
        collapsed: bool,
    ) {
        self.context_menu = None;
        let changed = self.active_project.as_mut().is_some_and(|h| {
            h.project
                .section_tree_mut(section)
                .set_all_folders_collapsed(subtree_root, collapsed)
        });
        if changed {
            self.mark_project_dirty();
            self.spawn_save_project();
        }
    }

    pub(crate) fn request_delete_folder(&mut self, section: TreeSectionKind, folder_id: String) {
        self.context_menu = None;
        self.reconcile_section_tree_in_place(section);
        let info = self.active_project.as_ref().and_then(|h| {
            let tree = h.project.section_tree(section);
            let folder = tree.folder(&folder_id)?;
            let item_count = tree.collect_descendant_items(&folder_id).len();
            let folder_count = tree
                .collect_descendant_folders(&folder_id)
                .len()
                .saturating_sub(1);
            Some((folder.name.clone(), item_count, folder_count))
        });
        let Some((folder_name, descendant_item_count, descendant_folder_count)) = info else {
            return;
        };
        if descendant_item_count == 0 && descendant_folder_count == 0 {
            self.execute_delete_folder(section, folder_id, false);
        } else {
            self.delete_folder_confirm = Some(DeleteFolderConfirmState {
                section,
                folder_id,
                folder_name,
                descendant_item_count,
                descendant_folder_count,
            });
        }
    }

    pub(crate) fn execute_delete_folder(
        &mut self,
        section: TreeSectionKind,
        folder_id: String,
        delete_contents: bool,
    ) {
        self.delete_folder_confirm = None;
        self.reconcile_section_tree_in_place(section);
        if !delete_contents {
            let removed = self.active_project.as_mut().is_some_and(|h| {
                let ok = h
                    .project
                    .section_tree_mut(section)
                    .delete_folder_keep_contents(&folder_id);
                if ok
                    && section == TreeSectionKind::Outputs
                    && let Some(qf) = h.project.queue_output_folder_id.as_deref()
                    && h.project.outputs_tree.folder(qf).is_none()
                {
                    h.project.queue_output_folder_id = None;
                }
                ok
            });
            if removed {
                if matches!(
                    &self.active_rename,
                    Some(ActiveRenameTarget::Folder { folder_id: fid, .. }) if fid == &folder_id
                ) {
                    self.cancel_active_rename();
                }
                self.status_text = format!(
                    "Deleted {} folder (moved any contents to parent)",
                    section.label()
                );
                self.mark_project_dirty();
                self.spawn_save_project();
            }
            return;
        }

        // Delete folder and permanently delete all descendant items using existing safety nets.
        let (removed_keys, output_targets): (Vec<String>, Vec<(String, Option<String>)>) = {
            let Some(handle) = self.active_project.as_mut() else {
                return;
            };
            let keys = handle
                .project
                .section_tree_mut(section)
                .delete_folder_and_descendants(&folder_id);
            if section == TreeSectionKind::Outputs
                && let Some(qf) = handle.project.queue_output_folder_id.as_deref()
                && handle.project.outputs_tree.folder(qf).is_none()
            {
                handle.project.queue_output_folder_id = None;
            }
            let out_targets = if section == TreeSectionKind::Outputs {
                keys.iter()
                    .map(|k| {
                        if let Some(rec) = handle.project.output_record_by_id(k) {
                            (rec.path.clone(), Some(rec.id.clone()))
                        } else {
                            (k.clone(), None)
                        }
                    })
                    .collect()
            } else {
                Vec::new()
            };
            (keys, out_targets)
        };
        self.cancel_active_rename();
        let mut errors = Vec::new();
        let mut deleted_count = 0usize;
        match section {
            TreeSectionKind::Assets => {
                for rel in &removed_keys {
                    match self.execute_delete_asset_inner(rel.clone(), true) {
                        Ok(_) => deleted_count += 1,
                        Err(e) => errors.push(e),
                    }
                }
            }
            TreeSectionKind::Outputs => {
                for (rel, oid) in output_targets {
                    match self.execute_delete_output_inner(rel, oid, true) {
                        Ok(_) => deleted_count += 1,
                        Err(e) => errors.push(e),
                    }
                }
            }
        }
        if matches!(
            &self.tree_nav_focus,
            Some(TreeNavNode::AssetFolder(fid)) if section == TreeSectionKind::Assets && fid == &folder_id
        ) || matches!(
            &self.tree_nav_focus,
            Some(TreeNavNode::OutputFolder(fid)) if section == TreeSectionKind::Outputs && fid == &folder_id
        ) {
            self.tree_nav_focus = None;
        }
        self.status_text = if errors.is_empty() {
            format!(
                "Deleted {} folder and {deleted_count} item(s)",
                section.label()
            )
        } else {
            format!(
                "Deleted {} folder ({deleted_count} removed, {} failed: {})",
                section.label(),
                errors.len(),
                errors[0]
            )
        };
        self.mark_project_dirty();
        self.spawn_save_project();
        if section == TreeSectionKind::Outputs {
            self.spawn_prune_provenance_and_rescan();
        } else {
            self.spawn_scan_project_files();
        }
    }

    /// Scans either all Outputs (`folder_id == None`) or a specific Outputs virtual folder and
    /// its nested subfolders (`folder_id == Some(fid)`) for outputs not tied to any live or
    /// queued work item, and prompts the user with a confirmation modal before deleting them.
    pub(crate) fn request_delete_unlinked_outputs(&mut self, folder_id: Option<String>) {
        self.context_menu = None;
        self.flush_active_editor_into_project();
        let Some(handle) = self.active_project.as_ref() else {
            return;
        };
        let scope_label = match folder_id.as_deref() {
            Some(fid) => {
                let Some(folder) = handle.project.outputs_tree.folder(fid) else {
                    self.status_text = "Selected Outputs folder no longer exists.".to_owned();
                    return;
                };
                format!("folder \"{}\"", folder.name)
            }
            None => "Outputs".to_owned(),
        };
        let (unlinked, linked_kept_count) = handle.project.find_unlinked_outputs(
            folder_id.as_deref(),
            &self.project_files.outputs,
            &self.active_queue_snapshots,
            &self.completed_queue_outputs,
        );
        if unlinked.is_empty() {
            self.status_text = if folder_id.is_some() {
                format!(
                    "No unlinked outputs found in {scope_label} ({linked_kept_count} linked output(s) kept)"
                )
            } else {
                format!(
                    "No unlinked outputs found — all {linked_kept_count} output(s) are tied to work items"
                )
            };
            return;
        }
        let mut targets = Vec::with_capacity(unlinked.len());
        let mut display_names = Vec::with_capacity(unlinked.len());
        let mut total_bytes: u64 = 0;
        for entry in unlinked {
            let sz = self
                .project_files
                .file_sizes
                .get(&entry.rel_path)
                .copied()
                .unwrap_or(entry.size_bytes);
            total_bytes = total_bytes.saturating_add(sz);
            targets.push((entry.rel_path, entry.output_record_id));
            display_names.push(entry.display_name);
        }
        self.delete_unlinked_outputs_confirm = Some(crate::DeleteUnlinkedOutputsConfirmState {
            scope_label,
            targets,
            display_names,
            total_bytes,
            linked_kept_count,
        });
    }

    /// Executes a confirmed bulk deletion of all unlinked outputs in the selected scope.
    /// Disk removals run off the Rune UI thread when a `Waker` is attached.
    pub(crate) fn execute_delete_unlinked_outputs(&mut self) {
        let Some(confirm) = self.delete_unlinked_outputs_confirm.take() else {
            return;
        };
        // Release any preview media handle referencing a target so Windows doesn't hit ERROR_SHARING_VIOLATION.
        if let Some(active_media) = self.media_player_path.clone()
            && confirm.targets.iter().any(|(rel, _)| rel == &active_media)
        {
            self.clear_media_preview();
        }
        let mut to_remove_files: Vec<std::path::PathBuf> =
            Vec::with_capacity(confirm.targets.len());
        let mut deleted_count = 0usize;
        let mut all_removed_ids: Vec<String> = Vec::new();
        let mut all_removed_paths: Vec<String> = Vec::new();
        let mut clear_selection = false;
        let mut clear_preview = false;
        let mut cancel_rename = false;
        let root: std::path::PathBuf;
        {
            let Some(handle) = self.active_project.as_mut() else {
                return;
            };
            root = handle.root.clone();
            for (rel_path, output_record_id) in confirm.targets {
                let abs = root.join(&rel_path);
                let _ = handle.project.preserve_reference_on_work_items(
                    &root,
                    Some(&rel_path),
                    output_record_id.as_deref(),
                );
                to_remove_files.push(abs.clone());
                let removed_ids: Vec<String> = handle
                    .project
                    .output_history
                    .iter()
                    .filter(|r| {
                        r.path == rel_path
                            || output_record_id.as_deref().is_some_and(|oid| r.id == oid)
                    })
                    .map(|r| r.id.clone())
                    .collect();
                handle.project.output_history.retain(|r| {
                    r.path != rel_path && output_record_id.as_deref().is_none_or(|oid| r.id != oid)
                });
                for rid in &removed_ids {
                    handle.project.outputs_tree.remove_item(rid);
                    self.selected_outputs.remove(rid);
                    self.completed_queue_outputs
                        .retain(|_, rec_id| rec_id != rid);
                }
                handle.project.outputs_tree.remove_item(&rel_path);
                self.selected_outputs.remove(&rel_path);
                if let Some(oid) = output_record_id.as_deref() {
                    handle.project.outputs_tree.remove_item(oid);
                    self.selected_outputs.remove(oid);
                    self.completed_queue_outputs
                        .retain(|_, rec_id| rec_id != oid);
                    if self
                        .restore_output_modal
                        .as_ref()
                        .is_some_and(|m| m.record_id == oid)
                    {
                        self.restore_output_modal = None;
                    }
                }
                all_removed_ids.extend(removed_ids);
                if let Some(oid) = output_record_id
                    && !all_removed_ids.iter().any(|id| id == &oid)
                {
                    all_removed_ids.push(oid);
                }
                handle.project.assets_tree.remove_item(&rel_path);
                self.selected_assets.remove(&rel_path);
                self.preview_image_lru.retain(|e| e.abs_path != abs);
                if matches!(
                    &self.active_rename,
                    Some(ActiveRenameTarget::Output { rel_path: rp, .. }) if rp == &rel_path
                ) {
                    cancel_rename = true;
                }
                if self.tree_selection == TreeSelection::AssetFile(rel_path.clone())
                    || self.tree_selection == TreeSelection::OutputFile(rel_path.clone())
                {
                    clear_selection = true;
                    clear_preview = true;
                }
                match &self.preview {
                    PreviewContent::Image { rel_path: p, .. }
                    | PreviewContent::Video { rel_path: p, .. }
                    | PreviewContent::Audio { rel_path: p, .. }
                    | PreviewContent::Missing(p)
                        if *p == rel_path =>
                    {
                        clear_preview = true;
                    }
                    _ => {}
                }
                all_removed_paths.push(rel_path);
                deleted_count += 1;
            }
            for wi in &mut handle.project.work_items {
                if wi.kind == WorkItemKind::CharacterDataset {
                    wi.tuning
                        .character_dataset
                        .prune_missing_outputs(&all_removed_ids, &all_removed_paths);
                }
            }
        }
        self.inspected_character_candidates
            .retain(|_, oid| !all_removed_ids.iter().any(|r| r == oid));
        if cancel_rename {
            self.cancel_active_rename();
        }
        if clear_selection {
            self.select_tree_node(TreeSelection::SystemConfig);
        }
        if clear_preview {
            self.clear_media_preview();
            self.preview = PreviewContent::Empty;
        }
        self.sync_json_editor_from_selection();
        self.mark_project_dirty();
        self.spawn_save_project();

        let freed_str = if confirm.total_bytes > 0 {
            format!(
                " ({} freed)",
                crate::hf::cache::format_bytes(confirm.total_bytes)
            )
        } else {
            String::new()
        };
        let scope_label = confirm.scope_label;
        if let Some(waker) = self.waker.clone() {
            let proj_bg = self
                .active_project
                .as_ref()
                .map(|h| h.project.clone())
                .unwrap();
            let extra_live = self.collect_inflight_provenance_blobs_for(&root);
            let expected_epoch = project::current_provenance_epoch();
            let tx = self.event_tx.clone();
            let root_bg = root.clone();
            self.status_text = format!("Deleting {deleted_count} unlinked output(s)...");
            let _ = rune::task::spawn("delete-unlinked-outputs", move || {
                let mut errors = Vec::new();
                for abs in to_remove_files {
                    if abs.is_file()
                        && let Err(err) = std::fs::remove_file(&abs)
                    {
                        errors.push(format!("{}: {err}", abs.display()));
                    }
                }
                let _ = project::prune_project_provenance_blobs_with_extra(
                    &root_bg,
                    &proj_bg,
                    &extra_live,
                    Some(expected_epoch),
                );
                let snapshot = ProjectFilesSnapshot::scan(&root_bg, &proj_bg);
                let _ = tx.send(AppEvent::ProjectFilesScanned {
                    project_root: root_bg,
                    snapshot,
                });
                let msg = if errors.is_empty() {
                    format!(
                        "Deleted {deleted_count} unlinked output(s){freed_str} from {scope_label}"
                    )
                } else {
                    format!(
                        "Deleted {deleted_count} unlinked output(s) from {scope_label} ({} failed: {})",
                        errors.len(),
                        errors[0]
                    )
                };
                let _ = tx.send(AppEvent::StatusMessage(msg));
                waker();
            });
        } else {
            let mut errors = Vec::new();
            for abs in to_remove_files {
                if abs.is_file()
                    && let Err(err) = std::fs::remove_file(&abs)
                {
                    errors.push(format!("{}: {err}", abs.display()));
                }
            }
            self.status_text = if errors.is_empty() {
                format!("Deleted {deleted_count} unlinked output(s){freed_str} from {scope_label}")
            } else {
                format!(
                    "Deleted {deleted_count} unlinked output(s) from {scope_label} ({} failed: {})",
                    errors.len(),
                    errors[0]
                )
            };
            self.spawn_prune_provenance_and_rescan();
        }
    }

    pub(crate) fn dragged_entries_for_section(
        &self,
        section: TreeSectionKind,
        dragged: &LigmaDragItem,
    ) -> Vec<OrganizedEntry> {
        match (section, dragged) {
            (TreeSectionKind::Assets, LigmaDragItem::Asset { rel_path }) => {
                vec![OrganizedEntry::Item {
                    key: rel_path.clone(),
                }]
            }
            (TreeSectionKind::Assets, LigmaDragItem::MultiAssets { rel_paths }) => rel_paths
                .iter()
                .map(|r| OrganizedEntry::Item { key: r.clone() })
                .collect(),
            (
                TreeSectionKind::Outputs,
                LigmaDragItem::Output {
                    output_id,
                    rel_path,
                },
            ) => vec![OrganizedEntry::Item {
                key: output_id
                    .clone()
                    .unwrap_or_else(|| self.output_key_for_path(rel_path)),
            }],
            (TreeSectionKind::Outputs, LigmaDragItem::MultiOutputs { items }) => items
                .iter()
                .map(|(output_id, rel_path)| OrganizedEntry::Item {
                    key: output_id
                        .clone()
                        .unwrap_or_else(|| self.output_key_for_path(rel_path)),
                })
                .collect(),
            (
                sec,
                LigmaDragItem::Folder {
                    section: drag_sec,
                    folder_id,
                },
            ) if sec == *drag_sec => vec![OrganizedEntry::Folder {
                id: folder_id.clone(),
            }],
            _ => Vec::new(),
        }
    }

    pub(crate) fn can_drop_in_section_folder(
        &self,
        section: TreeSectionKind,
        dragged: &LigmaDragItem,
        target_folder_id: Option<&str>,
    ) -> bool {
        let entries = self.dragged_entries_for_section(section, dragged);
        if entries.is_empty() {
            return false;
        }
        for entry in entries {
            if let OrganizedEntry::Folder { id: moving_id } = entry
                && let Some(dest_id) = target_folder_id
                && let Some(handle) = &self.active_project
                && handle
                    .project
                    .section_tree(section)
                    .is_same_or_descendant(&moving_id, dest_id)
            {
                return false;
            }
        }
        true
    }

    pub(crate) fn move_dragged_entry_into_folder(
        &mut self,
        section: TreeSectionKind,
        dragged: &LigmaDragItem,
        target_folder_id: Option<&str>,
    ) {
        self.drag_hover_target = None;
        let entries = self.dragged_entries_for_section(section, dragged);
        if entries.is_empty() {
            return;
        }
        let is_multi = entries.len() > 1;
        self.reconcile_section_tree_in_place(section);
        let mut moved = 0usize;
        let mut last_err: Option<String> = None;
        {
            let Some(handle) = self.active_project.as_mut() else {
                return;
            };
            let tree = handle.project.section_tree_mut(section);
            for entry in entries {
                match tree.move_entry(entry, target_folder_id, None) {
                    Ok(()) => moved += 1,
                    Err(err) => last_err = Some(err),
                }
            }
        }
        if moved > 0 {
            if is_multi {
                self.clear_multi_selection();
                self.status_text = if target_folder_id.is_some() {
                    format!("Moved {moved} item(s) into {} folder", section.label())
                } else {
                    format!("Moved {moved} item(s) to {} root", section.label())
                };
            } else {
                self.status_text = if target_folder_id.is_some() {
                    format!("Moved item into {} folder", section.label())
                } else {
                    format!("Moved item to {} root", section.label())
                };
            }
            self.mark_project_dirty();
            self.spawn_save_project();
        } else if let Some(err) = last_err {
            self.status_text = err;
        }
    }

    pub(crate) fn move_dragged_entry_relative(
        &mut self,
        section: TreeSectionKind,
        dragged: &LigmaDragItem,
        anchor: OrganizedEntry,
        after: bool,
    ) {
        self.drag_hover_target = None;
        let entries = self.dragged_entries_for_section(section, dragged);
        if entries.is_empty() || entries.contains(&anchor) {
            return;
        }
        let is_multi = entries.len() > 1;
        self.reconcile_section_tree_in_place(section);
        let mut moved = 0usize;
        let mut last_err: Option<String> = None;
        {
            let Some(handle) = self.active_project.as_mut() else {
                return;
            };
            let tree = handle.project.section_tree_mut(section);
            let mut cur_anchor = anchor;
            for entry in entries {
                let res = tree.move_entry_relative(entry.clone(), &cur_anchor, after);
                match res {
                    Ok(()) => {
                        moved += 1;
                        if after {
                            cur_anchor = entry;
                        }
                    }
                    Err(err) => last_err = Some(err),
                }
            }
        }
        if moved > 0 {
            if is_multi {
                self.clear_multi_selection();
                self.status_text = format!("Reordered {moved} {} item(s)", section.label());
            } else {
                self.status_text = format!("Reordered {}", section.label());
            }
            self.mark_project_dirty();
            self.spawn_save_project();
        } else if let Some(err) = last_err {
            self.status_text = err;
        }
    }

    pub(crate) fn clear_multi_selection(&mut self) {
        self.selected_assets.clear();
        self.selected_outputs.clear();
        self.asset_selection_anchor = None;
        self.output_selection_anchor = None;
        if matches!(
            self.open_dropdown.as_deref(),
            Some("move-selected-assets" | "move-selected-outputs")
        ) {
            self.open_dropdown = None;
        }
    }

    /// Returns all currently visible item keys in `section` in top-to-bottom visual DFS order
    /// (respecting collapsed folders).
    pub(crate) fn visible_section_item_keys(&self, section: TreeSectionKind) -> Vec<String> {
        let Some(handle) = &self.active_project else {
            return Vec::new();
        };
        let mut out = Vec::new();
        match section {
            TreeSectionKind::Assets => {
                if self.assets_collapsed {
                    return out;
                }
                let eff = handle
                    .project
                    .assets_tree
                    .effective_children(&self.project_files.assets, false);
                fn collect(
                    tree: &project::SectionTree,
                    eff: &std::collections::BTreeMap<String, Vec<OrganizedEntry>>,
                    container: &str,
                    out: &mut Vec<String>,
                ) {
                    let Some(entries) = eff.get(container) else {
                        return;
                    };
                    for entry in entries {
                        match entry {
                            OrganizedEntry::Folder { id } => {
                                if !tree.folder(id).is_some_and(|f| f.collapsed) {
                                    collect(tree, eff, id, out);
                                }
                            }
                            OrganizedEntry::Item { key } => out.push(key.clone()),
                        }
                    }
                }
                collect(
                    &handle.project.assets_tree,
                    &eff,
                    SECTION_ROOT_KEY,
                    &mut out,
                );
            }
            TreeSectionKind::Outputs => {
                if self.outputs_collapsed {
                    return out;
                }
                let (out_keys, out_map) = self.output_catalog();
                let eff = handle
                    .project
                    .outputs_tree
                    .effective_children(&out_keys, true);
                fn collect(
                    tree: &project::SectionTree,
                    eff: &std::collections::BTreeMap<String, Vec<OrganizedEntry>>,
                    out_map: &OutputCatalogMap,
                    container: &str,
                    out: &mut Vec<String>,
                ) {
                    let Some(entries) = eff.get(container) else {
                        return;
                    };
                    for entry in entries {
                        match entry {
                            OrganizedEntry::Folder { id } => {
                                if !tree.folder(id).is_some_and(|f| f.collapsed) {
                                    collect(tree, eff, out_map, id, out);
                                }
                            }
                            OrganizedEntry::Item { key } => {
                                if out_map.contains_key(key) {
                                    out.push(key.clone());
                                }
                            }
                        }
                    }
                }
                collect(
                    &handle.project.outputs_tree,
                    &eff,
                    &out_map,
                    SECTION_ROOT_KEY,
                    &mut out,
                );
            }
        }
        out
    }

    pub(crate) fn selected_keys_in_visual_order(&self, section: TreeSectionKind) -> Vec<String> {
        let selected = match section {
            TreeSectionKind::Assets => &self.selected_assets,
            TreeSectionKind::Outputs => &self.selected_outputs,
        };
        if selected.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(selected.len());
        let mut seen = std::collections::BTreeSet::new();
        for key in self.visible_section_item_keys(section) {
            if selected.contains(&key) && seen.insert(key.clone()) {
                out.push(key);
            }
        }
        for key in selected {
            if seen.insert(key.clone()) {
                out.push(key.clone());
            }
        }
        out
    }

    pub(crate) fn toggle_select_asset(&mut self, rel: String) {
        self.context_menu = None;
        self.selected_outputs.clear();
        self.output_selection_anchor = None;
        if self.selected_assets.is_empty()
            && let TreeSelection::AssetFile(cur) = &self.tree_selection
            && cur != &rel
            && self.project_files.assets.contains(cur)
        {
            self.selected_assets.insert(cur.clone());
        }
        if self.selected_assets.contains(&rel) {
            self.selected_assets.remove(&rel);
            if self.asset_selection_anchor.as_deref() == Some(rel.as_str()) {
                self.asset_selection_anchor = self.selected_assets.iter().next().cloned();
            }
        } else {
            self.selected_assets.insert(rel.clone());
            self.asset_selection_anchor = Some(rel.clone());
            self.tree_nav_focus = Some(TreeNavNode::AssetFile(rel));
        }
        if self.selected_assets.len() > 1 {
            self.status_text = format!("{} assets selected", self.selected_assets.len());
        }
    }

    pub(crate) fn range_select_asset(&mut self, rel: String) {
        self.context_menu = None;
        self.selected_outputs.clear();
        self.output_selection_anchor = None;
        let visible = self.visible_section_item_keys(TreeSectionKind::Assets);
        let anchor = self
            .asset_selection_anchor
            .clone()
            .or_else(|| match &self.tree_selection {
                TreeSelection::AssetFile(cur) => Some(cur.clone()),
                _ => None,
            })
            .unwrap_or_else(|| rel.clone());
        self.selected_assets.clear();
        if let (Some(a), Some(b)) = (
            visible.iter().position(|k| k == &anchor),
            visible.iter().position(|k| k == &rel),
        ) {
            let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
            for k in &visible[lo..=hi] {
                self.selected_assets.insert(k.clone());
            }
        } else {
            self.selected_assets.insert(rel.clone());
        }
        self.asset_selection_anchor = Some(anchor);
        self.tree_nav_focus = Some(TreeNavNode::AssetFile(rel));
        if self.selected_assets.len() > 1 {
            self.status_text = format!("{} assets selected", self.selected_assets.len());
        }
    }

    pub(crate) fn toggle_select_output(&mut self, key: String, rel: String) {
        self.context_menu = None;
        self.selected_assets.clear();
        self.asset_selection_anchor = None;
        if self.selected_outputs.is_empty()
            && let TreeSelection::OutputFile(cur_rel) = &self.tree_selection
        {
            let cur_key = self.output_key_for_path(cur_rel);
            if cur_key != key {
                self.selected_outputs.insert(cur_key);
            }
        }
        if self.selected_outputs.contains(&key) {
            self.selected_outputs.remove(&key);
            if self.output_selection_anchor.as_deref() == Some(key.as_str()) {
                self.output_selection_anchor = self.selected_outputs.iter().next().cloned();
            }
        } else {
            self.selected_outputs.insert(key.clone());
            self.output_selection_anchor = Some(key);
            self.tree_nav_focus = Some(TreeNavNode::OutputFile(rel));
        }
        if self.selected_outputs.len() > 1 {
            self.status_text = format!("{} outputs selected", self.selected_outputs.len());
        }
    }

    pub(crate) fn range_select_output(&mut self, key: String, rel: String) {
        self.context_menu = None;
        self.selected_assets.clear();
        self.asset_selection_anchor = None;
        let visible = self.visible_section_item_keys(TreeSectionKind::Outputs);
        let anchor = self
            .output_selection_anchor
            .clone()
            .or_else(|| match &self.tree_selection {
                TreeSelection::OutputFile(cur_rel) => Some(self.output_key_for_path(cur_rel)),
                _ => None,
            })
            .unwrap_or_else(|| key.clone());
        self.selected_outputs.clear();
        if let (Some(a), Some(b)) = (
            visible.iter().position(|k| k == &anchor),
            visible.iter().position(|k| k == &key),
        ) {
            let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
            for k in &visible[lo..=hi] {
                self.selected_outputs.insert(k.clone());
            }
        } else {
            self.selected_outputs.insert(key);
        }
        self.output_selection_anchor = Some(anchor);
        self.tree_nav_focus = Some(TreeNavNode::OutputFile(rel));
        if self.selected_outputs.len() > 1 {
            self.status_text = format!("{} outputs selected", self.selected_outputs.len());
        }
    }

    pub(crate) fn select_all_in_focused_section(&mut self) -> bool {
        let section = if !self.selected_assets.is_empty()
            || matches!(self.tree_selection, TreeSelection::AssetFile(_))
            || matches!(
                self.tree_nav_focus,
                Some(
                    TreeNavNode::AssetsSection
                        | TreeNavNode::AssetFolder(_)
                        | TreeNavNode::AssetFile(_)
                )
            ) {
            Some(TreeSectionKind::Assets)
        } else if !self.selected_outputs.is_empty()
            || matches!(self.tree_selection, TreeSelection::OutputFile(_))
            || matches!(
                self.tree_nav_focus,
                Some(
                    TreeNavNode::OutputsSection
                        | TreeNavNode::OutputFolder(_)
                        | TreeNavNode::OutputFile(_)
                )
            )
        {
            Some(TreeSectionKind::Outputs)
        } else {
            None
        };
        let Some(sec) = section else {
            return false;
        };
        let keys = self.visible_section_item_keys(sec);
        if keys.is_empty() {
            return false;
        }
        self.clear_multi_selection();
        let count = keys.len();
        match sec {
            TreeSectionKind::Assets => {
                self.asset_selection_anchor = keys.first().cloned();
                self.selected_assets.extend(keys);
            }
            TreeSectionKind::Outputs => {
                self.output_selection_anchor = keys.first().cloned();
                self.selected_outputs.extend(keys);
            }
        }
        self.status_text = format!("Selected all {count} visible {} item(s)", sec.label());
        true
    }

    pub(crate) fn drag_item_for_asset(&self, rel: &str) -> LigmaDragItem {
        if self.selected_assets.len() > 1 && self.selected_assets.contains(rel) {
            LigmaDragItem::MultiAssets {
                rel_paths: self.selected_keys_in_visual_order(TreeSectionKind::Assets),
            }
        } else {
            LigmaDragItem::Asset {
                rel_path: rel.to_owned(),
            }
        }
    }

    pub(crate) fn drag_item_for_output(
        &self,
        key: &str,
        output_id: Option<String>,
        rel: &str,
    ) -> LigmaDragItem {
        if self.selected_outputs.len() > 1 && self.selected_outputs.contains(key) {
            let (_, out_map) = self.output_catalog();
            let items = self
                .selected_keys_in_visual_order(TreeSectionKind::Outputs)
                .into_iter()
                .filter_map(|k| {
                    out_map
                        .get(&k)
                        .map(|(rp, _, oid, _)| (oid.clone(), rp.clone()))
                })
                .collect();
            LigmaDragItem::MultiOutputs { items }
        } else {
            LigmaDragItem::Output {
                output_id,
                rel_path: rel.to_owned(),
            }
        }
    }

    pub(crate) fn move_selected_entries_into_folder(
        &mut self,
        section: TreeSectionKind,
        keys: Vec<String>,
        target_folder_id: Option<&str>,
    ) {
        self.context_menu = None;
        self.open_dropdown = None;
        if keys.is_empty() {
            return;
        }
        self.reconcile_section_tree_in_place(section);
        let mut moved = 0usize;
        let folder_name = target_folder_id.and_then(|fid| {
            self.active_project
                .as_ref()
                .and_then(|h| h.project.section_tree(section).folder(fid))
                .map(|f| f.name.clone())
        });
        if let Some(handle) = self.active_project.as_mut() {
            let tree = handle.project.section_tree_mut(section);
            for key in keys {
                if tree
                    .move_entry(OrganizedEntry::Item { key }, target_folder_id, None)
                    .is_ok()
                {
                    moved += 1;
                }
            }
        }
        if moved > 0 {
            self.clear_multi_selection();
            self.status_text = if let Some(fname) = folder_name {
                format!("Moved {moved} item(s) into '{fname}'")
            } else {
                format!("Moved {moved} item(s) to {} root", section.label())
            };
            self.mark_project_dirty();
            self.spawn_save_project();
        }
    }

    pub(crate) fn create_folder_with_selected_tx(
        &mut self,
        section: TreeSectionKind,
        keys: Vec<String>,
        tx: &mut Tx,
    ) {
        self.context_menu = None;
        self.open_dropdown = None;
        if self.active_project.is_none() {
            return;
        }
        match section {
            TreeSectionKind::Assets => self.assets_collapsed = false,
            TreeSectionKind::Outputs => self.outputs_collapsed = false,
        }
        self.reconcile_section_tree_in_place(section);
        let count = keys.len();
        let folder_id = {
            let Some(handle) = self.active_project.as_mut() else {
                return;
            };
            let tree = handle.project.section_tree_mut(section);
            let fid = tree.create_folder(None, "New Folder");
            for key in keys {
                let _ = tree.move_entry(OrganizedEntry::Item { key }, Some(&fid), None);
            }
            fid
        };
        self.clear_multi_selection();
        self.status_text = format!("Created {} folder with {count} item(s)", section.label());
        self.mark_project_dirty();
        self.spawn_save_project();
        self.begin_rename_folder_tx(section, folder_id, tx);
    }

    pub(crate) fn request_delete_selected(&mut self, section: TreeSectionKind) {
        self.context_menu = None;
        self.open_dropdown = None;
        let keys = self.selected_keys_in_visual_order(section);
        if keys.is_empty() {
            return;
        }
        if keys.len() == 1 {
            let only = keys[0].clone();
            match section {
                TreeSectionKind::Assets => {
                    self.request_delete_asset(only);
                }
                TreeSectionKind::Outputs => {
                    let (rel, oid) = self
                        .active_project
                        .as_ref()
                        .and_then(|h| h.project.output_record_by_id(&only))
                        .map(|r| (r.path.clone(), Some(r.id.clone())))
                        .unwrap_or((only, None));
                    self.request_delete_output(rel, oid);
                }
            }
            return;
        }
        let display_names: Vec<String> = match section {
            TreeSectionKind::Assets => keys
                .iter()
                .map(|rel| {
                    self.active_project
                        .as_ref()
                        .map(|h| h.project.asset_display_name(rel))
                        .unwrap_or_else(|| rel.clone())
                })
                .collect(),
            TreeSectionKind::Outputs => {
                let (_, out_map) = self.output_catalog();
                keys.iter()
                    .map(|k| {
                        out_map
                            .get(k)
                            .map(|(_, disp, _, _)| disp.clone())
                            .unwrap_or_else(|| k.clone())
                    })
                    .collect()
            }
        };
        self.delete_multi_confirm = Some(DeleteMultiConfirmState {
            section,
            keys,
            display_names,
        });
    }

    pub(crate) fn execute_delete_selected(&mut self, section: TreeSectionKind, keys: Vec<String>) {
        self.delete_multi_confirm = None;
        if keys.is_empty() {
            return;
        }
        let output_targets: Vec<(String, Option<String>)> = if section == TreeSectionKind::Outputs {
            let Some(handle) = self.active_project.as_ref() else {
                return;
            };
            keys.iter()
                .map(|k| {
                    if let Some(rec) = handle.project.output_record_by_id(k) {
                        (rec.path.clone(), Some(rec.id.clone()))
                    } else {
                        (k.clone(), None)
                    }
                })
                .collect()
        } else {
            Vec::new()
        };
        let mut deleted = 0usize;
        let mut preserved_any = false;
        let mut errors = Vec::new();
        match section {
            TreeSectionKind::Assets => {
                for rel in keys {
                    match self.execute_delete_asset_inner(rel, true) {
                        Ok(preserved) => {
                            deleted += 1;
                            preserved_any |= preserved;
                        }
                        Err(e) => errors.push(e),
                    }
                }
            }
            TreeSectionKind::Outputs => {
                for (rel, oid) in output_targets {
                    match self.execute_delete_output_inner(rel, oid, true) {
                        Ok(preserved) => {
                            deleted += 1;
                            preserved_any |= preserved;
                        }
                        Err(e) => errors.push(e),
                    }
                }
            }
        }
        self.clear_multi_selection();
        let noun = match section {
            TreeSectionKind::Assets => "asset",
            TreeSectionKind::Outputs => "output",
        };
        self.status_text = if errors.is_empty() {
            if preserved_any {
                format!("Deleted {deleted} {noun}(s) (preserved work item references)")
            } else {
                format!("Deleted {deleted} {noun}(s)")
            }
        } else {
            format!(
                "Deleted {deleted} {noun}(s) ({} failed: {})",
                errors.len(),
                errors[0]
            )
        };
        self.mark_project_dirty();
        self.spawn_save_project();
        if section == TreeSectionKind::Outputs {
            self.spawn_prune_provenance_and_rescan();
        } else {
            self.spawn_scan_project_files();
        }
    }

    pub(crate) fn set_queue_output_folder(&mut self, folder_id: Option<String>) {
        let Some(handle) = self.active_project.as_mut() else {
            return;
        };
        let resolved = folder_id.filter(|fid| handle.project.outputs_tree.folder(fid).is_some());
        let label = resolved
            .as_deref()
            .and_then(|fid| handle.project.outputs_tree.folder(fid))
            .map(|f| f.name.clone());
        handle.project.queue_output_folder_id = resolved;
        self.queue_new_folder_creating = false;
        self.queue_new_folder_edit = TextEdit::default();
        self.queue_new_folder_error = None;
        self.open_dropdown = None;
        self.status_text = if let Some(name) = label {
            format!("Queue outputs will be placed in folder '{name}'")
        } else {
            "Queue outputs will be placed in Outputs (Root)".to_owned()
        };
        self.mark_project_dirty();
        self.spawn_save_project();
    }

    pub(crate) fn begin_queue_new_folder_tx(&mut self, tx: &mut Tx) {
        self.queue_new_folder_creating = true;
        self.queue_new_folder_edit = TextEdit::default();
        self.queue_new_folder_error = None;
        tx.focus_when_shown("queue-output-new-folder-input", true);
    }

    pub(crate) fn cancel_queue_new_folder(&mut self) {
        self.queue_new_folder_creating = false;
        self.queue_new_folder_edit = TextEdit::default();
        self.queue_new_folder_error = None;
    }

    pub(crate) fn create_and_select_queue_output_folder(&mut self) {
        let name = self.queue_new_folder_edit.text.trim().to_owned();
        if name.is_empty() {
            self.queue_new_folder_error = Some("Enter a folder name.".to_owned());
            return;
        }
        if self.active_project.is_none() {
            return;
        }
        self.outputs_collapsed = false;
        self.reconcile_section_tree_in_place(TreeSectionKind::Outputs);
        let created_name = if let Some(handle) = self.active_project.as_mut() {
            let folder_id = handle.project.outputs_tree.create_folder(None, &name);
            let actual = handle
                .project
                .outputs_tree
                .folder(&folder_id)
                .map(|f| f.name.clone())
                .unwrap_or_else(|| name.clone());
            handle.project.queue_output_folder_id = Some(folder_id);
            actual
        } else {
            name
        };
        self.queue_new_folder_creating = false;
        self.queue_new_folder_edit = TextEdit::default();
        self.queue_new_folder_error = None;
        self.open_dropdown = None;
        self.status_text =
            format!("Created folder '{created_name}' — queue outputs will be placed there");
        self.mark_project_dirty();
        self.spawn_save_project();
    }

    pub(crate) fn reorder_section_entry(
        &mut self,
        section: TreeSectionKind,
        entry: OrganizedEntry,
        delta: isize,
    ) -> bool {
        self.context_menu = None;
        self.reconcile_section_tree_in_place(section);
        let moved = self.active_project.as_mut().is_some_and(|h| {
            h.project
                .section_tree_mut(section)
                .reorder_sibling(&entry, delta)
        });
        if moved {
            self.status_text = format!("Reordered {}", section.label());
            self.mark_project_dirty();
            self.spawn_save_project();
        }
        moved
    }

    pub(crate) fn move_section_entry_to_root(
        &mut self,
        section: TreeSectionKind,
        entry: OrganizedEntry,
    ) {
        self.context_menu = None;
        self.reconcile_section_tree_in_place(section);
        let ok = self.active_project.as_mut().is_some_and(|h| {
            h.project
                .section_tree_mut(section)
                .move_entry(entry, None, None)
                .is_ok()
        });
        if ok {
            self.status_text = format!("Moved item to {} root", section.label());
            self.mark_project_dirty();
            self.spawn_save_project();
        }
    }

    pub(crate) fn is_renaming(&self) -> bool {
        self.active_rename.is_some()
    }

    pub(crate) fn cancel_active_rename(&mut self) {
        self.active_rename = None;
    }

    pub(crate) fn active_rename_nav_anchor(&self) -> Option<TreeNavNode> {
        match self.active_rename.as_ref()? {
            ActiveRenameTarget::WorkItem(id) => Some(TreeNavNode::WorkItemHeader(id.clone())),
            ActiveRenameTarget::Output {
                rel_path, source, ..
            } => match source {
                RenameOutputSource::WorkItemRow(wi_id) => {
                    Some(TreeNavNode::WorkItemOutput(wi_id.clone()))
                }
                RenameOutputSource::OutputsList => Some(TreeNavNode::OutputFile(rel_path.clone())),
                RenameOutputSource::PreviewBar => None,
            },
            ActiveRenameTarget::Asset {
                rel_path,
                from_preview,
            } => {
                if *from_preview {
                    None
                } else {
                    Some(TreeNavNode::AssetFile(rel_path.clone()))
                }
            }
            ActiveRenameTarget::Folder { section, folder_id } => Some(match section {
                TreeSectionKind::Assets => TreeNavNode::AssetFolder(folder_id.clone()),
                TreeSectionKind::Outputs => TreeNavNode::OutputFolder(folder_id.clone()),
            }),
        }
    }

    fn active_rename_input_key(&self) -> Option<String> {
        match self.active_rename.as_ref()? {
            ActiveRenameTarget::WorkItem(id) => {
                let handle = self.active_project.as_ref()?;
                let idx = handle.project.work_items.iter().position(|w| w.id == *id)?;
                Some(format!("tree-wi-rename-input-{idx}"))
            }
            ActiveRenameTarget::Output {
                rel_path, source, ..
            } => match source {
                RenameOutputSource::WorkItemRow(wi_id) => {
                    let handle = self.active_project.as_ref()?;
                    let idx = handle
                        .project
                        .work_items
                        .iter()
                        .position(|w| w.id == *wi_id)?;
                    Some(format!("tree-wi-{idx}-output-rename-input"))
                }
                RenameOutputSource::OutputsList => {
                    let key = self.output_key_for_path(rel_path);
                    Some(format!("tree-output-rename-input-{key}"))
                }
                RenameOutputSource::PreviewBar => Some("preview-rename-input".to_owned()),
            },
            ActiveRenameTarget::Asset {
                rel_path,
                from_preview,
            } => {
                if *from_preview {
                    Some("preview-rename-input".to_owned())
                } else {
                    Some(format!("tree-asset-rename-input-{rel_path}"))
                }
            }
            ActiveRenameTarget::Folder { section, folder_id } => {
                let prefix = match section {
                    TreeSectionKind::Assets => "tree-asset-folder-rename-input",
                    TreeSectionKind::Outputs => "tree-output-folder-rename-input",
                };
                Some(format!("{prefix}-{folder_id}"))
            }
        }
    }

    pub(crate) fn focus_active_rename_input(&self, tx: &mut Tx) {
        if let Some(key) = self.active_rename_input_key() {
            tx.focus_when_shown(key, false);
        }
    }

    pub(crate) fn begin_rename_work_item(&mut self, id: String) {
        self.context_menu = None;
        if let Some(handle) = &self.active_project
            && let Some(item) = handle.project.work_items.iter().find(|w| w.id == id)
        {
            self.rename_edit = TextEdit::new(&item.name);
            self.active_rename = Some(ActiveRenameTarget::WorkItem(id));
        }
    }

    pub(crate) fn begin_rename_work_item_tx(&mut self, id: String, tx: &mut Tx) {
        self.begin_rename_work_item(id);
        self.focus_active_rename_input(tx);
    }

    #[cfg(test)]
    pub(crate) fn begin_rename_output(&mut self, rel_path: String) {
        self.begin_rename_output_from(rel_path, RenameOutputSource::OutputsList);
    }

    pub(crate) fn begin_rename_output_from(
        &mut self,
        rel_path: String,
        source: RenameOutputSource,
    ) {
        self.context_menu = None;
        let (rec_id, initial_name) = self
            .active_project
            .as_ref()
            .map(|h| {
                let rec = h.project.output_record_by_path(&rel_path);
                let id = rec.map(|r| r.id.clone());
                let name = h.project.output_display_name_for_path(&rel_path);
                (id, name)
            })
            .unwrap_or_else(|| (None, rel_path.clone()));
        self.rename_edit = TextEdit::new(&initial_name);
        self.active_rename = Some(ActiveRenameTarget::Output {
            output_record_id: rec_id,
            rel_path,
            source,
        });
    }

    pub(crate) fn begin_rename_output_from_tx(
        &mut self,
        rel_path: String,
        source: RenameOutputSource,
        tx: &mut Tx,
    ) {
        self.begin_rename_output_from(rel_path, source);
        self.focus_active_rename_input(tx);
    }

    pub(crate) fn begin_rename_asset(&mut self, rel_path: String, from_preview: bool) {
        self.context_menu = None;
        let initial = self
            .active_project
            .as_ref()
            .map(|h| h.project.asset_display_name(&rel_path))
            .unwrap_or_else(|| rel_path.clone());
        self.rename_edit = TextEdit::new(&initial);
        self.active_rename = Some(ActiveRenameTarget::Asset {
            rel_path,
            from_preview,
        });
    }

    pub(crate) fn begin_rename_asset_tx(
        &mut self,
        rel_path: String,
        from_preview: bool,
        tx: &mut Tx,
    ) {
        self.begin_rename_asset(rel_path, from_preview);
        self.focus_active_rename_input(tx);
    }

    pub(crate) fn begin_rename_folder(&mut self, section: TreeSectionKind, folder_id: String) {
        self.context_menu = None;
        if let Some(handle) = &self.active_project
            && let Some(folder) = handle.project.section_tree(section).folder(&folder_id)
        {
            self.rename_edit = TextEdit::new(&folder.name);
            self.active_rename = Some(ActiveRenameTarget::Folder { section, folder_id });
        }
    }

    pub(crate) fn begin_rename_folder_tx(
        &mut self,
        section: TreeSectionKind,
        folder_id: String,
        tx: &mut Tx,
    ) {
        self.begin_rename_folder(section, folder_id);
        self.focus_active_rename_input(tx);
    }

    pub(crate) fn begin_rename_focused_tree_node_tx(&mut self, tx: &mut Tx) -> bool {
        let Some(node) = self.current_tree_nav_node() else {
            return false;
        };
        match node {
            TreeNavNode::WorkItemHeader(id) => {
                self.begin_rename_work_item_tx(id, tx);
                true
            }
            TreeNavNode::WorkItemOutput(wi_id) => {
                if let Some(rel) = self.active_project.as_ref().and_then(|h| {
                    h.project
                        .latest_output_for_work_item(&wi_id)
                        .map(|r| r.path.clone())
                        .or_else(|| {
                            h.project
                                .work_items
                                .iter()
                                .find(|w| w.id == wi_id)
                                .map(|w| w.output_path.clone())
                        })
                }) {
                    self.begin_rename_output_from_tx(
                        rel,
                        RenameOutputSource::WorkItemRow(wi_id),
                        tx,
                    );
                    true
                } else {
                    false
                }
            }
            TreeNavNode::OutputFile(rel) => {
                self.begin_rename_output_from_tx(rel, RenameOutputSource::OutputsList, tx);
                true
            }
            TreeNavNode::AssetFile(rel) => {
                self.begin_rename_asset_tx(rel, false, tx);
                true
            }
            TreeNavNode::AssetFolder(fid) => {
                self.begin_rename_folder_tx(TreeSectionKind::Assets, fid, tx);
                true
            }
            TreeNavNode::OutputFolder(fid) => {
                self.begin_rename_folder_tx(TreeSectionKind::Outputs, fid, tx);
                true
            }
            _ => false,
        }
    }

    pub(crate) fn commit_active_rename(&mut self) {
        let Some(target) = self.active_rename.clone() else {
            return;
        };
        let requested = self.rename_edit.text.trim().to_owned();
        if requested.is_empty() {
            self.cancel_active_rename();
            return;
        }
        let Some(handle) = self.active_project.as_mut() else {
            self.cancel_active_rename();
            return;
        };
        match target {
            ActiveRenameTarget::WorkItem(id) => {
                if let Some(conflict) = handle
                    .project
                    .check_work_item_name_conflict(&id, &requested)
                {
                    self.notice_modal = Some(("Naming Error".to_owned(), conflict.clone()));
                    self.status_text = conflict;
                    return;
                }
                self.active_rename = None;
                if let Some(item) = handle.project.work_items.iter_mut().find(|w| w.id == id) {
                    item.name = requested.clone();
                    self.status_text = format!("Renamed work item to '{requested}'");
                    self.sync_json_editor_from_selection();
                    self.mark_project_dirty();
                    self.spawn_save_project();
                }
            }
            ActiveRenameTarget::Output {
                output_record_id,
                rel_path,
                ..
            } => match handle.project.rename_output_display_name(
                output_record_id.as_deref(),
                &rel_path,
                &requested,
            ) {
                Ok(saved) => {
                    self.active_rename = None;
                    self.status_text = format!("Renamed output to '{saved}'");
                    self.mark_project_dirty();
                    self.spawn_save_project();
                }
                Err(err) => {
                    self.notice_modal = Some(("Naming Error".to_owned(), err.clone()));
                    self.status_text = format!("Rename output failed: {err}");
                }
            },
            ActiveRenameTarget::Asset { rel_path, .. } => {
                match handle
                    .project
                    .rename_asset_display_name(&rel_path, &requested)
                {
                    Ok(saved) => {
                        self.active_rename = None;
                        self.status_text = format!("Renamed asset to '{saved}'");
                        self.mark_project_dirty();
                        self.spawn_save_project();
                    }
                    Err(err) => {
                        self.notice_modal = Some(("Naming Error".to_owned(), err.clone()));
                        self.status_text = format!("Rename asset failed: {err}");
                    }
                }
            }
            ActiveRenameTarget::Folder { section, folder_id } => {
                match handle
                    .project
                    .section_tree_mut(section)
                    .rename_folder(&folder_id, &requested)
                {
                    Ok(saved) => {
                        self.active_rename = None;
                        self.status_text = format!("Renamed folder to '{saved}'");
                        self.mark_project_dirty();
                        self.spawn_save_project();
                    }
                    Err(err) => {
                        self.notice_modal = Some(("Naming Error".to_owned(), err.clone()));
                        self.status_text = format!("Rename folder failed: {err}");
                    }
                }
            }
        }
    }

    pub(crate) fn commit_rename_work_item(&mut self) {
        self.commit_active_rename();
    }

    pub(crate) fn cancel_rename_work_item(&mut self) {
        self.cancel_active_rename();
    }

    #[cfg(test)]
    pub(crate) fn commit_rename_output(&mut self) {
        self.commit_active_rename();
    }

    pub(crate) fn handle_rename_input_key(&mut self, ev: &KeyEvent, tx: &mut Tx) -> bool {
        if ev.mods.shift || ev.mods.cmd || ev.mods.ctrl || ev.mods.alt {
            return false;
        }
        match ev.key {
            Key::Up | Key::Down => {
                let anchor = self.active_rename_nav_anchor();
                self.cancel_active_rename();
                if let Some(node) = anchor {
                    self.tree_nav_focus = Some(node);
                }
                if !self.handle_workspace_tree_key(ev, tx) {
                    tx.blur();
                }
                true
            }
            Key::Escape => {
                let anchor = self.active_rename_nav_anchor();
                self.cancel_active_rename();
                if let Some(node) = anchor {
                    self.tree_nav_focus = Some(node.clone());
                    if let Some((_, key)) = self
                        .visible_tree_nodes()
                        .into_iter()
                        .find(|(n, _)| *n == node)
                    {
                        tx.focus_when_shown(key, false);
                    } else {
                        tx.blur();
                    }
                } else {
                    tx.blur();
                }
                true
            }
            _ => false,
        }
    }

    pub(crate) fn show_work_item_report(&mut self, work_item_id: &str) {
        self.context_menu = None;
        if let Some(report) = self.work_item_reports.get(work_item_id).cloned() {
            self.report_text_edit = TextEdit::new(report.formatted_text());
            self.preview = PreviewContent::Report(report);
            self.status_text = format!("Viewing failure report for {work_item_id}");
        }
    }

    pub(crate) fn clear_hf_search(&mut self) {
        self.hf_search_input = TextEdit::default();
        self.hf_search_results.clear();
        self.hf_search_error = None;
        self.hf_search_filter = None;
        self.hf_expanded_repo = None;
        self.hf_variant_bucket_filter = None;
    }

    pub(crate) fn clear_hf_lora_search(&mut self) {
        self.hf_lora_search_input = TextEdit::default();
        self.hf_lora_search_results.clear();
        self.hf_lora_search_error = None;
        self.hf_lora_search_adapter = None;
        self.hf_expanded_repo = None;
    }

    pub(crate) fn open_url_in_browser(&mut self, url: &str, status: &str) {
        self.context_menu = None;
        let url_owned = url.to_owned();
        self.status_text = status.to_owned();
        let _ = rune::task::spawn("open-browser-url", move || {
            let _ = crate::hf::auth::open_url_in_system_browser(&url_owned);
        });
    }

    pub(crate) fn open_hf_model_in_browser(&mut self, repo_id: &str) {
        let trimmed = repo_id.trim().trim_matches('/');
        if trimmed.is_empty() {
            return;
        }
        let url = format!("https://huggingface.co/{trimmed}");
        self.open_url_in_browser(&url, &format!("Opening {url} in browser..."));
    }

    pub(crate) fn open_hf_signin_in_browser(&mut self) {
        self.open_url_in_browser(
            "https://huggingface.co/settings/tokens/new?ownUserPermissions=repo.content.read&tokenType=fineGrained",
            "Opened Hugging Face token page in browser — create a Read token and paste it below",
        );
    }

    pub(crate) fn open_hf_signup_in_browser(&mut self) {
        self.open_url_in_browser(
            "https://huggingface.co/join",
            "Opened Hugging Face account sign-up page in browser",
        );
    }

    pub(crate) fn execute_delete_project(&mut self, path: PathBuf) {
        self.delete_project_confirm = None;
        let is_active = self.active_project.as_ref().is_some_and(|h| h.root == path);
        if is_active {
            self.clear_media_preview();
        }
        let Some(waker) = self.waker.clone() else {
            let res = if path.exists() {
                std::fs::remove_dir_all(&path)
                    .map(|()| format!("Deleted and unlinked project at {}", path.display()))
                    .map_err(|err| format!("Could not delete `{}`: {err}", path.display()))
            } else {
                Ok(format!(
                    "Deleted and unlinked project at {}",
                    path.display()
                ))
            };
            self.apply_event(AppEvent::ProjectDeleted { path, result: res });
            return;
        };
        let tx = self.event_tx.clone();
        self.status_text = format!("Deleting project at {}...", path.display());
        let _ = rune::task::spawn("delete-project", move || {
            let res = if path.exists() {
                std::fs::remove_dir_all(&path)
                    .map(|()| format!("Deleted and unlinked project at {}", path.display()))
                    .map_err(|err| format!("Could not delete `{}`: {err}", path.display()))
            } else {
                Ok(format!(
                    "Deleted and unlinked project at {}",
                    path.display()
                ))
            };
            let _ = tx.send(AppEvent::ProjectDeleted { path, result: res });
            waker();
        });
    }

    pub(crate) fn export_bundle_then_delete_project(
        &mut self,
        name: String,
        path: PathBuf,
        tx: &mut Tx,
    ) {
        self.delete_project_confirm = None;
        let slug = slugify_folder_name(&name);
        let base = if slug.is_empty() {
            "project-backup".to_owned()
        } else {
            slug
        };
        let default_name = format!("{base}.ligma-bundle");
        let opts = FileDialogOptions {
            title: format!("Export backup bundle before deleting \"{name}\""),
            directory: crate::config::user_home_dir(),
            file_name: Some(default_name),
            filters: vec![("ligma Bundle".to_owned(), vec!["ligma-bundle".to_owned()])],
            ..FileDialogOptions::default()
        };
        tx.save_file::<State>(opts, move |s, result, _tx| match result {
            Ok(Some(dest)) => {
                let is_active = s.active_project.as_ref().is_some_and(|h| h.root == path);
                if is_active {
                    s.clear_media_preview();
                }
                let p = path.clone();
                let run_backup_delete = move || -> Result<String, String> {
                    let handle = project::Project::load(&p).map_err(|e| {
                        format!("Could not load project for backup ({e}); project was NOT deleted.")
                    })?;
                    let summary =
                        bundle::pack_project_bundle(&handle.root, &handle.project, &dest, true)
                            .map_err(|e| {
                                format!("Backup export failed ({e}); project was NOT deleted.")
                            })?;
                    if p.exists() {
                        std::fs::remove_dir_all(&p).map_err(|e| {
                            format!(
                                "Backup saved to {}, but failed to delete project: {e}",
                                dest.display()
                            )
                        })?;
                    }
                    Ok(format!(
                        "Exported backup bundle ({} files) to {} and deleted project",
                        summary.file_count,
                        dest.display()
                    ))
                };
                let p_ev = path.clone();
                let Some(waker) = s.waker.clone() else {
                    let res = run_backup_delete();
                    s.apply_event(AppEvent::ProjectDeleted {
                        path: p_ev,
                        result: res,
                    });
                    return;
                };
                let ev_tx = s.event_tx.clone();
                s.status_text = "Exporting backup bundle and deleting project...".to_owned();
                let _ = rune::task::spawn("export-and-delete-project", move || {
                    let res = run_backup_delete();
                    let _ = ev_tx.send(AppEvent::ProjectDeleted {
                        path: p_ev,
                        result: res,
                    });
                    waker();
                });
            }
            Ok(None) => {
                s.status_text = "Backup export cancelled — project was NOT deleted".to_owned();
            }
            Err(err) => {
                s.status_text = format!("Save dialog unavailable: {err}");
            }
        });
    }

    pub(crate) fn toggle_preview_enabled(&mut self) {
        self.context_menu = None;
        self.config.preview_enabled = !self.config.preview_enabled;
        if self.config.preview_enabled {
            self.status_text = "Previews enabled".to_owned();
            let reload_rel = self
                .pending_preview_path
                .clone()
                .or_else(|| match &self.preview {
                    PreviewContent::Image { rel_path, .. }
                    | PreviewContent::Video { rel_path, .. }
                    | PreviewContent::Audio { rel_path, .. }
                    | PreviewContent::Missing(rel_path) => Some(rel_path.clone()),
                    _ => None,
                });
            if let Some(rel) = reload_rel {
                self.spawn_load_preview(rel);
            }
        } else {
            self.status_text = "Previews disabled".to_owned();
            if let Some(player) = self.media_player.as_ref() {
                player.pause();
            }
        }
        self.spawn_save_config();
    }

    pub(crate) fn is_tree_nav_focused(&self, node: &TreeNavNode) -> bool {
        self.tree_nav_focus.as_ref() == Some(node)
    }

    pub(crate) fn is_tree_leaf_selected(&self, node: &TreeNavNode, sel: &TreeSelection) -> bool {
        if self.tree_nav_focus.is_some() {
            self.tree_nav_focus.as_ref() == Some(node)
        } else {
            &self.tree_selection == sel
        }
    }

    /// Returns every currently visible, navigable workspace tree node alongside its Rune element key
    /// in exact top-to-bottom visual order (matching `workspace_tree_view`).
    pub(crate) fn visible_tree_nodes(&self) -> Vec<(TreeNavNode, String)> {
        let Some(handle) = &self.active_project else {
            return Vec::new();
        };
        let mut out = Vec::new();
        out.push((TreeNavNode::SystemConfig, "tree-system-config".to_owned()));
        out.push((
            TreeNavNode::WorkItemsSection,
            "toggle-work-items-section".to_owned(),
        ));

        let llm_on = handle.project.system.local_llm.enabled
            && !handle.project.system.local_llm.model_id.trim().is_empty();

        if !self.work_items_collapsed {
            for (idx, item) in handle.project.work_items.iter().enumerate() {
                out.push((
                    TreeNavNode::WorkItemHeader(item.id.clone()),
                    format!("tree-wi-expand-{idx}"),
                ));
                if !self.expanded_items.contains(&item.id) {
                    continue;
                }
                let caps = item.adapter.capabilities(&item.model_id);
                let model_selected = item.has_model_selected();

                if caps.uses_prompt
                    && !matches!(
                        item.kind,
                        WorkItemKind::CharacterDataset | WorkItemKind::Story
                    )
                {
                    out.push((
                        TreeNavNode::WorkItemPrompt(item.id.clone()),
                        format!("tree-wi-{idx}-prompt"),
                    ));
                    if model_selected && caps.uses_negative_prompt {
                        out.push((
                            TreeNavNode::WorkItemNegative(item.id.clone()),
                            format!("tree-wi-{idx}-neg"),
                        ));
                    }
                    if llm_on {
                        out.push((
                            TreeNavNode::WorkItemPromptExpansion(item.id.clone()),
                            format!("tree-wi-{idx}-expand-section"),
                        ));
                        if self.expanded_prompt_sections.contains(&item.id) {
                            if item.expand_prompt || item.expanded_prompt.is_some() {
                                out.push((
                                    TreeNavNode::WorkItemExpandedPrompt(item.id.clone()),
                                    format!("tree-wi-{idx}-expanded"),
                                ));
                            }
                            if model_selected
                                && caps.uses_negative_prompt
                                && ((item.expand_prompt && item.expand_negative_prompt)
                                    || item.expanded_negative_prompt.is_some())
                            {
                                out.push((
                                    TreeNavNode::WorkItemExpandedNegativePrompt(item.id.clone()),
                                    format!("tree-wi-{idx}-expanded-neg"),
                                ));
                            }
                        }
                    }
                }

                if model_selected
                    || matches!(
                        item.kind,
                        WorkItemKind::CharacterDataset | WorkItemKind::Story
                    )
                {
                    out.push((
                        TreeNavNode::WorkItemConfig(item.id.clone()),
                        format!("tree-wi-{idx}-config"),
                    ));
                }

                for inp_idx in 0..item.inputs.len() {
                    out.push((
                        TreeNavNode::WorkItemInput {
                            work_item_id: item.id.clone(),
                            input_idx: inp_idx,
                        },
                        format!("tree-wi-{idx}-ref-{inp_idx}"),
                    ));
                }

                if item.kind == WorkItemKind::VideoGenerate {
                    out.push((
                        TreeNavNode::WorkItemAudioSection(item.id.clone()),
                        format!("tree-wi-{idx}-audio-expand"),
                    ));
                    if self.expanded_audio_sections.contains(&item.id) {
                        let audio_model_selected = item.audio.has_model_selected();
                        let audio_caps = item.audio.capabilities();
                        out.push((
                            TreeNavNode::WorkItemAudioPrompt(item.id.clone()),
                            format!("tree-wi-{idx}-audio-prompt"),
                        ));
                        if audio_model_selected && audio_caps.uses_negative_prompt {
                            out.push((
                                TreeNavNode::WorkItemAudioNegative(item.id.clone()),
                                format!("tree-wi-{idx}-audio-neg"),
                            ));
                        }
                        if llm_on {
                            out.push((
                                TreeNavNode::WorkItemAudioPromptExpansion(item.id.clone()),
                                format!("tree-wi-{idx}-audio-expand-section"),
                            ));
                            if self.expanded_audio_prompt_sections.contains(&item.id) {
                                if item.audio.expand_prompt || item.audio.expanded_prompt.is_some()
                                {
                                    out.push((
                                        TreeNavNode::WorkItemAudioExpandedPrompt(item.id.clone()),
                                        format!("tree-wi-{idx}-audio-expanded"),
                                    ));
                                }
                                if audio_model_selected
                                    && audio_caps.uses_negative_prompt
                                    && ((item.audio.expand_prompt
                                        && item.audio.expand_negative_prompt)
                                        || item.audio.expanded_negative_prompt.is_some())
                                {
                                    out.push((
                                        TreeNavNode::WorkItemAudioExpandedNegativePrompt(
                                            item.id.clone(),
                                        ),
                                        format!("tree-wi-{idx}-audio-expanded-neg"),
                                    ));
                                }
                            }
                        }
                        if audio_model_selected {
                            out.push((
                                TreeNavNode::WorkItemAudioConfig(item.id.clone()),
                                format!("tree-wi-{idx}-audio-config"),
                            ));
                        }
                        for a_idx in 0..item.audio.inputs.len() {
                            out.push((
                                TreeNavNode::WorkItemAudioInput {
                                    work_item_id: item.id.clone(),
                                    input_idx: a_idx,
                                },
                                format!("tree-wi-{idx}-audio-ref-{a_idx}"),
                            ));
                        }
                    }
                }

                let latest_rec = handle.project.latest_output_for_work_item(&item.id);
                let out_rel = latest_rec
                    .map(|r| r.path.clone())
                    .unwrap_or_else(|| item.output_path.clone());
                let out_exists = self.project_files.file_sizes.contains_key(&out_rel)
                    || handle.root.join(&out_rel).is_file()
                    || latest_rec.is_some();
                if out_exists {
                    out.push((
                        TreeNavNode::WorkItemOutput(item.id.clone()),
                        format!("tree-wi-{idx}-output"),
                    ));
                }
            }
        }

        for (idx, rel) in self.project_files.prompts.iter().enumerate() {
            out.push((
                TreeNavNode::PromptFile(rel.clone()),
                format!("tree-prompt-file-{idx}"),
            ));
        }

        out.push((
            TreeNavNode::AssetsSection,
            "toggle-assets-section".to_owned(),
        ));
        if !self.assets_collapsed {
            let eff_assets = handle
                .project
                .assets_tree
                .effective_children(&self.project_files.assets, false);
            fn push_asset_nodes(
                tree: &project::SectionTree,
                eff: &std::collections::BTreeMap<String, Vec<OrganizedEntry>>,
                container_key: &str,
                out: &mut Vec<(TreeNavNode, String)>,
            ) {
                let Some(entries) = eff.get(container_key) else {
                    return;
                };
                for entry in entries {
                    match entry {
                        OrganizedEntry::Folder { id } => {
                            out.push((
                                TreeNavNode::AssetFolder(id.clone()),
                                format!("tree-asset-folder-{id}"),
                            ));
                            let collapsed = tree.folder(id).is_some_and(|f| f.collapsed);
                            if !collapsed {
                                push_asset_nodes(tree, eff, id, out);
                            }
                        }
                        OrganizedEntry::Item { key } => {
                            out.push((
                                TreeNavNode::AssetFile(key.clone()),
                                format!("tree-asset-{key}"),
                            ));
                        }
                    }
                }
            }
            push_asset_nodes(
                &handle.project.assets_tree,
                &eff_assets,
                SECTION_ROOT_KEY,
                &mut out,
            );
        }

        out.push((
            TreeNavNode::OutputsSection,
            "toggle-outputs-section".to_owned(),
        ));
        if !self.outputs_collapsed {
            let (out_keys, out_map) = self.output_catalog();
            let eff_outputs = handle
                .project
                .outputs_tree
                .effective_children(&out_keys, true);
            fn push_output_nodes(
                tree: &project::SectionTree,
                eff: &std::collections::BTreeMap<String, Vec<OrganizedEntry>>,
                out_map: &OutputCatalogMap,
                container_key: &str,
                out: &mut Vec<(TreeNavNode, String)>,
            ) {
                let Some(entries) = eff.get(container_key) else {
                    return;
                };
                for entry in entries {
                    match entry {
                        OrganizedEntry::Folder { id } => {
                            out.push((
                                TreeNavNode::OutputFolder(id.clone()),
                                format!("tree-output-folder-{id}"),
                            ));
                            let collapsed = tree.folder(id).is_some_and(|f| f.collapsed);
                            if !collapsed {
                                push_output_nodes(tree, eff, out_map, id, out);
                            }
                        }
                        OrganizedEntry::Item { key } => {
                            if let Some((rel, _, _, _)) = out_map.get(key) {
                                out.push((
                                    TreeNavNode::OutputFile(rel.clone()),
                                    format!("tree-output-{key}"),
                                ));
                            }
                        }
                    }
                }
            }
            push_output_nodes(
                &handle.project.outputs_tree,
                &eff_outputs,
                &out_map,
                SECTION_ROOT_KEY,
                &mut out,
            );
        }

        out
    }

    fn current_tree_nav_node(&self) -> Option<TreeNavNode> {
        self.tree_nav_focus
            .clone()
            .or_else(|| TreeNavNode::from_selection(&self.tree_selection))
    }

    fn is_tree_node_expanded(&self, node: &TreeNavNode) -> Option<bool> {
        match node {
            TreeNavNode::WorkItemsSection => Some(!self.work_items_collapsed),
            TreeNavNode::WorkItemHeader(id) => Some(self.expanded_items.contains(id)),
            TreeNavNode::WorkItemPromptExpansion(id) => {
                Some(self.expanded_prompt_sections.contains(id))
            }
            TreeNavNode::WorkItemAudioSection(id) => {
                Some(self.expanded_audio_sections.contains(id))
            }
            TreeNavNode::WorkItemAudioPromptExpansion(id) => {
                Some(self.expanded_audio_prompt_sections.contains(id))
            }
            TreeNavNode::AssetsSection => Some(!self.assets_collapsed),
            TreeNavNode::AssetFolder(id) => self
                .active_project
                .as_ref()
                .and_then(|h| h.project.assets_tree.folder(id))
                .map(|f| !f.collapsed),
            TreeNavNode::OutputsSection => Some(!self.outputs_collapsed),
            TreeNavNode::OutputFolder(id) => self
                .active_project
                .as_ref()
                .and_then(|h| h.project.outputs_tree.folder(id))
                .map(|f| !f.collapsed),
            _ => None,
        }
    }

    fn set_tree_node_expanded(&mut self, node: &TreeNavNode, expanded: bool) {
        match node {
            TreeNavNode::WorkItemsSection => self.work_items_collapsed = !expanded,
            TreeNavNode::WorkItemHeader(id) => {
                if expanded {
                    self.expanded_items.insert(id.clone());
                } else {
                    self.expanded_items.remove(id);
                }
            }
            TreeNavNode::WorkItemPromptExpansion(id) => {
                if expanded {
                    self.expanded_prompt_sections.insert(id.clone());
                } else {
                    self.expanded_prompt_sections.remove(id);
                }
            }
            TreeNavNode::WorkItemAudioSection(id) => {
                if expanded {
                    self.expanded_audio_sections.insert(id.clone());
                } else {
                    self.expanded_audio_sections.remove(id);
                }
            }
            TreeNavNode::WorkItemAudioPromptExpansion(id) => {
                if expanded {
                    self.expanded_audio_prompt_sections.insert(id.clone());
                } else {
                    self.expanded_audio_prompt_sections.remove(id);
                }
            }
            TreeNavNode::AssetsSection => self.assets_collapsed = !expanded,
            TreeNavNode::AssetFolder(id) => {
                if let Some(h) = self.active_project.as_mut()
                    && h.project.assets_tree.set_folder_collapsed(id, !expanded)
                {
                    self.mark_project_dirty();
                }
            }
            TreeNavNode::OutputsSection => self.outputs_collapsed = !expanded,
            TreeNavNode::OutputFolder(id) => {
                if let Some(h) = self.active_project.as_mut()
                    && h.project.outputs_tree.set_folder_collapsed(id, !expanded)
                {
                    self.mark_project_dirty();
                }
            }
            _ => {}
        }
    }

    pub(crate) fn activate_tree_nav_node(&mut self, node: TreeNavNode) {
        match node.clone() {
            TreeNavNode::SystemConfig => self.select_tree_node(TreeSelection::SystemConfig),
            TreeNavNode::WorkItemPrompt(id) => {
                self.select_tree_node(TreeSelection::WorkItemPrompt(id))
            }
            TreeNavNode::WorkItemNegative(id) => {
                self.select_tree_node(TreeSelection::WorkItemNegative(id))
            }
            TreeNavNode::WorkItemExpandedPrompt(id) => {
                self.select_tree_node(TreeSelection::WorkItemExpandedPrompt(id))
            }
            TreeNavNode::WorkItemExpandedNegativePrompt(id) => {
                self.select_tree_node(TreeSelection::WorkItemExpandedNegativePrompt(id))
            }
            TreeNavNode::WorkItemConfig(id) => {
                self.select_tree_node(TreeSelection::WorkItemConfig(id))
            }
            TreeNavNode::WorkItemInput {
                work_item_id,
                input_idx,
            } => self.select_tree_node(TreeSelection::WorkItemInput {
                work_item_id,
                input_idx,
            }),
            TreeNavNode::WorkItemAudioPrompt(id) => {
                self.select_tree_node(TreeSelection::WorkItemAudioPrompt(id))
            }
            TreeNavNode::WorkItemAudioNegative(id) => {
                self.select_tree_node(TreeSelection::WorkItemAudioNegative(id))
            }
            TreeNavNode::WorkItemAudioExpandedPrompt(id) => {
                self.select_tree_node(TreeSelection::WorkItemAudioExpandedPrompt(id))
            }
            TreeNavNode::WorkItemAudioExpandedNegativePrompt(id) => {
                self.select_tree_node(TreeSelection::WorkItemAudioExpandedNegativePrompt(id))
            }
            TreeNavNode::WorkItemAudioConfig(id) => {
                self.select_tree_node(TreeSelection::WorkItemAudioConfig(id))
            }
            TreeNavNode::WorkItemAudioInput {
                work_item_id,
                input_idx,
            } => self.select_tree_node(TreeSelection::WorkItemAudioInput {
                work_item_id,
                input_idx,
            }),
            TreeNavNode::WorkItemOutput(id) => {
                if let Some(rel) = self.active_project.as_ref().and_then(|h| {
                    h.project
                        .latest_output_for_work_item(&id)
                        .map(|r| r.path.clone())
                        .or_else(|| {
                            h.project
                                .work_items
                                .iter()
                                .find(|w| w.id == id)
                                .map(|w| w.output_path.clone())
                        })
                }) {
                    self.select_tree_node_with_nav(TreeSelection::OutputFile(rel), node);
                } else {
                    self.tree_nav_focus = Some(node);
                }
            }
            TreeNavNode::PromptFile(rel) => {
                self.select_tree_node(TreeSelection::PromptFile(rel));
            }
            TreeNavNode::AssetFile(rel) => {
                self.select_tree_node_with_nav(TreeSelection::AssetFile(rel), node);
            }
            TreeNavNode::OutputFile(rel) => {
                self.select_tree_node_with_nav(TreeSelection::OutputFile(rel), node);
            }
            TreeNavNode::WorkItemHeader(id) => {
                // Flush any active editor changes without auto-expanding the work item.
                let prev_sel = self.tree_selection.clone();
                self.flush_active_editor_into_project();
                if matches!(prev_sel, TreeSelection::PromptFile(_)) && self.project_dirty {
                    self.save_active_prompt_file();
                } else if self.project_dirty {
                    self.spawn_save_project_inner(true);
                }
                self.open_dropdown = None;
                self.context_menu = None;
                self.cancel_active_rename();
                self.tree_nav_focus = Some(node);
                if let Some(report_key) = self.report_key_for_work_item(&id)
                    && let Some(report) = self.work_item_reports.get(&report_key).cloned()
                {
                    self.show_report_preview(report);
                } else if let Some(out_rel) = self.active_project.as_ref().and_then(|h| {
                    h.project
                        .latest_output_for_work_item(&id)
                        .map(|r| r.path.clone())
                        .or_else(|| {
                            h.project
                                .work_items
                                .iter()
                                .find(|w| w.id == id)
                                .map(|w| w.output_path.clone())
                        })
                }) {
                    self.spawn_load_preview(out_rel);
                }
            }
            TreeNavNode::WorkItemsSection
            | TreeNavNode::WorkItemPromptExpansion(_)
            | TreeNavNode::WorkItemAudioSection(_)
            | TreeNavNode::WorkItemAudioPromptExpansion(_)
            | TreeNavNode::AssetsSection
            | TreeNavNode::AssetFolder(_)
            | TreeNavNode::OutputsSection
            | TreeNavNode::OutputFolder(_) => {
                self.open_dropdown = None;
                self.context_menu = None;
                self.cancel_active_rename();
                self.tree_nav_focus = Some(node);
            }
        }
    }

    pub(crate) fn handle_workspace_tree_key(&mut self, ev: &KeyEvent, tx: &mut Tx) -> bool {
        if self.active_project.is_none()
            || crate::has_blocking_modal(self)
            || self.context_menu.is_some()
            || self.open_dropdown.is_some()
            || self.active_menu.is_some()
            || ev.mods.cmd
            || ev.mods.ctrl
            || ev.mods.alt
        {
            return false;
        }
        // Shift+Up / Shift+Down reorders the focused Asset, Output, or Folder among its siblings.
        if ev.mods.shift && matches!(ev.key, Key::Up | Key::Down) && !self.is_renaming() {
            let delta: isize = if ev.key == Key::Up { -1 } else { 1 };
            let reorder_target = self.current_tree_nav_node().and_then(|node| match node {
                TreeNavNode::AssetFile(rel) => Some((
                    TreeSectionKind::Assets,
                    OrganizedEntry::Item { key: rel },
                    TreeNavNode::AssetFile(String::new()),
                )),
                TreeNavNode::AssetFolder(id) => Some((
                    TreeSectionKind::Assets,
                    OrganizedEntry::Folder { id: id.clone() },
                    TreeNavNode::AssetFolder(id),
                )),
                TreeNavNode::OutputFile(rel) => {
                    let key = self.output_key_for_path(&rel);
                    Some((
                        TreeSectionKind::Outputs,
                        OrganizedEntry::Item { key },
                        TreeNavNode::OutputFile(rel),
                    ))
                }
                TreeNavNode::OutputFolder(id) => Some((
                    TreeSectionKind::Outputs,
                    OrganizedEntry::Folder { id: id.clone() },
                    TreeNavNode::OutputFolder(id),
                )),
                _ => None,
            });
            if let Some((section, entry, _)) = reorder_target {
                let focus_node = self.current_tree_nav_node();
                self.reorder_section_entry(section, entry, delta);
                if let Some(node) = focus_node
                    && let Some((_, key)) = self
                        .visible_tree_nodes()
                        .into_iter()
                        .find(|(n, _)| *n == node)
                {
                    tx.scroll_into_view(key.clone());
                    tx.focus_when_shown(key, false);
                }
                return true;
            }
            return false;
        }
        if !matches!(
            ev.key,
            Key::Down | Key::Up | Key::Left | Key::Right | Key::Home | Key::End
        ) {
            return false;
        }
        if self.is_renaming() {
            let anchor = self.active_rename_nav_anchor();
            self.cancel_active_rename();
            if let Some(node) = anchor {
                self.tree_nav_focus = Some(node);
            }
        }

        let visible = self.visible_tree_nodes();
        if visible.is_empty() {
            return false;
        }
        let current = self.current_tree_nav_node();
        let current_idx = current
            .as_ref()
            .and_then(|cur| visible.iter().position(|(n, _)| n == cur));

        match ev.key {
            Key::Down => {
                let next_idx = current_idx
                    .map(|i| (i + 1).min(visible.len() - 1))
                    .unwrap_or(0);
                let (target, key) = visible[next_idx].clone();
                self.activate_tree_nav_node(target);
                tx.scroll_into_view(key.clone());
                tx.focus_when_shown(key, false);
                true
            }
            Key::Up => {
                let prev_idx = current_idx.map(|i| i.saturating_sub(1)).unwrap_or(0);
                let (target, key) = visible[prev_idx].clone();
                self.activate_tree_nav_node(target);
                tx.scroll_into_view(key.clone());
                tx.focus_when_shown(key, false);
                true
            }
            Key::Home => {
                let (target, key) = visible[0].clone();
                self.activate_tree_nav_node(target);
                tx.scroll_into_view(key.clone());
                tx.focus_when_shown(key, false);
                true
            }
            Key::End => {
                let (target, key) = visible[visible.len() - 1].clone();
                self.activate_tree_nav_node(target);
                tx.scroll_into_view(key.clone());
                tx.focus_when_shown(key, false);
                true
            }
            Key::Right => {
                let Some(idx) = current_idx else {
                    let (target, key) = visible[0].clone();
                    self.activate_tree_nav_node(target);
                    tx.scroll_into_view(key.clone());
                    tx.focus_when_shown(key, false);
                    return true;
                };
                let (cur_node, cur_key) = visible[idx].clone();
                match self.is_tree_node_expanded(&cur_node) {
                    Some(false) => {
                        self.set_tree_node_expanded(&cur_node, true);
                        self.tree_nav_focus = Some(cur_node);
                        tx.scroll_into_view(cur_key.clone());
                        tx.focus_when_shown(cur_key, false);
                    }
                    Some(true) => {
                        let proj = self.active_project.as_ref().map(|h| &h.project);
                        if let Some((next_node, next_key)) = visible.get(idx + 1).cloned()
                            && next_node.parent_in_project(proj).as_ref() == Some(&cur_node)
                        {
                            self.activate_tree_nav_node(next_node);
                            tx.scroll_into_view(next_key.clone());
                            tx.focus_when_shown(next_key, false);
                        }
                    }
                    None => {}
                }
                true
            }
            Key::Left => {
                let Some(idx) = current_idx else {
                    let (target, key) = visible[0].clone();
                    self.activate_tree_nav_node(target);
                    tx.scroll_into_view(key.clone());
                    tx.focus_when_shown(key, false);
                    return true;
                };
                let (cur_node, cur_key) = visible[idx].clone();
                let proj = self.active_project.as_ref().map(|h| &h.project);
                if self.is_tree_node_expanded(&cur_node) == Some(true) {
                    self.set_tree_node_expanded(&cur_node, false);
                    self.tree_nav_focus = Some(cur_node);
                    tx.scroll_into_view(cur_key.clone());
                    tx.focus_when_shown(cur_key, false);
                } else if let Some(parent) = cur_node.parent_in_project(proj)
                    && let Some((_, parent_key)) = visible.iter().find(|(n, _)| *n == parent)
                {
                    let parent_key = parent_key.clone();
                    self.activate_tree_nav_node(parent);
                    tx.scroll_into_view(parent_key.clone());
                    tx.focus_when_shown(parent_key, false);
                }
                true
            }
            _ => false,
        }
    }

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
