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

mod imports_studio;
mod outputs_folders;
mod rename_nav;
mod work_items_editor;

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
        self.rewrite_character_shots_confirm = None;
        self.attach_character_shot_modal = None;
        self.attach_shot_search = TextEdit::default();
        self.model_change_confirm = None;
        self.restore_output_modal = None;
        self.variations_modal = None;
        self.expanded_character_shot_id = None;
        self.expanded_shot_edits = None;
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
}
