use super::*;

impl State {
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
}
