use super::*;

impl State {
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
}
