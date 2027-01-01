use super::*;

impl State {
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
        let (target_adapter, target_variant, trigger_word, secondary_triggers, base_model_hint) =
            self.active_project
                .as_ref()
                .and_then(|h| {
                    h.project
                        .output_history
                        .iter()
                        .rev()
                        .find(|r| {
                            r.path == rel_path
                                && r.work_item_snapshot.kind == WorkItemKind::LoraTrain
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
                            let sec = r
                                .work_item_snapshot
                                .tuning
                                .lora_train
                                .secondary_triggers
                                .clone();
                            (adapter, variant, trig_opt, sec, Some(bm))
                        })
                })
                .unwrap_or_else(|| {
                    let (trig, sec) = if let PreviewContent::Lora {
                        rel_path: ref p,
                        summary: Some(ref s),
                        ..
                    } = self.preview
                    {
                        if p == &rel_path {
                            (s.trigger_word.clone(), s.secondary_triggers.clone())
                        } else {
                            (None, Vec::new())
                        }
                    } else {
                        (None, Vec::new())
                    };
                    (
                        Some(project::ModelAdapter::Flux2KleinKv),
                        None,
                        trig,
                        sec,
                        None,
                    )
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
        lora_cfg.secondary_triggers = secondary_triggers;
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

    /// Opens the in-app "Attach Output / Asset to Shot" picker modal for a Stage 1 or Stage 2 shot.
    pub(crate) fn open_attach_character_shot_modal(
        &mut self,
        work_item_id: String,
        shot_id: String,
    ) {
        let shot_label = self
            .active_project
            .as_ref()
            .and_then(|h| h.project.work_items.iter().find(|w| w.id == work_item_id))
            .and_then(|wi| {
                wi.tuning
                    .character_dataset
                    .shots
                    .iter()
                    .find(|s| s.id == shot_id)
                    .map(|s| s.label.clone())
            })
            .unwrap_or_else(|| shot_id.clone());
        self.attach_shot_search = rune::TextEdit::default();
        self.attach_character_shot_modal = Some(crate::AttachCharacterShotModalState {
            work_item_id,
            shot_id,
            shot_label,
            tab: crate::AttachCharacterShotTab::Outputs,
        });
    }

    /// Attaches an existing project Output (or untracked output path) as a selected, manually
    /// curated candidate on a Character Studio shot without regenerating.
    pub(crate) fn attach_output_to_character_shot(
        &mut self,
        work_item_id: &str,
        shot_id: &str,
        output_id: Option<String>,
        rel_path: String,
    ) -> bool {
        if !project::is_image_path(&rel_path) {
            self.status_text =
                format!("Only image files can be attached to character shots (`{rel_path}`).");
            return false;
        }
        self.flush_active_editor_into_project();
        let mut attached_oid: Option<String> = None;
        if let Some(handle) = self.active_project.as_mut() {
            let existing_rec = output_id
                .as_deref()
                .and_then(|oid| handle.project.output_record_by_id(oid))
                .or_else(|| {
                    handle
                        .project
                        .output_history
                        .iter()
                        .rev()
                        .find(|r| r.path == rel_path)
                })
                .cloned();
            let (cand_oid, cand_seed) = if let Some(rec) = existing_rec {
                (rec.id, rec.work_item_snapshot.tuning.seed)
            } else {
                (format!("attached-{}", project::new_uuid_v4()), 0)
            };
            if let Some(wi) = handle
                .project
                .work_items
                .iter_mut()
                .find(|w| w.id == work_item_id && w.kind == WorkItemKind::CharacterDataset)
            {
                let ch = &mut wi.tuning.character_dataset;
                if ch.shots.iter().any(|s| s.id == shot_id) {
                    let existing_cand_oid = ch.candidates.get(shot_id).and_then(|list| {
                        list.iter()
                            .find(|c| c.output_id == cand_oid || c.rel_path == rel_path)
                            .map(|c| c.output_id.clone())
                    });
                    let final_oid = if let Some(prev_oid) = existing_cand_oid {
                        prev_oid
                    } else {
                        ch.record_candidate(shot_id, cand_oid.clone(), rel_path.clone(), cand_seed);
                        cand_oid
                    };
                    ch.set_candidate_selected(shot_id, &final_oid, true);
                    attached_oid = Some(final_oid);
                }
            }
        }
        if let Some(oid) = attached_oid {
            self.inspected_character_candidates
                .insert((work_item_id.to_owned(), shot_id.to_owned()), oid);
            self.sync_json_editor_if_clean();
            self.mark_project_dirty();
            self.spawn_save_project_inner(true);
            return true;
        }
        false
    }

    /// Attaches an existing project Asset image as a selected candidate on a Character Studio shot.
    pub(crate) fn attach_asset_to_character_shot(
        &mut self,
        work_item_id: &str,
        shot_id: &str,
        rel_path: String,
    ) -> bool {
        self.attach_output_to_character_shot(work_item_id, shot_id, None, rel_path)
    }

    /// Handles drag-and-drop of Outputs or Assets directly onto a Character Studio shot card.
    pub(crate) fn attach_dropped_item_to_character_shot(
        &mut self,
        work_item_id: &str,
        shot_id: &str,
        dragged: &LigmaDragItem,
    ) {
        self.drag_hover_target = None;
        let mut attached = 0usize;
        let mut last_rel: Option<String> = None;
        match dragged {
            LigmaDragItem::Output {
                output_id,
                rel_path,
            } => {
                if self.attach_output_to_character_shot(
                    work_item_id,
                    shot_id,
                    output_id.clone(),
                    rel_path.clone(),
                ) {
                    attached += 1;
                    last_rel = Some(rel_path.clone());
                }
            }
            LigmaDragItem::Asset { rel_path } => {
                if self.attach_asset_to_character_shot(work_item_id, shot_id, rel_path.clone()) {
                    attached += 1;
                    last_rel = Some(rel_path.clone());
                }
            }
            LigmaDragItem::MultiOutputs { items } => {
                for (oid, rel_path) in items {
                    if project::is_image_path(rel_path)
                        && self.attach_output_to_character_shot(
                            work_item_id,
                            shot_id,
                            oid.clone(),
                            rel_path.clone(),
                        )
                    {
                        attached += 1;
                        last_rel = Some(rel_path.clone());
                    }
                }
            }
            LigmaDragItem::MultiAssets { rel_paths } => {
                for rel_path in rel_paths {
                    if project::is_image_path(rel_path)
                        && self.attach_asset_to_character_shot(
                            work_item_id,
                            shot_id,
                            rel_path.clone(),
                        )
                    {
                        attached += 1;
                        last_rel = Some(rel_path.clone());
                    }
                }
            }
            _ => {}
        }
        if attached > 0 {
            if let Some(rel) = last_rel {
                self.spawn_load_preview(rel);
            }
            self.status_text = format!("Attached {attached} existing image(s) to shot `{shot_id}`");
        }
    }

    /// Opens an OS file dialog to import external image(s) directly onto a Character Studio shot.
    pub(crate) fn open_character_shot_file_picker(
        &mut self,
        work_item_id: String,
        shot_id: String,
        tx: &mut Tx,
    ) {
        let Some(handle) = &self.active_project else {
            return;
        };
        let opts = FileDialogOptions {
            title: "Select image(s) to attach to this character shot".to_owned(),
            directory: Some(handle.root.join(&handle.project.output_dir)),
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
        tx.open_files::<State>(opts, move |s, result, _tx| match result {
            Ok(Some(paths)) if !paths.is_empty() => {
                s.attach_character_shot_modal = None;
                s.spawn_import_character_shot_files(work_item_id.clone(), shot_id.clone(), paths);
            }
            Ok(_) => {}
            Err(err) => {
                s.status_text = format!("File picker unavailable: {err}");
            }
        });
    }

    /// Copies external dropped/picked image files into `assets/` off-thread (or reuses paths
    /// already inside the project root) and attaches them as candidates on `(work_item_id, shot_id)`.
    pub(crate) fn spawn_import_character_shot_files(
        &mut self,
        work_item_id: String,
        shot_id: String,
        files: Vec<PathBuf>,
    ) {
        let Some(handle) = &self.active_project else {
            return;
        };
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let project_root = handle.root.clone();
        let assets_dir = handle.project.assets_dir.clone();
        let tx = self.event_tx.clone();
        self.status_text = format!("Importing {} image(s) for shot...", files.len());
        let _ = rune::task::spawn("import-char-shot-files", move || {
            let mut imported = Vec::new();
            let mut first_err: Option<String> = None;
            for src in files {
                let Some(ext) = src.extension().and_then(|e| e.to_str()) else {
                    continue;
                };
                if !project::is_image_path(&format!("x.{ext}")) {
                    continue;
                }
                if let Ok(rel) = src.strip_prefix(&project_root) {
                    let rel_str = rel.to_string_lossy().replace('\\', "/");
                    if project::validate_relative_path("character_shot_asset", &rel_str).is_ok() {
                        imported.push(rel_str);
                        continue;
                    }
                }
                match project::import_asset_file(&project_root, &assets_dir, &src) {
                    Ok(rel) => imported.push(rel),
                    Err(e) => {
                        if first_err.is_none() {
                            first_err = Some(e.to_string());
                        }
                    }
                }
            }
            let result = if !imported.is_empty() {
                Ok(imported)
            } else {
                Err(first_err.unwrap_or_else(|| "No valid image files selected.".to_owned()))
            };
            let _ = tx.send(AppEvent::CharacterShotFilesImported {
                project_root,
                work_item_id,
                shot_id,
                result,
            });
            waker();
        });
    }

    /// Toggles the expanded inline shot editor on `(work_item_id, shot_id)` and loads its fields.
    pub(crate) fn toggle_expanded_character_shot(&mut self, work_item_id: &str, shot_id: &str) {
        if self.expanded_character_shot_id.as_deref() == Some(shot_id) {
            self.apply_expanded_shot_edits();
            self.expanded_character_shot_id = None;
            self.expanded_shot_edits = None;
            return;
        }
        self.apply_expanded_shot_edits();
        self.expanded_character_shot_id = Some(shot_id.to_owned());
        self.sync_expanded_shot_edits(work_item_id, shot_id);
    }

    pub(crate) fn sync_expanded_shot_edits(&mut self, work_item_id: &str, shot_id: &str) {
        let Some(handle) = self.active_project.as_ref() else {
            self.expanded_shot_edits = None;
            return;
        };
        let Some(shot) = handle
            .project
            .work_items
            .iter()
            .find(|w| w.id == work_item_id)
            .and_then(|wi| {
                wi.tuning
                    .character_dataset
                    .shots
                    .iter()
                    .find(|s| s.id == shot_id)
            })
        else {
            self.expanded_shot_edits = None;
            return;
        };
        self.expanded_shot_edits = Some(crate::ExpandedShotEdits {
            work_item_id: work_item_id.to_owned(),
            shot_id: shot_id.to_owned(),
            label: rune::TextEdit::new(&shot.label),
            prompt_body: rune::TextEdit::new(&shot.prompt_body),
            outfit_hint: rune::TextEdit::new(&shot.outfit_hint),
            caption_template: rune::TextEdit::new(&shot.caption_template),
        });
    }

    /// Saves inline edits made inside the expanded Character Studio shot card back into the project.
    pub(crate) fn apply_expanded_shot_edits(&mut self) {
        let Some(ed) = self.expanded_shot_edits.clone() else {
            return;
        };
        let mut changed = false;
        if let Some(handle) = self.active_project.as_mut()
            && let Some(wi) = handle
                .project
                .work_items
                .iter_mut()
                .find(|w| w.id == ed.work_item_id)
            && let Some(shot) = wi
                .tuning
                .character_dataset
                .shots
                .iter_mut()
                .find(|s| s.id == ed.shot_id)
        {
            let new_lbl = ed.label.text.trim().to_owned();
            let new_body = ed.prompt_body.text.trim().to_owned();
            let new_outfit = ed.outfit_hint.text.trim().to_owned();
            let new_cap = ed.caption_template.text.trim().to_owned();
            if !new_lbl.is_empty() && shot.label != new_lbl {
                shot.label = new_lbl;
                changed = true;
            }
            if shot.prompt_body != new_body {
                shot.prompt_body = new_body;
                changed = true;
            }
            if shot.outfit_hint != new_outfit {
                shot.outfit_hint = new_outfit;
                changed = true;
            }
            if shot.caption_template != new_cap {
                shot.caption_template = new_cap;
                changed = true;
            }
        }
        if changed {
            self.sync_json_editor_if_clean();
            self.mark_project_dirty();
            self.spawn_save_project();
        }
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

        // Export dedicated concept-tag reference photos (when `include_ref_in_lora` is ON) as
        // clean standalone close-up product samples captioned with ONLY the secondary concept
        // trigger (never the primary character trigger).
        for tag in &cfg.concept_tags {
            if !tag.include_ref_in_lora {
                continue;
            }
            let Some(ref_inp) = &tag.reference_input else {
                continue;
            };
            let training_inp = ref_inp.with_role(InputRole::TrainingSample);
            if !new_inputs.contains(&training_inp) {
                new_inputs.push(training_inp);
                new_descs.push(tag.standalone_product_caption(cfg.domain));
            }
        }

        if new_inputs.is_empty() {
            self.status_text =
                "Attach a hero image and select at least one generated shot first.".to_owned();
            return;
        }

        let total_samples = new_inputs.len();
        let has_concept_tags = !cfg.concept_tags.is_empty();
        let secondary_triggers = cfg.effective_secondary_triggers();
        let fullbody_sample_phrase = cfg
            .concept_tags
            .iter()
            .find(|t| {
                t.scope == project::ConceptVisibilityScope::FullBody
                    || t.category() == project::ConceptCategory::Footwear
            })
            .map(|t| t.effective_caption_phrase())
            .filter(|s| !s.is_empty());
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
                    if has_concept_tags {
                        // Multi-concept Character + Signature Accessory LoRAs benefit strongly
                        // from 1024 px buckets (preserving footwear/accessory detail), rank 32,
                        // and ~40 passes/image (minimum 1200 steps).
                        lora_wi.tuning.lora_train.resolution = 1024;
                        lora_wi.tuning.lora_train.rank = 32;
                        lora_wi.tuning.lora_train.alpha = 32;
                        let scaled = (((count as u32) * 40).clamp(1200, 2400) + 50) / 100 * 100;
                        lora_wi.tuning.lora_train.steps = scaled;
                        if let Some(ref fb_phrase) = fullbody_sample_phrase
                            && lora_wi.tuning.lora_train.sample_prompt.trim().is_empty()
                        {
                            let subj = if trigger_phrase.is_empty() {
                                "the character"
                            } else {
                                trigger_phrase.as_str()
                            };
                            lora_wi.tuning.lora_train.sample_prompt = format!(
                                "Full-body editorial photograph of {subj}, {fb_phrase}, standing casually on a sunlit city sidewalk, crisp natural daylight, 50mm lens"
                            );
                        }
                    } else if count > 28 {
                        // Scale default training steps (~35 steps/image, rounded to 100s) for larger
                        // curated datasets (>28 images) so high-count packs don't under-converge.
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
                lora_wi.tuning.lora_train.secondary_triggers = secondary_triggers.clone();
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
}
