use super::*;

impl State {
    pub(super) fn apply_studio_event(&mut self, event: AppEvent) -> bool {
        match event {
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
                planned_skeleton,
                clear_stage2_candidates,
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
                        let apply_patch_to_shot =
                            |shot: &mut crate::project::CharacterShotSpec,
                             patch: &crate::prompt_expand::TailoredShotPatch,
                             keep_outfit: bool,
                             tags_snapshot: &[crate::project::CharacterConceptTag]| {
                                let active_tags: Vec<&crate::project::CharacterConceptTag> = shot
                                    .concept_tag_ids
                                    .iter()
                                    .filter_map(|tid| tags_snapshot.iter().find(|t| &t.id == tid))
                                    .collect();
                                let active_cats: Vec<crate::project::ConceptCategory> = active_tags
                                    .iter()
                                    .map(|t| t.category())
                                    .filter(|&c| c != crate::project::ConceptCategory::Other)
                                    .collect();
                                let active_visuals: Vec<&str> = active_tags
                                    .iter()
                                    .map(|t| t.visual_description.trim())
                                    .filter(|s| !s.is_empty())
                                    .collect();

                                let lbl = patch.label.trim();
                                if !lbl.is_empty() {
                                    shot.label = if lbl.chars().count() > 52 {
                                        let s: String = lbl.chars().take(51).collect();
                                        format!("{s}…")
                                    } else {
                                        lbl.to_owned()
                                    };
                                }

                                let clean_body = crate::project::strip_conflicting_scene_clauses(
                                    &patch.prompt_body,
                                    &active_cats,
                                    &[],
                                );
                                if !clean_body.is_empty() {
                                    shot.prompt_body = if clean_body.contains("{outfit}") {
                                        clean_body
                                    } else if let Some(stem) = clean_body.strip_suffix('.') {
                                        format!("{stem}, {{outfit}}.")
                                    } else {
                                        format!("{clean_body}, {{outfit}}.")
                                    };
                                }

                                if !patch.caption_template.is_empty() {
                                    let clean_cap = crate::project::strip_conflicting_scene_clauses(
                                        &patch.caption_template,
                                        &active_cats,
                                        &active_visuals,
                                    );
                                    if !clean_cap.is_empty() {
                                        let with_trig = if clean_cap.contains("{trigger}") {
                                            clean_cap
                                        } else {
                                            format!("{{trigger}}, {clean_cap}")
                                        };
                                        shot.caption_template = if with_trig.contains("{outfit}") {
                                            with_trig
                                        } else {
                                            format!(
                                                "{}, {{outfit}}",
                                                with_trig.trim_end_matches(['.', ','])
                                            )
                                        };
                                    }
                                }

                                if !keep_outfit && !patch.outfit_hint.is_empty() {
                                    let clean_outfit =
                                        crate::project::strip_conflicting_outfit_categories(
                                            &patch.outfit_hint,
                                            &active_cats,
                                        );
                                    if !clean_outfit.is_empty() {
                                        shot.outfit_hint = clean_outfit;
                                    }
                                }
                            };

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
                            let keep_outfit = wi.tuning.character_dataset.keep_signature_outfit;
                            let tags_snapshot = wi.tuning.character_dataset.concept_tags.clone();

                            if let Some(mut new_s2) = planned_skeleton {
                                wi.tuning.character_dataset.ensure_all_stage1_anchors();
                                let mut stage1: Vec<crate::project::CharacterShotSpec> = wi
                                    .tuning
                                    .character_dataset
                                    .shots
                                    .iter()
                                    .filter(|s| {
                                        s.stage == crate::project::CharacterStage::Stage1Anchor
                                    })
                                    .cloned()
                                    .collect();
                                for s1 in &mut stage1 {
                                    s1.concept_tag_ids
                                        .retain(|id| tags_snapshot.iter().any(|t| &t.id == id));
                                    for tag in &tags_snapshot {
                                        let want =
                                            tag.anchor_in_stage1 && tag.scope.matches_shot(s1);
                                        let has = s1.concept_tag_ids.iter().any(|id| id == &tag.id);
                                        if want && !has {
                                            s1.concept_tag_ids.push(tag.id.clone());
                                        } else if !want && has {
                                            s1.concept_tag_ids.retain(|id| id != &tag.id);
                                        }
                                    }
                                }
                                let stage1_ids: std::collections::BTreeSet<String> =
                                    stage1.iter().map(|s| s.id.clone()).collect();
                                for shot in &mut new_s2 {
                                    if let Some(patch) = by_id.get(shot.id.as_str()) {
                                        apply_patch_to_shot(
                                            shot,
                                            patch,
                                            keep_outfit,
                                            &tags_snapshot,
                                        );
                                        applied += 1;
                                    }
                                }
                                let mut rebuilt = stage1;
                                rebuilt.extend(new_s2);
                                let valid_ids: std::collections::BTreeSet<String> =
                                    rebuilt.iter().map(|s| s.id.clone()).collect();
                                wi.tuning.character_dataset.shots = rebuilt;
                                wi.tuning.character_dataset.plan_needs_rebuild = false;
                                if clear_stage2_candidates {
                                    wi.tuning
                                        .character_dataset
                                        .candidates
                                        .retain(|id, _| stage1_ids.contains(id));
                                    wi.tuning
                                        .character_dataset
                                        .manually_curated_shots
                                        .retain(|id| stage1_ids.contains(id));
                                    self.inspected_character_candidates.retain(|(wid, sid), _| {
                                        wid != &work_item_id || stage1_ids.contains(sid)
                                    });
                                } else {
                                    wi.tuning
                                        .character_dataset
                                        .candidates
                                        .retain(|id, _| valid_ids.contains(id));
                                    wi.tuning
                                        .character_dataset
                                        .manually_curated_shots
                                        .retain(|id| valid_ids.contains(id));
                                }
                                self.expanded_shot_edits = None;
                            } else {
                                for shot in &mut wi.tuning.character_dataset.shots {
                                    if let Some(patch) = by_id.get(shot.id.as_str()) {
                                        apply_patch_to_shot(
                                            shot,
                                            patch,
                                            keep_outfit,
                                            &tags_snapshot,
                                        );
                                        applied += 1;
                                    }
                                }
                            }
                            if applied > 0 {
                                wi.tuning.character_dataset.pack_size =
                                    crate::project::CharacterPackSize::Custom;
                                let s2_count = wi.tuning.character_dataset.stage2_shot_count();
                                if s2_count > 0 {
                                    wi.tuning.character_dataset.custom_shot_count =
                                        (s2_count as u32).clamp(
                                            crate::project::character_presets::MIN_STAGE2_SHOT_COUNT_OVERRIDE as u32,
                                            crate::project::character_presets::MAX_STAGE2_SHOT_COUNT_OVERRIDE as u32,
                                        );
                                }
                                wi.tuning.character_dataset.sanitize();
                            }
                        }
                        if applied > 0 {
                            self.sync_json_editor_if_clean();
                            self.mark_project_dirty();
                            self.spawn_save_project_inner(true);
                        }
                        self.status_text =
                            format!("Rewrote {applied} Stage 2 character shot(s) via Local LLM");
                    }
                    Err(failure) => {
                        self.status_text = format!("Shot-list rewrite failed: {}", failure.summary);
                        self.notice_modal = Some((
                            "Local LLM Shot Rewrite Failed".to_owned(),
                            format!("{}\n\n{}", failure.summary, failure.details),
                        ));
                    }
                }
                true
            }
            AppEvent::CharacterShotFilesImported {
                project_root,
                work_item_id,
                shot_id,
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
                    Ok(rel_paths) => {
                        let mut attached = 0usize;
                        let mut last_rel: Option<String> = None;
                        for rel in rel_paths {
                            if self.attach_asset_to_character_shot(
                                &work_item_id,
                                &shot_id,
                                rel.clone(),
                            ) {
                                attached += 1;
                                last_rel = Some(rel);
                            }
                        }
                        if attached > 0 {
                            self.spawn_scan_project_files();
                            if let Some(rel) = last_rel {
                                self.spawn_load_preview(rel);
                            }
                            self.status_text =
                                format!("Attached {attached} image(s) to shot `{shot_id}`");
                        }
                    }
                    Err(err) => {
                        self.status_text = format!("Failed importing image for shot: {err}");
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
            _ => unreachable!("non-studio AppEvent routed to apply_studio_event"),
        }
    }
}
