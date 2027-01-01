use super::*;

impl CharacterDatasetConfig {
    /// Records a newly generated candidate output for `shot_id` (marking it selected by default
    /// only if no candidate is currently selected and the user hasn't manually skipped the shot).
    pub fn record_candidate(
        &mut self,
        shot_id: &str,
        output_id: String,
        rel_path: String,
        seed: u64,
    ) {
        let is_curated = self.manually_curated_shots.contains(shot_id);
        let list = self.candidates.entry(shot_id.to_owned()).or_default();
        if list.iter().any(|c| c.output_id == output_id) {
            return;
        }
        let has_selected = list.iter().any(|c| c.selected);
        list.push(CharacterCandidateMetrics {
            output_id,
            rel_path,
            seed,
            selected: !has_selected && !is_curated,
            ..CharacterCandidateMetrics::default()
        });
    }

    /// Selects a specific candidate for `shot_id` (mutually exclusive within a shot so LoRA
    /// datasets don't get unbalanced duplicate slots unless toggled manually) and locks the shot
    /// against automatic Best-of-K overwrites.
    pub fn set_candidate_selected(&mut self, shot_id: &str, output_id: &str, selected: bool) {
        if let Some(list) = self.candidates.get_mut(shot_id) {
            if selected {
                for cand in list.iter_mut() {
                    cand.selected = cand.output_id == output_id;
                }
                self.manually_curated_shots.insert(shot_id.to_owned());
            } else if let Some(cand) = list.iter_mut().find(|c| c.output_id == output_id) {
                cand.selected = false;
                self.manually_curated_shots.insert(shot_id.to_owned());
            }
        }
    }

    /// Toggles Stage 1 anchor promotion for a candidate output, enforcing at most one promoted
    /// anchor per shot and locking the shot against automatic Best-of-K overwrites.
    pub fn toggle_anchor_promotion(&mut self, shot_id: &str, output_id: &str) -> bool {
        if let Some(list) = self.candidates.get_mut(shot_id)
            && let Some(idx) = list.iter().position(|c| c.output_id == output_id)
        {
            let next = !list[idx].promoted_anchor;
            if next {
                for cand in list.iter_mut() {
                    cand.promoted_anchor = false;
                }
            }
            list[idx].promoted_anchor = next;
            self.manually_curated_shots.insert(shot_id.to_owned());
            return next;
        }
        false
    }

    /// Removes a single candidate from `shot_id`'s candidate list (without deleting the file from
    /// Outputs). If the removed candidate was selected and other candidates remain, selection
    /// falls back to any remaining promoted anchor or the neighbor that shifted into its slot.
    /// Returns `true` if a candidate was removed.
    pub fn remove_candidate(&mut self, shot_id: &str, output_id: &str) -> bool {
        let Some(list) = self.candidates.get_mut(shot_id) else {
            return false;
        };
        let Some(pos) = list.iter().position(|c| c.output_id == output_id) else {
            return false;
        };
        let removed_was_selected = list[pos].selected;
        list.remove(pos);
        if list.is_empty() {
            self.candidates.remove(shot_id);
            self.manually_curated_shots.remove(shot_id);
        } else {
            if removed_was_selected && !list.iter().any(|c| c.selected) {
                let fallback_idx = list
                    .iter()
                    .position(|c| c.promoted_anchor)
                    .unwrap_or_else(|| pos.min(list.len() - 1));
                list[fallback_idx].selected = true;
            }
            self.manually_curated_shots.insert(shot_id.to_owned());
        }
        true
    }

    /// Removes a user-added custom Stage 2 shot (`s2-custom-*`) along with its candidates.
    pub fn remove_custom_shot(&mut self, shot_id: &str) -> bool {
        if !shot_id.starts_with("s2-custom-") {
            return false;
        }
        let before = self.shots.len();
        self.shots.retain(|s| s.id != shot_id);
        if self.shots.len() == before {
            return false;
        }
        self.candidates.remove(shot_id);
        self.manually_curated_shots.remove(shot_id);
        true
    }

    /// Prunes any candidates referencing deleted output records or file paths so deleted outputs
    /// never linger as ghost candidates or broken promoted anchors.
    pub fn prune_missing_outputs(
        &mut self,
        removed_ids: &[String],
        removed_paths: &[String],
    ) -> bool {
        let mut changed = false;
        let mut empty_shots = Vec::new();
        for (shot_id, list) in &mut self.candidates {
            let mut removed_was_selected = false;
            let mut first_removed_pos: Option<usize> = None;
            let mut idx = 0usize;
            let before = list.len();
            list.retain(|c| {
                let matches_id = !c.output_id.is_empty()
                    && removed_ids
                        .iter()
                        .any(|id| !id.is_empty() && id == &c.output_id);
                let matches_path = !c.rel_path.is_empty()
                    && removed_paths
                        .iter()
                        .any(|p| !p.is_empty() && p == &c.rel_path);
                let drop_it = matches_id || matches_path;
                if drop_it {
                    if c.selected {
                        removed_was_selected = true;
                    }
                    first_removed_pos.get_or_insert(idx);
                }
                idx += 1;
                !drop_it
            });
            if list.len() != before {
                changed = true;
            }
            if list.is_empty() {
                empty_shots.push(shot_id.clone());
            } else if removed_was_selected && !list.iter().any(|c| c.selected) {
                let fallback_idx = list
                    .iter()
                    .position(|c| c.promoted_anchor)
                    .unwrap_or_else(|| first_removed_pos.unwrap_or(0).min(list.len() - 1));
                list[fallback_idx].selected = true;
            }
        }
        for sid in empty_shots {
            self.candidates.remove(&sid);
            self.manually_curated_shots.remove(&sid);
        }
        changed
    }

    /// Returns `(output_id, rel_path, face_px)` for selected, unpolished candidates with a
    /// detected small face (`24 <= face_px < 140`) eligible for CodeFormer/GFPGAN restoration.
    pub fn small_face_eligible_candidates(&self) -> Vec<(String, String, u32)> {
        let mut out = Vec::new();
        for shot in &self.shots {
            if let Some(list) = self.candidates.get(&shot.id) {
                for c in list {
                    if c.selected
                        && !c.polished
                        && !c.rel_path.trim().is_empty()
                        && c.face_detected
                        && c.face_px >= 24
                        && c.face_px < 140
                    {
                        out.push((c.output_id.clone(), c.rel_path.clone(), c.face_px));
                    }
                }
            }
        }
        out
    }

    /// Returns `(output_id, rel_path, yaw, category)` for all promoted Stage 1 anchors in shot order.
    pub fn promoted_anchor_outputs(&self) -> Vec<(String, String, String, CharacterShotCategory)> {
        let mut out = Vec::new();
        for shot in &self.shots {
            if let Some(list) = self.candidates.get(&shot.id) {
                for cand in list {
                    if cand.promoted_anchor {
                        out.push((
                            cand.output_id.clone(),
                            cand.rel_path.clone(),
                            cand.yaw_bucket
                                .clone()
                                .unwrap_or_else(|| shot.expected_yaw.clone()),
                            shot.category,
                        ));
                    }
                }
            }
        }
        out
    }

    /// Returns `(shot, candidate)` pairs for all candidates currently selected for LoRA training.
    pub fn selected_training_pairs(&self) -> Vec<(&CharacterShotSpec, &CharacterCandidateMetrics)> {
        let mut out = Vec::new();
        for shot in &self.shots {
            if let Some(list) = self.candidates.get(&shot.id) {
                for cand in list {
                    if cand.selected {
                        out.push((shot, cand));
                    }
                }
            }
        }
        out
    }

    /// Applies Best-of-K automatic selection across unlocked shots using angle-aware thresholds
    /// and duplicate filtering after scoring completes. Shots explicitly curated by the user or
    /// carrying a promoted anchor are never overwritten.
    pub fn apply_best_of_k_selection(&mut self) {
        let thresholds: BTreeMap<String, f32> = self
            .shots
            .iter()
            .map(|s| (s.id.clone(), self.effective_threshold_for_shot(s)))
            .collect();
        let detail_shot_ids: BTreeSet<String> = self
            .shots
            .iter()
            .filter(|s| s.category == CharacterShotCategory::AccessoryDetail)
            .map(|s| s.id.clone())
            .collect();

        for (shot_id, list) in &mut self.candidates {
            if list.is_empty() {
                continue;
            }
            if self.manually_curated_shots.contains(shot_id)
                || list.iter().any(|c| c.promoted_anchor)
            {
                continue;
            }
            // AccessoryDetail shots (e.g. knee-down footwear close-ups) intentionally omit faces,
            // so never auto-reject them when face embeddings return `None`.
            if detail_shot_ids.contains(shot_id) && !list.iter().any(|c| c.vision_score.is_some()) {
                continue;
            }
            let thresh = thresholds
                .get(shot_id)
                .copied()
                .unwrap_or(self.min_identity_score);
            // Only auto-reselect if at least one candidate in this shot has a score.
            let any_scored = list.iter().any(|c| c.effective_score().is_some());
            if !any_scored {
                continue;
            }

            let best_idx = list
                .iter()
                .enumerate()
                .filter(|(_, c)| c.duplicate_of.is_none())
                .filter_map(|(i, c)| {
                    let score = c.effective_score()?;
                    (score >= thresh).then_some((i, score, c.sharpness))
                })
                .max_by(|a, b| {
                    a.1.partial_cmp(&b.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal))
                })
                .map(|(i, _, _)| i);

            for (i, cand) in list.iter_mut().enumerate() {
                cand.selected = best_idx == Some(i);
            }
        }
    }

    /// Computes live dataset coverage, angle balance, and actionable quality warnings.
    pub fn coverage_summary(&self) -> DatasetCoverageSummary {
        let mut sum = DatasetCoverageSummary::default();
        let mut score_total = 0.0_f32;
        let mut score_count = 0usize;
        let mut yaw_set: BTreeSet<String> = BTreeSet::new();

        for shot in &self.shots {
            let cands = self.candidates.get(&shot.id);
            let has_gen = cands.is_some_and(|v| !v.is_empty());
            match shot.stage {
                CharacterStage::Stage1Anchor => {
                    if shot.enabled {
                        sum.stage1_enabled += 1;
                        if has_gen {
                            sum.stage1_generated += 1;
                        }
                    }
                }
                CharacterStage::Stage2Dataset => {
                    if shot.enabled {
                        sum.stage2_enabled += 1;
                        if has_gen {
                            sum.stage2_generated += 1;
                        }
                    }
                }
            }
            if let Some(list) = cands {
                for c in list {
                    if c.promoted_anchor {
                        sum.promoted_anchors += 1;
                    }
                    if c.selected {
                        sum.selected_count += 1;
                        if let Some(sc) = c.effective_score() {
                            score_total += sc;
                            score_count += 1;
                        }
                        if let Some(yb) = &c.yaw_bucket {
                            yaw_set.insert(yb.clone());
                        } else if !shot.expected_yaw.is_empty() && shot.expected_yaw != "any" {
                            yaw_set.insert(shot.expected_yaw.clone());
                        }
                        match shot.category {
                            CharacterShotCategory::CloseUp | CharacterShotCategory::Expression => {
                                sum.close_ups += 1;
                            }
                            CharacterShotCategory::Profile => {
                                sum.profiles += 1;
                            }
                            CharacterShotCategory::FullBody | CharacterShotCategory::Action => {
                                sum.full_body += 1;
                            }
                            CharacterShotCategory::AccessoryDetail => {
                                sum.detail_shots += 1;
                            }
                            CharacterShotCategory::Anchor
                            | CharacterShotCategory::MediumPortrait
                            | CharacterShotCategory::WaistUp
                            | CharacterShotCategory::Lighting => {
                                sum.portraits += 1;
                            }
                        }
                    }
                }
            }
        }

        if score_count > 0 {
            sum.avg_identity_score = Some(score_total / score_count as f32);
        }
        sum.yaw_buckets = yaw_set.into_iter().collect();

        if sum.selected_count > 0 {
            if sum.selected_count < 10 {
                sum.warnings.push(format!(
                    "Only {} image(s) selected — aim for 12–25 diverse shots before LoRA training.",
                    sum.selected_count
                ));
            }
            if sum.profiles == 0 && !sum.yaw_buckets.iter().any(|y| y.starts_with("profile")) {
                sum.warnings.push(
                    "No side-profile view selected yet — adding 1–2 profiles improves 3D facial generalization."
                        .to_owned(),
                );
            }
            if sum.full_body == 0 {
                sum.warnings.push(
                    "No full-body shots selected — adding 2–4 full-body shots helps body proportions hold across scenes."
                        .to_owned(),
                );
            }
            if let Some(avg) = sum.avg_identity_score
                && avg < self.min_identity_score + 0.05
            {
                sum.warnings.push(format!(
                    "Average consistency score ({avg:.2}) is close to threshold — consider re-rolling the weakest shots."
                ));
            }
        }

        sum
    }

    pub fn compact_summary(&self) -> String {
        let cov = self.coverage_summary();
        let phrase = self.effective_trigger_phrase();
        let mut parts = vec![
            self.domain.short_label().to_owned(),
            format!("{} kept", cov.selected_count),
        ];
        if let Some(avg) = cov.avg_identity_score {
            parts.push(format!("ID {avg:.2}"));
        }
        if !phrase.is_empty() {
            parts.push(format!("\"{phrase}\""));
        }
        parts.join(" · ")
    }
}
