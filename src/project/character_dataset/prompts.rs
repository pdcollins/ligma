use super::*;

fn split_leading_action_verb(desc: &str) -> (&'static str, &str) {
    let trimmed = desc.trim().trim_end_matches('.');
    let low = trimmed.to_ascii_lowercase();
    for (prefix, verb) in [
        ("wearing ", "wearing"),
        ("dressed in ", "wearing"),
        ("sporting ", "wearing"),
        ("carrying ", "carrying"),
        ("holding ", "holding"),
    ] {
        if low.starts_with(prefix) {
            return (verb, trimmed[prefix.len()..].trim());
        }
    }
    ("wearing", trimmed)
}

fn format_ref_image_slot(adapter: ModelAdapter, model_id: &str, slot: usize) -> String {
    let lower = model_id.to_ascii_lowercase();
    match adapter {
        ModelAdapter::QwenImageEdit => format!("Picture {slot}"),
        ModelAdapter::QwenImage if lower.contains("2.1") || lower.contains("2_1") => {
            format!("<image{slot}>")
        }
        _ => format!("image {slot}"),
    }
}

impl CharacterDatasetConfig {
    /// Returns angle-adjusted identity acceptance threshold (side profiles naturally drop ~0.10
    /// on 2D face embedding models compared to frontal views).
    pub fn effective_threshold_for_shot(&self, shot: &CharacterShotSpec) -> f32 {
        let is_profile = shot.category == CharacterShotCategory::Profile
            || shot.expected_yaw.starts_with("profile");
        if is_profile {
            (self.min_identity_score - 0.10).clamp(0.05, self.min_identity_score)
        } else if shot.category == CharacterShotCategory::FullBody {
            (self.min_identity_score - 0.05).clamp(0.10, self.min_identity_score)
        } else {
            self.min_identity_score
        }
    }

    fn active_conflict_categories(&self, shot: &CharacterShotSpec) -> Vec<ConceptCategory> {
        let mut cats = Vec::new();
        for tag in self.active_tags_for_shot(shot) {
            let cat = tag.category();
            if cat != ConceptCategory::Other && !cats.contains(&cat) {
                cats.push(cat);
            }
        }
        cats
    }

    /// Returns `true` when at least one promoted Stage 1 anchor belongs to a shot tagged with `tag_id`.
    pub fn has_promoted_stage1_anchor_for_tag(&self, tag_id: &str) -> bool {
        self.shots.iter().any(|s| {
            s.stage == CharacterStage::Stage1Anchor
                && s.concept_tag_ids.iter().any(|id| id == tag_id)
                && self
                    .candidates
                    .get(&s.id)
                    .is_some_and(|list| list.iter().any(|c| c.promoted_anchor))
        })
    }

    /// Resolves the outfit clause for `shot` honoring `keep_signature_outfit` and stripping
    /// conflicting wardrobe/accessory items for all active signature concept tags.
    pub fn effective_outfit_phrase(&self, shot: &CharacterShotSpec) -> String {
        let base = if self.keep_signature_outfit {
            "wearing the exact same signature outfit from the reference".to_owned()
        } else if !shot.outfit_hint.trim().is_empty() {
            shot.outfit_hint.trim().to_owned()
        } else {
            "wearing simple everyday clothing".to_owned()
        };
        if self.keep_signature_outfit {
            return base;
        }
        let active_cats = self.active_conflict_categories(shot);
        if active_cats.is_empty() {
            base
        } else {
            strip_conflicting_outfit_categories(&base, &active_cats)
        }
    }

    /// Computes the `(char_ref_count, tag_ref_slots)` preview plan for `shot` matching
    /// `Project::enqueue_character_shots_with_active` so UI prompt previews match queued prompts.
    pub fn preview_ref_plan_for_shot(
        &self,
        shot: &CharacterShotSpec,
        ref_support: crate::models::ReferenceSupport,
        hero_ref_count: usize,
        max_total_refs: usize,
    ) -> (usize, Vec<(String, usize)>) {
        let max_total = max_total_refs.max(1);
        if ref_support != crate::models::ReferenceSupport::MultiRef {
            return (1, Vec::new());
        }
        let max_hero = hero_ref_count.clamp(1, 2).min(max_total);
        let active_tag_refs: Vec<(&str, &WorkInput)> = self
            .active_tags_for_shot(shot)
            .into_iter()
            .filter_map(|t| t.reference_input.as_ref().map(|inp| (t.id.as_str(), inp)))
            .collect();
        let mut unique_tag_inps: Vec<&WorkInput> = Vec::new();
        for (_, inp) in &active_tag_refs {
            if !unique_tag_inps.contains(inp) {
                unique_tag_inps.push(*inp);
            }
        }
        let reserved_tags = unique_tag_inps
            .len()
            .min(max_total.saturating_sub(max_hero));
        let max_char = max_total.saturating_sub(reserved_tags).max(1);
        let char_refs = if shot.stage == CharacterStage::Stage2Dataset {
            let promoted = self.promoted_anchor_outputs().len();
            (max_hero + promoted).min(max_char).max(1)
        } else {
            max_hero.min(max_char).max(1)
        };
        let mut slots: Vec<(String, usize)> = Vec::new();
        let mut assigned: Vec<&WorkInput> = Vec::new();
        for (tid, inp) in active_tag_refs {
            if let Some(pos) = assigned.iter().position(|x| *x == inp) {
                slots.push((tid.to_owned(), char_refs + pos + 1));
            } else if char_refs + assigned.len() < max_total {
                assigned.push(inp);
                slots.push((tid.to_owned(), char_refs + assigned.len()));
            }
        }
        (char_refs, slots)
    }

    /// Composes a model-aware generation prompt for `shot` given `anchor_count` total
    /// character reference images (`1` = Hero only, `2+` = Hero + promoted Stage 1 anchors).
    #[cfg(test)]
    pub fn compose_shot_prompt(
        &self,
        adapter: ModelAdapter,
        model_id: &str,
        shot: &CharacterShotSpec,
        anchor_count: usize,
    ) -> String {
        self.compose_shot_prompt_with_refs(adapter, model_id, shot, anchor_count, &[])
    }

    /// Composes a model-aware generation prompt for `shot` with exact 1-based reference slot
    /// separation between character references (`1..=char_ref_count`) and dedicated signature
    /// concept reference photos (`tag_ref_slots` = `[(tag_id, 1_based_slot)]`).
    pub fn compose_shot_prompt_with_refs(
        &self,
        adapter: ModelAdapter,
        model_id: &str,
        shot: &CharacterShotSpec,
        char_ref_count: usize,
        tag_ref_slots: &[(String, usize)],
    ) -> String {
        let lower = model_id.to_ascii_lowercase();
        let profile = CharacterModelProfile::resolve(adapter, model_id, self.domain);
        let char_refs = char_ref_count.max(1);
        let ref_lead = match adapter {
            ModelAdapter::QwenImageEdit => {
                if char_refs > 1 {
                    let extras: Vec<String> =
                        (2..=char_refs).map(|i| format!("Picture {i}")).collect();
                    format!(
                        "Keep the exact same character identity, facial structure, eyes, nose, jawline, skin tone, and hair from Picture 1 (cross-referenced with {}).",
                        extras.join(", ")
                    )
                } else {
                    "Keep the exact same character identity, facial structure, eyes, nose, jawline, skin tone, and hair from Picture 1.".to_owned()
                }
            }
            ModelAdapter::QwenImage if lower.contains("2.1") || lower.contains("2_1") => {
                if char_refs > 1 {
                    let extras: Vec<String> =
                        (2..=char_refs).map(|i| format!("<image{i}>")).collect();
                    format!(
                        "Maintain the exact same character identity, facial structure, skin tone, and hair from <image1> (consistent with {}).",
                        extras.join(", ")
                    )
                } else {
                    "Maintain the exact same character identity, facial structure, skin tone, and hair from <image1>.".to_owned()
                }
            }
            ModelAdapter::Flux3Klein => {
                let opening = match self.domain {
                    CharacterDomainPreset::Photorealistic => "Full-color photograph.",
                    CharacterDomainPreset::Cinematic => "Cinematic 35mm film still.",
                    CharacterDomainPreset::Stylized3d => "Stylized 3D character render.",
                    CharacterDomainPreset::Anime => "High-detail anime illustration.",
                    CharacterDomainPreset::Custom => "",
                };
                let ref_clause = if char_refs > 1 {
                    format!(
                        "Maintain the exact same character identity, facial geometry, skin tone, and hair from image 1 (consistent across all {char_refs} character reference images)."
                    )
                } else {
                    "Maintain the exact same character identity, facial geometry, skin tone, and hair from image 1.".to_owned()
                };
                if opening.is_empty() {
                    ref_clause
                } else {
                    format!("{opening} {ref_clause}")
                }
            }
            ModelAdapter::Ideogram46 => {
                if char_refs > 1 {
                    format!(
                        "Maintain exact facial and character identity from image 1 (consistent with the {} character reference angles).",
                        char_refs
                    )
                } else {
                    "Maintain the exact facial identity, proportions, and hair of the character in image 1.".to_owned()
                }
            }
            ModelAdapter::Flux1 if lower.contains("kontext") => {
                "Maintain the exact same person's facial identity, bone structure, skin tone, and hair from the input image while generating a new scene:".to_owned()
            }
            _ => {
                if char_refs > 1 {
                    format!(
                        "The exact same character from the {} character reference images, keeping identical facial structure, features, skin tone, and hair across angles.",
                        char_refs
                    )
                } else {
                    "The exact same character from the reference image, keeping identical facial structure, features, skin tone, and hair.".to_owned()
                }
            }
        };

        let active_tags = self.active_tags_for_shot(shot);
        let active_cats = self.active_conflict_categories(shot);
        let outfit = self.effective_outfit_phrase(shot);
        let cleaned_body = strip_conflicting_scene_clauses(&shot.prompt_body, &active_cats, &[]);
        let body_with_outfit = if cleaned_body.contains("{outfit}") {
            cleaned_body.replace("{outfit}", &outfit)
        } else if !outfit.is_empty() {
            if let Some(stem) = cleaned_body.strip_suffix('.') {
                format!("{stem}, {outfit}.")
            } else if cleaned_body.is_empty() {
                format!("{outfit}.")
            } else {
                format!("{cleaned_body}, {outfit}.")
            }
        } else {
            cleaned_body
        };
        let body = cleanup_clause_punctuation(&body_with_outfit);

        let mut parts: Vec<String> = vec![ref_lead];
        if !self.identity_summary.trim().is_empty() {
            parts.push(format!(
                "Immutable character traits: {}.",
                self.identity_summary.trim().trim_end_matches('.')
            ));
        }
        if !body.is_empty() {
            parts.push(body);
        }

        // Inject active secondary signature concept visual descriptions ONLY into the generation prompt
        // (never into LoRA captions so the secondary trigger absorbs the visual appearance cleanly).
        for tag in &active_tags {
            let (verb, item_desc) = split_leading_action_verb(&tag.visual_description);
            if item_desc.is_empty() {
                continue;
            }
            let dedicated_slot = tag_ref_slots
                .iter()
                .find(|(tid, _)| tid == &tag.id)
                .map(|(_, slot)| *slot);
            if let Some(slot) = dedicated_slot {
                let slot_ref = format_ref_image_slot(adapter, model_id, slot);
                parts.push(format!(
                    "Clearly {verb} the exact same {item_desc} from {slot_ref}."
                ));
            } else {
                let has_stage1_anchor_ref = shot.stage == CharacterStage::Stage2Dataset
                    && tag.anchor_in_stage1
                    && (self.has_promoted_stage1_anchor_for_tag(&tag.id) || char_refs > 1);
                if tag.reference_input.is_some() || has_stage1_anchor_ref {
                    parts.push(format!(
                        "Clearly {verb} the exact same {item_desc} from the reference."
                    ));
                } else {
                    parts.push(format!("Clearly {verb} {item_desc}."));
                }
            }
        }

        // For Stage 2 UNTAGGED contrast shots within a Stage 1-anchored tag's scope, instruct the
        // model not to copy the studio anchor's signature item (without naming its appearance!).
        if shot.stage == CharacterStage::Stage2Dataset && !self.keep_signature_outfit {
            let mut contrast_nouns: Vec<&'static str> = Vec::new();
            for tag in &self.concept_tags {
                let is_active = shot.concept_tag_ids.iter().any(|id| id == &tag.id);
                if !is_active
                    && tag.scope.matches_shot(shot)
                    && tag.anchor_in_stage1
                    && self.has_promoted_stage1_anchor_for_tag(&tag.id)
                {
                    let cat = tag.category();
                    if cat != ConceptCategory::Other {
                        let noun = cat.contrast_noun();
                        if !contrast_nouns.contains(&noun) {
                            contrast_nouns.push(noun);
                        }
                    }
                }
            }
            if !contrast_nouns.is_empty() {
                let noun_list = contrast_nouns.join(" and ");
                parts.push(format!(
                    "Wear different everyday {noun_list} matching the current outfit rather than copying the {noun_list} from the studio reference."
                ));
            }
        }

        if !self.keep_signature_outfit
            && shot.stage == CharacterStage::Stage2Dataset
            && !self.removable_traits.trim().is_empty()
        {
            let cleaned_removable =
                strip_conflicting_outfit_categories(&self.removable_traits, &active_cats);
            let rem = cleaned_removable.trim().trim_end_matches('.');
            if !rem.is_empty() {
                parts.push(format!("Replace the original reference's {rem}."));
            }
        }

        if !profile.detail_guidance.is_empty() {
            parts.push(profile.detail_guidance.to_owned());
        }

        let suffix = self.domain.style_suffix();
        if !suffix.is_empty() {
            parts.push(suffix.to_owned());
        }
        parts.join(" ")
    }

    /// Composes a single-pass 2x2 canonical turnaround sheet prompt for Stage 1 auto-splitting.
    pub fn compose_turnaround_grid_prompt(&self, adapter: ModelAdapter, model_id: &str) -> String {
        let anchor_lead = match adapter {
            ModelAdapter::QwenImageEdit => {
                "Keep the exact same character identity, face, hair, and proportions from Picture 1."
            }
            ModelAdapter::Ideogram46 => {
                "Maintain exact character identity, face, hair, and proportions from image 1."
            }
            ModelAdapter::Flux1 if model_id.to_ascii_lowercase().contains("kontext") => {
                "Transform the character from the input image into a clean 2x2 character turnaround sheet maintaining identical face, hair, and build."
            }
            _ => {
                "The exact same character from the reference image, preserving identical facial geometry, features, skin tone, and hair."
            }
        };
        let stage1_tags: Vec<&CharacterConceptTag> = self
            .concept_tags
            .iter()
            .filter(|t| t.anchor_in_stage1 && !t.visual_description.trim().is_empty())
            .collect();
        let stage1_cats: Vec<ConceptCategory> = stage1_tags
            .iter()
            .map(|t| t.category())
            .filter(|&c| c != ConceptCategory::Other)
            .collect();
        let outfit = if self.keep_signature_outfit {
            "wearing their exact signature outfit from the reference".to_owned()
        } else {
            let base = "wearing a plain fitted dark gray t-shirt and simple dark pants";
            let cleaned = strip_conflicting_outfit_categories(base, &stage1_cats);
            if cleaned.is_empty() {
                "wearing simple dark studio basics".to_owned()
            } else {
                cleaned
            }
        };
        let grid_style = match self.domain {
            CharacterDomainPreset::Anime => {
                "anime illustration character turnaround reference grid"
            }
            CharacterDomainPreset::Stylized3d => "stylized 3D character turnaround reference grid",
            CharacterDomainPreset::Cinematic => "cinematic photographic character reference grid",
            CharacterDomainPreset::Photorealistic | CharacterDomainPreset::Custom => {
                "photographic character reference grid"
            }
        };
        let mut parts = vec![
            anchor_lead.to_owned(),
            format!(
                "A clean 2x2 {grid_style} on a uniform neutral light-gray studio seamless backdrop, even softbox lighting, four equal square panels separated only by razor-thin borders with zero text or labels: top-left is a straight-on front close-up portrait with neutral expression; top-right is a 3/4 left portrait; bottom-left is a clean left side profile portrait; bottom-right is a full-body neutral standing view {outfit}."
            ),
        ];
        if !self.identity_summary.trim().is_empty() {
            parts.push(format!(
                "Immutable character traits: {}.",
                self.identity_summary.trim().trim_end_matches('.')
            ));
        }
        for tag in stage1_tags {
            let (verb, item_desc) = split_leading_action_verb(&tag.visual_description);
            if item_desc.is_empty() {
                continue;
            }
            if tag.scope == ConceptVisibilityScope::FullBody {
                parts.push(format!(
                    "In the bottom-right full-body panel, clearly {verb} {item_desc}."
                ));
            } else {
                parts.push(format!("Clearly {verb} {item_desc}."));
            }
        }
        let suffix = self.domain.style_suffix();
        if !suffix.is_empty() {
            parts.push(suffix.to_owned());
        }
        parts.join(" ")
    }

    /// Builds an anti-bleed LoRA training caption for `shot` that binds identity strictly to
    /// `<trigger_word> <class_token>` and binds active secondary signature concepts strictly to
    /// their `<trigger_token>` phrases (never leaking visual descriptions or conflicting items
    /// into captions).
    pub fn build_anti_bleed_caption(&self, shot: &CharacterShotSpec) -> String {
        let phrase = self.effective_trigger_phrase();
        let trigger = if phrase.is_empty() {
            "the character".to_owned()
        } else {
            phrase
        };
        let active_tags = self.active_tags_for_shot(shot);
        let active_cats = self.active_conflict_categories(shot);
        let active_visuals: Vec<&str> = active_tags
            .iter()
            .map(|t| t.visual_description.trim())
            .filter(|s| !s.is_empty())
            .collect();
        let outfit = if self.keep_signature_outfit {
            "in signature attire".to_owned()
        } else if !shot.outfit_hint.trim().is_empty() {
            let raw_o = shot.outfit_hint.trim();
            if active_cats.is_empty() {
                raw_o.to_owned()
            } else {
                strip_conflicting_outfit_categories(raw_o, &active_cats)
            }
        } else {
            "in casual attire".to_owned()
        };

        let cleaned_tmpl =
            strip_conflicting_scene_clauses(&shot.caption_template, &active_cats, &active_visuals);
        let raw_with_tokens = if cleaned_tmpl.trim().is_empty() {
            String::new()
        } else {
            let with_trigger = if cleaned_tmpl.contains("{trigger}") {
                cleaned_tmpl.replace("{trigger}", &trigger)
            } else {
                format!("{trigger}, {cleaned_tmpl}")
            };
            if with_trigger.contains("{outfit}") {
                with_trigger.replace("{outfit}", &outfit)
            } else if !outfit.is_empty()
                && !with_trigger
                    .to_ascii_lowercase()
                    .contains(&outfit.to_ascii_lowercase())
            {
                format!("{}, {outfit}", with_trigger.trim_end_matches(['.', ',']))
            } else {
                with_trigger
            }
        };
        let mut caption = {
            let cleaned = cleanup_clause_punctuation(&raw_with_tokens);
            if cleaned.is_empty() {
                format!(
                    "{} {trigger}, {}",
                    self.domain.medium_caption_prefix(),
                    shot.label.to_ascii_lowercase()
                )
            } else {
                cleaned
            }
        };
        let mut missing_phrases: Vec<String> = Vec::new();
        for tag in active_tags {
            let cap_phrase = tag.effective_caption_phrase();
            if cap_phrase.is_empty() {
                continue;
            }
            let tok = tag.trigger_token.trim();
            let already_present = !tok.is_empty()
                && caption
                    .to_ascii_lowercase()
                    .contains(&tok.to_ascii_lowercase());
            if !already_present {
                missing_phrases.push(cap_phrase);
            }
        }
        // Front-load active concept caption phrases right after `{trigger}, <framing>` so
        // Qwen3 / T5 / CLIP-77 cross-attention weights the accessory token strongly instead of
        // burying it at the very end of a long scene description.
        if !missing_phrases.is_empty() {
            let injected = missing_phrases.join(", ");
            let parts: Vec<&str> = caption
                .split(',')
                .map(str::trim)
                .filter(|p| !p.is_empty())
                .collect();
            if parts.len() >= 3 {
                let mut rebuilt: Vec<&str> = Vec::with_capacity(parts.len() + 1);
                rebuilt.push(parts[0]);
                rebuilt.push(parts[1]);
                rebuilt.push(&injected);
                rebuilt.extend_from_slice(&parts[2..]);
                caption = rebuilt.join(", ");
            } else {
                caption = format!("{}, {injected}", caption.trim_end_matches(['.', ',']));
            }
        }
        caption
    }
}
