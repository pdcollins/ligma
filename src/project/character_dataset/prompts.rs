use super::*;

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

    /// Resolves the outfit clause for `shot` honoring `keep_signature_outfit` and stripping
    /// conflicting footwear when a footwear/full-body signature concept tag is active.
    pub fn effective_outfit_phrase(&self, shot: &CharacterShotSpec) -> String {
        let base = if self.keep_signature_outfit {
            "wearing the exact same signature outfit from the reference".to_owned()
        } else if !shot.outfit_hint.trim().is_empty() {
            shot.outfit_hint.trim().to_owned()
        } else {
            "wearing simple everyday clothing".to_owned()
        };
        let has_footwear_tag = self
            .active_tags_for_shot(shot)
            .iter()
            .any(|t| t.is_footwear_like());
        if has_footwear_tag && !self.keep_signature_outfit {
            strip_conflicting_footwear(&base)
        } else {
            base
        }
    }

    /// Composes a model-aware generation prompt for `shot` given `anchor_count` total
    /// reference images (`1` = Hero only, `2+` = Hero + promoted Stage 1 anchors).
    pub fn compose_shot_prompt(
        &self,
        adapter: ModelAdapter,
        model_id: &str,
        shot: &CharacterShotSpec,
        anchor_count: usize,
    ) -> String {
        let lower = model_id.to_ascii_lowercase();
        let profile = CharacterModelProfile::resolve(adapter, model_id, self.domain);
        let ref_lead = match adapter {
            ModelAdapter::QwenImageEdit => {
                if anchor_count > 1 {
                    let extras: Vec<String> =
                        (2..=anchor_count).map(|i| format!("Picture {i}")).collect();
                    format!(
                        "Keep the exact same character identity, facial structure, eyes, nose, jawline, skin tone, and hair from Picture 1 (cross-referenced with {}).",
                        extras.join(", ")
                    )
                } else {
                    "Keep the exact same character identity, facial structure, eyes, nose, jawline, skin tone, and hair from Picture 1.".to_owned()
                }
            }
            ModelAdapter::QwenImage if lower.contains("2.1") || lower.contains("2_1") => {
                if anchor_count > 1 {
                    let extras: Vec<String> =
                        (2..=anchor_count).map(|i| format!("<image{i}>")).collect();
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
                let ref_clause = if anchor_count > 1 {
                    format!(
                        "Maintain the exact same character identity, facial geometry, skin tone, and hair from image 1 (consistent across all {anchor_count} reference images)."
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
                if anchor_count > 1 {
                    format!(
                        "Maintain exact facial and character identity from image 1 (consistent with the {} reference angles).",
                        anchor_count
                    )
                } else {
                    "Maintain the exact facial identity, proportions, and hair of the character in image 1.".to_owned()
                }
            }
            ModelAdapter::Flux1 if lower.contains("kontext") => {
                "Maintain the exact same person's facial identity, bone structure, skin tone, and hair from the input image while generating a new scene:".to_owned()
            }
            _ => {
                if anchor_count > 1 {
                    format!(
                        "The exact same character from the {} reference images, keeping identical facial structure, features, skin tone, and hair across angles.",
                        anchor_count
                    )
                } else {
                    "The exact same character from the reference image, keeping identical facial structure, features, skin tone, and hair.".to_owned()
                }
            }
        };

        let outfit = self.effective_outfit_phrase(shot);
        let body = shot.prompt_body.replace("{outfit}", &outfit);

        let mut parts: Vec<String> = vec![ref_lead];
        if !self.identity_summary.trim().is_empty() {
            parts.push(format!(
                "Immutable character traits: {}.",
                self.identity_summary.trim().trim_end_matches('.')
            ));
        }
        parts.push(body.trim().to_owned());

        // Inject active secondary signature concept visual descriptions ONLY into the generation prompt
        // (never into LoRA captions so the secondary trigger absorbs the visual appearance cleanly).
        let active_tags = self.active_tags_for_shot(shot);
        for tag in &active_tags {
            let desc = tag.visual_description.trim().trim_end_matches('.');
            if desc.is_empty() {
                continue;
            }
            let has_visual_ref = tag.reference_input.is_some()
                || (shot.stage == CharacterStage::Stage2Dataset && tag.anchor_in_stage1);
            if has_visual_ref {
                parts.push(format!(
                    "Clearly wearing the exact same {desc} from the reference."
                ));
            } else {
                parts.push(format!("Clearly wearing {desc}."));
            }
        }

        if !self.keep_signature_outfit
            && shot.stage == CharacterStage::Stage2Dataset
            && !self.removable_traits.trim().is_empty()
        {
            parts.push(format!(
                "Replace the original reference's {}.",
                self.removable_traits.trim().trim_end_matches('.')
            ));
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
        let outfit = if self.keep_signature_outfit {
            "wearing their exact signature outfit from the reference"
        } else {
            "wearing a plain fitted dark gray t-shirt and simple dark pants"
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
        let suffix = self.domain.style_suffix();
        if !suffix.is_empty() {
            parts.push(suffix.to_owned());
        }
        parts.join(" ")
    }

    /// Builds an anti-bleed LoRA training caption for `shot` that binds identity strictly to
    /// `<trigger_word> <class_token>` and binds active secondary signature concepts strictly to
    /// their `<trigger_token>` phrases (never leaking visual descriptions into captions).
    pub fn build_anti_bleed_caption(&self, shot: &CharacterShotSpec) -> String {
        let phrase = self.effective_trigger_phrase();
        let trigger = if phrase.is_empty() {
            "the character".to_owned()
        } else {
            phrase
        };
        let active_tags = self.active_tags_for_shot(shot);
        let has_footwear_tag = active_tags.iter().any(|t| t.is_footwear_like());
        let outfit = if self.keep_signature_outfit {
            "in signature attire".to_owned()
        } else if !shot.outfit_hint.trim().is_empty() {
            let raw_o = shot.outfit_hint.trim();
            if has_footwear_tag {
                strip_conflicting_footwear(raw_o)
            } else {
                raw_o.to_owned()
            }
        } else {
            "in casual attire".to_owned()
        };
        let raw = shot
            .caption_template
            .replace("{trigger}", &trigger)
            .replace("{outfit}", &outfit);
        let mut caption = {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                format!(
                    "{} {trigger}, {}",
                    self.domain.medium_caption_prefix(),
                    shot.label.to_ascii_lowercase()
                )
            } else {
                trimmed.to_owned()
            }
        };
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
                caption = format!("{}, {cap_phrase}", caption.trim_end_matches(['.', ',']));
            }
        }
        caption
    }
}
