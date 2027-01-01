//! Story Director work item configuration (`WorkItemKind::Story` / `ModelAdapter::Story`).
//!
//! Turns multi-paragraph prose (setting, genre, character traits, environments, outfits,
//! emotional beats) into a 1:1 linked `WorkItemKind::CharacterDataset` work item populated
//! with angle-balanced, story-driven Stage 2 shots, clean 8-angle Stage 1 studio anchors,
//! deterministic default fallbacks for any gaps, and an editable Hero portrait prompt.

use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

use super::character_dataset::{
    CharacterConceptTag, CharacterDatasetConfig, CharacterDomainPreset, CharacterPackSize,
    CharacterShotSpec, CharacterStage,
};
use super::character_presets::{DEFAULT_CUSTOM_STAGE2_SHOTS, build_default_shots_with_count};

fn default_story_custom_shot_count() -> u32 {
    DEFAULT_CUSTOM_STAGE2_SHOTS
}

/// Visual domain preference for Story -> Character synthesis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StoryDomainChoice {
    #[default]
    Auto,
    Photorealistic,
    Cinematic,
    Stylized3d,
    Anime,
    Custom,
}

impl StoryDomainChoice {
    pub const ALL: [StoryDomainChoice; 6] = [
        Self::Auto,
        Self::Photorealistic,
        Self::Cinematic,
        Self::Stylized3d,
        Self::Anime,
        Self::Custom,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Photorealistic => "photorealistic",
            Self::Cinematic => "cinematic",
            Self::Stylized3d => "stylized_3d",
            Self::Anime => "anime",
            Self::Custom => "custom",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Photorealistic => "Photo",
            Self::Cinematic => "Cinema",
            Self::Stylized3d => "3D",
            Self::Anime => "Anime",
            Self::Custom => "Custom",
        }
    }

    pub fn tooltip(self) -> &'static str {
        match self {
            Self::Auto => {
                "Infer the visual style from your story prose (falls back to Photorealistic if unspecified)."
            }
            Self::Photorealistic => CharacterDomainPreset::Photorealistic.tooltip(),
            Self::Cinematic => CharacterDomainPreset::Cinematic.tooltip(),
            Self::Stylized3d => CharacterDomainPreset::Stylized3d.tooltip(),
            Self::Anime => CharacterDomainPreset::Anime.tooltip(),
            Self::Custom => CharacterDomainPreset::Custom.tooltip(),
        }
    }

    pub fn as_override(self) -> Option<CharacterDomainPreset> {
        match self {
            Self::Auto => None,
            Self::Photorealistic => Some(CharacterDomainPreset::Photorealistic),
            Self::Cinematic => Some(CharacterDomainPreset::Cinematic),
            Self::Stylized3d => Some(CharacterDomainPreset::Stylized3d),
            Self::Anime => Some(CharacterDomainPreset::Anime),
            Self::Custom => Some(CharacterDomainPreset::Custom),
        }
    }
}

/// Outfit variation policy for Story -> Character synthesis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StoryOutfitPolicy {
    #[default]
    Auto,
    VaryOutfits,
    KeepSignature,
}

impl StoryOutfitPolicy {
    pub const ALL: [StoryOutfitPolicy; 3] = [Self::Auto, Self::VaryOutfits, Self::KeepSignature];

    pub fn id(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::VaryOutfits => "vary_outfits",
            Self::KeepSignature => "keep_signature",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::VaryOutfits => "Vary Outfits",
            Self::KeepSignature => "Signature Outfit",
        }
    }

    pub fn tooltip(self) -> &'static str {
        match self {
            Self::Auto => {
                "Infer whether the character wears varied story outfits or one iconic signature costume (defaults to varied outfits for photorealistic/cinematic characters)."
            }
            Self::VaryOutfits => {
                "Vary outfits across Stage 2 shots so clothing does not bake into the LoRA trigger word."
            }
            Self::KeepSignature => {
                "Lock the character's signature costume or uniform across all shots."
            }
        }
    }

    pub fn as_override(self) -> Option<bool> {
        match self {
            Self::Auto => None,
            Self::VaryOutfits => Some(false),
            Self::KeepSignature => Some(true),
        }
    }
}

/// Structured character bible extracted from story prose during LLM Pass 1.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct StoryCharacterProfile {
    pub character_name: String,
    pub trigger_word: String,
    pub class_token: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inferred_domain: Option<CharacterDomainPreset>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keep_signature_outfit: Option<bool>,
    pub immutable_traits: String,
    pub setting_summary: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub expression_palette: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub environments: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outfits: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lighting_moods: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub props_and_actions: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub signature_concepts: Vec<CharacterConceptTag>,
    pub hero_portrait_prompt: String,
}

/// Summary of the most recent Story -> Character synthesis run (including gap fallback telemetry).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct StoryGenerationSummary {
    pub synthesized_shots: usize,
    pub fallback_shots: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub defaulted_fields: Vec<String>,
    pub llm_model_id: String,
}

/// Full LLM synthesis result transferred between local/LAN synthesis and the app event loop.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct StoryCharacterSynthesis {
    pub profile: StoryCharacterProfile,
    pub stage2_shots: Vec<CharacterShotSpec>,
    pub synthesized_shots: usize,
    pub fallback_shots: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub defaulted_fields: Vec<String>,
}

/// Configuration for a `WorkItemKind::Story` (`STORY`) work item.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct StoryConfig {
    /// Rich multi-paragraph prose describing setting, genre, character traits, environments,
    /// outfits, props, and emotional beats.
    pub prose: String,
    /// Target Stage 2 shot pack size (`Compact12`, `Standard20`, `Comprehensive32`, or `Custom`).
    pub pack_size: CharacterPackSize,
    /// Target Stage 2 shot count when `pack_size == CharacterPackSize::Custom` (`8..=64`, default `40`).
    #[serde(default = "default_story_custom_shot_count")]
    pub custom_shot_count: u32,
    /// Optional visual style override (`Auto` infers from story prose).
    pub domain_choice: StoryDomainChoice,
    /// Optional wardrobe variation override (`Auto` infers from story prose/domain).
    pub outfit_policy: StoryOutfitPolicy,
    /// Editable Hero portrait prompt synthesized from the story (left open for user edits
    /// before creating a separate `+ Image` work item, or ignored if attaching an existing Hero).
    pub hero_portrait_prompt: String,
    /// Structured character bible extracted on the most recent LLM synthesis pass.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extracted_profile: Option<StoryCharacterProfile>,
    /// Telemetry from the most recent synthesis pass (synthesized vs. default-fallback counts).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_summary: Option<StoryGenerationSummary>,
    /// 1:1 linked `WorkItemKind::CharacterDataset` work item ID created/updated by this Story.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linked_character_work_item_id: Option<String>,
    /// Optional linked `WorkItemKind::ImageGenerate` work item ID created from `hero_portrait_prompt`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linked_hero_image_work_item_id: Option<String>,
}

impl Default for StoryConfig {
    fn default() -> Self {
        Self {
            prose: String::new(),
            pack_size: CharacterPackSize::Standard20,
            custom_shot_count: DEFAULT_CUSTOM_STAGE2_SHOTS,
            domain_choice: StoryDomainChoice::Auto,
            outfit_policy: StoryOutfitPolicy::Auto,
            hero_portrait_prompt: String::new(),
            extracted_profile: None,
            last_summary: None,
            linked_character_work_item_id: None,
            linked_hero_image_work_item_id: None,
        }
    }
}

impl StoryConfig {
    pub const STORY_PACK_SIZES: [CharacterPackSize; 4] = [
        CharacterPackSize::Compact12,
        CharacterPackSize::Standard20,
        CharacterPackSize::Comprehensive32,
        CharacterPackSize::Custom,
    ];

    pub fn is_default(&self) -> bool {
        static DEFAULT: std::sync::LazyLock<StoryConfig> =
            std::sync::LazyLock::new(StoryConfig::default);
        *self == *DEFAULT
    }

    pub fn effective_pack_size(&self) -> CharacterPackSize {
        self.pack_size
    }

    /// Exact number of Stage 2 dataset shots targeted by this Story (`12`, `20`, `32`, or `8..=64` for `Custom`).
    pub fn target_stage2_shot_count(&self) -> usize {
        match self.pack_size {
            CharacterPackSize::Compact12 => 12,
            CharacterPackSize::Standard20 => 20,
            CharacterPackSize::Comprehensive32 => 32,
            CharacterPackSize::Custom => (self.custom_shot_count as usize).clamp(
                super::character_presets::MIN_STAGE2_SHOT_COUNT_OVERRIDE,
                super::character_presets::MAX_STAGE2_SHOT_COUNT_OVERRIDE,
            ),
        }
    }

    pub fn sanitize(&mut self) {
        self.custom_shot_count = self.custom_shot_count.clamp(
            super::character_presets::MIN_STAGE2_SHOT_COUNT_OVERRIDE as u32,
            super::character_presets::MAX_STAGE2_SHOT_COUNT_OVERRIDE as u32,
        );
    }

    pub fn word_count(&self) -> usize {
        self.prose.split_whitespace().count()
    }

    pub fn compact_summary(&self) -> String {
        let words = self.word_count();
        let pack = match self.pack_size {
            CharacterPackSize::Custom => format!("Custom ({})", self.target_stage2_shot_count()),
            other => other.short_label().to_owned(),
        };
        let mut parts = Vec::new();
        if words == 0 {
            parts.push("empty story".to_owned());
        } else {
            parts.push(format!("{words} words"));
        }
        parts.push(pack);
        if let Some(prof) = &self.extracted_profile
            && !prof.character_name.trim().is_empty()
        {
            parts.push(prof.character_name.trim().to_owned());
        }
        parts.join(" · ")
    }
}

/// Derives a safe, rare lowercase LoRA trigger token from a character name (falling back to `"ohwx"`).
pub fn synthesize_trigger_word(character_name: &str) -> String {
    let first_word = character_name
        .split(|c: char| !c.is_ascii_alphanumeric())
        .find(|w| !w.is_empty())
        .unwrap_or("");
    let slug: String = first_word
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .take(8)
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if slug.len() >= 3 {
        format!("{slug}9k")
    } else {
        "ohwx".to_owned()
    }
}

/// Resolves effective `(domain, keep_signature_outfit)` combining explicit user overrides,
/// LLM-inferred values, and deterministic defaults.
pub fn resolve_story_domain_and_outfit(
    story: &StoryConfig,
    profile: &StoryCharacterProfile,
) -> (CharacterDomainPreset, bool) {
    let domain = story
        .domain_choice
        .as_override()
        .or(profile.inferred_domain)
        .unwrap_or(CharacterDomainPreset::Photorealistic);
    let default_keep = matches!(
        domain,
        CharacterDomainPreset::Stylized3d | CharacterDomainPreset::Anime
    );
    let keep_signature_outfit = story
        .outfit_policy
        .as_override()
        .or(profile.keep_signature_outfit)
        .unwrap_or(default_keep);
    (domain, keep_signature_outfit)
}

/// Builds a fresh `CharacterDatasetConfig` populated with all 8 canonical Stage 1 studio anchors
/// plus the story-synthesized Stage 2 shots (with deterministic blueprint fallbacks for any gaps).
pub fn build_character_config_from_story(
    story: &StoryConfig,
    story_work_item_id: &str,
    story_work_item_name: &str,
    synthesis: &StoryCharacterSynthesis,
) -> CharacterDatasetConfig {
    let pack = story.effective_pack_size();
    let target_s2 = story.target_stage2_shot_count();
    let (domain, keep_signature_outfit) =
        resolve_story_domain_and_outfit(story, &synthesis.profile);

    let char_name = if !synthesis.profile.character_name.trim().is_empty() {
        synthesis.profile.character_name.trim().to_owned()
    } else if !story_work_item_name.trim().is_empty() {
        story_work_item_name.trim().to_owned()
    } else {
        "Character 1".to_owned()
    };

    let trigger_word = if !synthesis.profile.trigger_word.trim().is_empty() {
        synthesis.profile.trigger_word.trim().to_owned()
    } else {
        synthesize_trigger_word(&char_name)
    };
    let class_token = if !synthesis.profile.class_token.trim().is_empty() {
        synthesis.profile.class_token.trim().to_owned()
    } else {
        "person".to_owned()
    };

    let mut cfg = CharacterDatasetConfig::new_with_presets(char_name, domain, pack);
    cfg.custom_shot_count = target_s2 as u32;
    cfg.trigger_word = trigger_word;
    cfg.class_token = class_token;
    cfg.keep_signature_outfit = keep_signature_outfit;
    cfg.identity_summary = synthesis.profile.immutable_traits.trim().to_owned();
    cfg.theme_hint = synthesis.profile.setting_summary.trim().to_owned();
    cfg.concept_tags = synthesis.profile.signature_concepts.clone();
    cfg.source_story_work_item_id = Some(story_work_item_id.to_owned());

    // Keep all 8 canonical Stage 1 studio anchors and merge/replace Stage 2 shots with synthesized ones.
    let defaults = build_default_shots_with_count(domain, target_s2, keep_signature_outfit);
    let stage1: Vec<CharacterShotSpec> = defaults
        .iter()
        .filter(|s| s.stage == CharacterStage::Stage1Anchor)
        .cloned()
        .collect();
    let stage2 = if synthesis.stage2_shots.is_empty() {
        defaults
            .into_iter()
            .filter(|s| s.stage == CharacterStage::Stage2Dataset)
            .collect()
    } else {
        synthesis.stage2_shots.clone()
    };

    let mut shots = Vec::with_capacity(stage1.len() + stage2.len());
    shots.extend(stage1);
    shots.extend(stage2);
    cfg.shots = shots;
    // Mark pack_size as Custom so the synthesized story shots are never silently overwritten
    // unless the user explicitly switches back to a static preset pack.
    cfg.pack_size = CharacterPackSize::Custom;
    cfg.sanitize();
    if !cfg.concept_tags.is_empty() {
        cfg.assign_concept_tags_to_shots();
    }
    cfg
}

/// Updates an existing 1:1 linked `CharacterDatasetConfig` in place from a new Story synthesis
/// run, preserving Stage 1 anchors, existing generated candidates, curation locks, and LoRA links.
pub fn apply_story_synthesis_to_character(
    existing: &mut CharacterDatasetConfig,
    story: &StoryConfig,
    story_work_item_id: &str,
    story_work_item_name: &str,
    synthesis: &StoryCharacterSynthesis,
) {
    let fresh = build_character_config_from_story(
        story,
        story_work_item_id,
        story_work_item_name,
        synthesis,
    );
    existing.character_name = fresh.character_name;
    existing.trigger_word = fresh.trigger_word;
    existing.class_token = fresh.class_token;
    existing.domain = fresh.domain;
    existing.keep_signature_outfit = fresh.keep_signature_outfit;
    if !fresh.identity_summary.is_empty() {
        existing.identity_summary = fresh.identity_summary;
    }
    if !fresh.theme_hint.is_empty() {
        existing.theme_hint = fresh.theme_hint;
    }
    existing.source_story_work_item_id = Some(story_work_item_id.to_owned());
    // Merge newly extracted signature concepts without overwriting user-edited concept tags.
    for new_tag in fresh.concept_tags {
        let already = existing.concept_tags.iter().any(|t| {
            t.id == new_tag.id
                || (!new_tag.trigger_token.is_empty()
                    && t.trigger_token.eq_ignore_ascii_case(&new_tag.trigger_token))
        });
        if !already {
            existing.concept_tags.push(new_tag);
        }
    }

    // Preserve any existing Stage 1 anchors (ensuring all 8 canonical Stage 1 anchors exist).
    let mut existing_s1: Vec<CharacterShotSpec> = existing
        .shots
        .iter()
        .filter(|s| s.stage == CharacterStage::Stage1Anchor)
        .cloned()
        .collect();
    let existing_s1_ids: BTreeSet<String> = existing_s1.iter().map(|s| s.id.clone()).collect();
    for s1 in fresh
        .shots
        .iter()
        .filter(|s| s.stage == CharacterStage::Stage1Anchor)
    {
        if !existing_s1_ids.contains(&s1.id) {
            existing_s1.push(s1.clone());
        }
    }

    let mut rebuilt = existing_s1;
    rebuilt.extend(
        fresh
            .shots
            .into_iter()
            .filter(|s| s.stage == CharacterStage::Stage2Dataset),
    );
    let valid_ids: BTreeSet<String> = rebuilt.iter().map(|s| s.id.clone()).collect();
    existing.shots = rebuilt;
    existing.pack_size = CharacterPackSize::Custom;
    existing.candidates.retain(|id, _| valid_ids.contains(id));
    existing
        .manually_curated_shots
        .retain(|id| valid_ids.contains(id));
    existing.sanitize();
    if !existing.concept_tags.is_empty() {
        existing.assign_concept_tags_to_shots();
    }
}
