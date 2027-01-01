//! Character Consistency & LoRA Dataset Studio configuration (`WorkItemKind::CharacterDataset`).
//!
//! Bootstraps a diverse, identity-consistent 12–32 image LoRA training dataset from a single
//! hero character image via 2-stage progressive anchor generation, automated identity/yaw scoring,
//! and 1-click handoff into `WorkItemKind::LoraTrain`.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

use super::character_presets::{
    DEFAULT_CUSTOM_STAGE2_SHOTS, build_default_shots, build_default_shots_with_count,
};
use super::{ModelAdapter, WorkInput};

fn is_false(v: &bool) -> bool {
    !*v
}

fn default_true() -> bool {
    true
}

fn default_custom_shot_count() -> u32 {
    DEFAULT_CUSTOM_STAGE2_SHOTS
}

/// Which shot framing categories can visibly render a secondary signature concept / accessory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConceptVisibilityScope {
    /// Only full-body shots (e.g., signature boots, shoes, trousers, skirts).
    #[default]
    FullBody,
    /// Waist-up and full-body shots (e.g., signature jacket, coat, backpack, belt, prop).
    UpperAndFullBody,
    /// Close-up, medium portrait, waist-up, and full-body shots (e.g., glasses, necklace, hat, scarf).
    HeadAndUp,
    /// Eligible across all framing categories.
    AllShots,
}

impl ConceptVisibilityScope {
    pub const ALL: [Self; 4] = [
        Self::FullBody,
        Self::UpperAndFullBody,
        Self::HeadAndUp,
        Self::AllShots,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Self::FullBody => "full_body",
            Self::UpperAndFullBody => "upper_and_full_body",
            Self::HeadAndUp => "head_and_up",
            Self::AllShots => "all_shots",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::FullBody => "Full-Body",
            Self::UpperAndFullBody => "Waist-Up+",
            Self::HeadAndUp => "Head & Up",
            Self::AllShots => "All Shots",
        }
    }

    pub fn tooltip(self) -> &'static str {
        match self {
            Self::FullBody => {
                "Applies only to Full-Body shots (ideal for boots, shoes, and lower-body wardrobe)."
            }
            Self::UpperAndFullBody => {
                "Applies to Waist-Up, Action, and Full-Body shots (ideal for jackets, bags, belts, or props)."
            }
            Self::HeadAndUp => {
                "Applies to Close-Ups, Portraits, Profiles, Waist-Up, and Full-Body shots (ideal for glasses, jewelry, hats, or scarves)."
            }
            Self::AllShots => "Eligible on every shot across Stage 1 and Stage 2.",
        }
    }

    pub fn matches_shot(self, shot: &CharacterShotSpec) -> bool {
        if shot.category == CharacterShotCategory::AccessoryDetail {
            return false;
        }
        match self {
            Self::FullBody => shot.category == CharacterShotCategory::FullBody,
            Self::UpperAndFullBody => matches!(
                shot.category,
                CharacterShotCategory::WaistUp
                    | CharacterShotCategory::FullBody
                    | CharacterShotCategory::Action
            ),
            Self::HeadAndUp | Self::AllShots => true,
        }
    }
}

/// Secondary LoRA trigger concept (signature accessory, footwear, garment, or prop) bound cleanly
/// via anti-bleed separation: `visual_description` goes ONLY into generation prompts while
/// `caption_phrase` (e.g. `wearing ohwx_boots`) goes ONLY into LoRA training captions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CharacterConceptTag {
    pub id: String,
    /// Secondary LoRA trigger token (e.g., `ohwx_boots`, `mira9k_jacket`).
    pub trigger_token: String,
    /// Optional human-readable label (falls back to `trigger_token`).
    pub label: String,
    /// Exact physical visual description injected ONLY into generation prompts (never into captions).
    pub visual_description: String,
    /// LoRA training caption phrase containing the trigger token (defaults to `wearing <trigger_token>`).
    pub caption_phrase: String,
    /// Framing scope determining which shots can visibly display this item.
    pub scope: ConceptVisibilityScope,
    /// Fraction of eligible Stage 2 shots tagged with this concept (`0.25..=1.0`, default `0.75`).
    /// Untagged eligible shots act as contrast samples so the concept stays disentangled from the main trigger.
    pub target_coverage: f32,
    /// Include on matching Stage 1 studio anchors so promoted anchors visually lock the item into Stage 2.
    pub anchor_in_stage1: bool,
    /// Optional dedicated reference image for this item, attached ONLY to shots tagged with this concept.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_input: Option<WorkInput>,
    /// Export `reference_input` directly into linked `+ LoRA` training as a standalone close-up
    /// product/detail sample captioned with only this concept's trigger (never the character trigger).
    #[serde(default = "default_true")]
    pub include_ref_in_lora: bool,
}

impl Default for CharacterConceptTag {
    fn default() -> Self {
        Self {
            id: "tag-1".to_owned(),
            trigger_token: String::new(),
            label: String::new(),
            visual_description: String::new(),
            caption_phrase: String::new(),
            scope: ConceptVisibilityScope::FullBody,
            target_coverage: 0.75,
            anchor_in_stage1: true,
            reference_input: None,
            include_ref_in_lora: true,
        }
    }
}

/// Broad wardrobe/accessory category inferred from a `CharacterConceptTag` so conflicting
/// default/LLM-tailored items in the same slot (e.g., generic sneakers when a signature shoes tag
/// is active, or a generic jacket when a signature coat tag is active) are stripped cleanly from
/// both generation prompts and LoRA captions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConceptCategory {
    Footwear,
    Outerwear,
    Bottomwear,
    Eyewear,
    Headwear,
    Neckwear,
    Bag,
    Gloves,
    Jewelry,
    Other,
}

impl ConceptCategory {
    /// Human-readable category name for LLM prompts and contrast-shot instructions.
    pub fn label(self) -> &'static str {
        match self {
            Self::Footwear => "footwear",
            Self::Outerwear => "outerwear/jacket",
            Self::Bottomwear => "trousers/bottomwear",
            Self::Eyewear => "eyewear/glasses",
            Self::Headwear => "headwear/hat",
            Self::Neckwear => "neckwear/scarf/necklace",
            Self::Bag => "bag/pack",
            Self::Gloves => "gloves",
            Self::Jewelry => "jewelry/watch",
            Self::Other => "accessory/prop",
        }
    }

    /// Plain singular/mass noun used in natural-language contrast guidance.
    pub fn contrast_noun(self) -> &'static str {
        match self {
            Self::Footwear => "footwear",
            Self::Outerwear => "outerwear",
            Self::Bottomwear => "bottoms",
            Self::Eyewear => "eyewear",
            Self::Headwear => "headwear",
            Self::Neckwear => "neckwear",
            Self::Bag => "bag",
            Self::Gloves => "gloves",
            Self::Jewelry => "jewelry",
            Self::Other => "accessory",
        }
    }

    pub fn keywords(self) -> &'static [&'static str] {
        match self {
            Self::Footwear => &[
                "shoe",
                "boot",
                "bootie",
                "sneaker",
                "loafer",
                "heel",
                "sandal",
                "footwear",
                "trainer",
                "oxford",
                "low-top",
                "low top",
                "high-top",
                "high top",
                "mid-top",
                "mid top",
                "runner",
                "clog",
                "slipper",
                "mule",
                "pump",
                "stiletto",
                "moccasin",
                "brogue",
                "derby",
                "espadrille",
                "wedge",
                "flip-flop",
                "flip flop",
                "cleat",
                "kick",
                "chelsea",
                "wingtip",
                "chukka",
                "platform",
                "mary jane",
                "ballet flat",
                "flats",
                "barefoot",
            ],
            Self::Outerwear => &[
                "jacket",
                "coat",
                "overcoat",
                "trench",
                "parka",
                "blazer",
                "cardigan",
                "hoodie",
                "windbreaker",
                "bomber",
                "vest",
                "cape",
                "cloak",
                "poncho",
                "peacoat",
                "overshirt",
                "anorak",
                "duster",
                "trenchcoat",
                "raincoat",
                "greatcoat",
                "shacket",
            ],
            Self::Bottomwear => &[
                "jeans",
                "trouser",
                "pant",
                "chino",
                "jogger",
                "skirt",
                "shorts",
                "legging",
                "slacks",
                "cargo pant",
                "denim pant",
                "culotte",
            ],
            Self::Eyewear => &[
                "glasses",
                "eyeglass",
                "sunglass",
                "spectacle",
                "goggle",
                "monocle",
                "eyewear",
                "shades",
            ],
            Self::Headwear => &[
                "hat",
                "cap",
                "beanie",
                "beret",
                "fedora",
                "helmet",
                "crown",
                "tiara",
                "headband",
                "bandana",
                "turban",
                "visor",
                "trilby",
                "stetson",
                "sombrero",
                "bonnet",
                "headscarf",
            ],
            Self::Neckwear => &[
                "scarf",
                "necklace",
                "pendant",
                "choker",
                "locket",
                "chain",
                "necktie",
                "bowtie",
                "bow tie",
                "cravat",
                "ascot",
                "medallion",
                "amulet",
                "tie",
                "bandanna",
            ],
            Self::Bag => &[
                "bag",
                "backpack",
                "satchel",
                "purse",
                "handbag",
                "tote",
                "briefcase",
                "messenger bag",
                "crossbody",
                "duffel",
                "clutch",
                "rucksack",
                "knapsack",
                "fanny pack",
                "pouch",
                "holster",
            ],
            Self::Gloves => &["glove", "mitten", "gauntlet", "bracer"],
            Self::Jewelry => &[
                "earring",
                "bracelet",
                "bangle",
                "ring",
                "wristwatch",
                "watch",
                "brooch",
                "anklet",
                "cufflink",
            ],
            Self::Other => &[],
        }
    }
}

/// Checks whether `text` contains any keyword in `terms` on ASCII word boundaries
/// (accepting regular plural `-s` / `-es` suffixes so e.g. `"shoe"` matches `"shoes"` and
/// `"hat"` does NOT falsely match `"that"` or `"ring"` inside `"wearing"`).
pub(crate) fn contains_word_term(text: &str, terms: &[&str]) -> bool {
    if text.is_empty() || terms.is_empty() {
        return false;
    }
    let low = text.to_ascii_lowercase();
    let bytes = low.as_bytes();
    for &term in terms {
        let tb = term.as_bytes();
        if tb.is_empty() || tb.len() > bytes.len() {
            continue;
        }
        let mut start = 0usize;
        while let Some(rel) = low[start..].find(term) {
            let pos = start + rel;
            let end = pos + tb.len();
            let left_ok = pos == 0 || !bytes[pos - 1].is_ascii_alphanumeric();
            let right_ok = (end == bytes.len() || !bytes[end].is_ascii_alphanumeric())
                || (bytes[end] == b's'
                    && (end + 1 == bytes.len() || !bytes[end + 1].is_ascii_alphanumeric()))
                || (end + 1 < bytes.len()
                    && bytes[end] == b'e'
                    && bytes[end + 1] == b's'
                    && (end + 2 == bytes.len() || !bytes[end + 2].is_ascii_alphanumeric()));
            if left_ok && right_ok {
                return true;
            }
            start = pos + 1;
        }
    }
    false
}

impl CharacterConceptTag {
    pub fn display_name(&self) -> String {
        if !self.trigger_token.trim().is_empty() {
            self.trigger_token.trim().to_owned()
        } else if !self.label.trim().is_empty() {
            self.label.trim().to_owned()
        } else {
            self.id.clone()
        }
    }

    pub fn effective_caption_phrase(&self) -> String {
        let cap = self.caption_phrase.trim();
        let tok = self.trigger_token.trim();
        if !cap.is_empty() {
            if !tok.is_empty() && !cap.to_ascii_lowercase().contains(&tok.to_ascii_lowercase()) {
                format!("{cap} {tok}")
            } else {
                cap.to_owned()
            }
        } else if !tok.is_empty() {
            format!("wearing {tok}")
        } else {
            String::new()
        }
    }

    /// Returns a standalone product/detail LoRA caption for this tag's dedicated reference photo
    /// (without the character's main trigger phrase or leading `"wearing "` verb).
    pub fn standalone_product_caption(&self, domain: CharacterDomainPreset) -> String {
        let cap = self.effective_caption_phrase();
        let noun = {
            let low = cap.to_ascii_lowercase();
            let stripped = [
                "wearing ",
                "dressed in ",
                "sporting ",
                "carrying ",
                "holding ",
            ]
            .iter()
            .find_map(|p| low.starts_with(p).then(|| cap[p.len()..].trim()))
            .unwrap_or(cap.trim());
            if stripped.is_empty() {
                self.trigger_token.trim()
            } else {
                stripped
            }
        };
        let medium = match domain {
            CharacterDomainPreset::Photorealistic => "close-up product photograph of",
            CharacterDomainPreset::Cinematic => "cinematic close-up shot of",
            CharacterDomainPreset::Stylized3d => "close-up 3D render of",
            CharacterDomainPreset::Anime => "close-up anime illustration of",
            CharacterDomainPreset::Custom => "close-up detail image of",
        };
        if noun.is_empty() {
            format!("{medium} signature accessory")
        } else {
            format!("{medium} {noun}, clean neutral background, sharp detail")
        }
    }

    /// Returns `true` when `trigger_token` shares a subword prefix with the character's main
    /// `trigger_word` (e.g. `ohwx_shoes` vs `ohwx`), which weakens concept disentanglement in BPE
    /// tokenizers compared to a disjoint rare token like `zqv9k`.
    pub fn overlaps_main_trigger(&self, main_trigger: &str) -> bool {
        let main = main_trigger
            .split_whitespace()
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        let tok = self.trigger_token.trim().to_ascii_lowercase();
        if main.len() < 3 || tok.is_empty() {
            return false;
        }
        tok == main || tok.starts_with(&format!("{main}_")) || tok.starts_with(&format!("{main}-"))
    }

    /// Infers the broad wardrobe/accessory category for conflict stripping and LLM guidance.
    pub fn category(&self) -> ConceptCategory {
        // Normalize underscores in trigger tokens (e.g. `ohwx_shoes` -> `ohwx shoes`) so
        // word-boundary matching recognizes token suffixes cleanly.
        let combined = format!(
            "{} {} {} {}",
            self.trigger_token.replace('_', " "),
            self.label.replace('_', " "),
            self.visual_description,
            self.caption_phrase.replace('_', " ")
        );
        const ORDERED: [ConceptCategory; 9] = [
            ConceptCategory::Footwear,
            ConceptCategory::Eyewear,
            ConceptCategory::Headwear,
            ConceptCategory::Bag,
            ConceptCategory::Gloves,
            ConceptCategory::Neckwear,
            ConceptCategory::Jewelry,
            ConceptCategory::Bottomwear,
            ConceptCategory::Outerwear,
        ];
        for cat in ORDERED {
            if contains_word_term(&combined, cat.keywords()) {
                return cat;
            }
        }
        if self.scope == ConceptVisibilityScope::FullBody
            && self.visual_description.trim().is_empty()
        {
            return ConceptCategory::Footwear;
        }
        ConceptCategory::Other
    }

    pub fn sanitize(&mut self) {
        self.trigger_token = self.trigger_token.trim().to_owned();
        self.label = self.label.trim().to_owned();
        self.visual_description = self.visual_description.trim().to_owned();
        self.caption_phrase = self.caption_phrase.trim().to_owned();
        if !self.target_coverage.is_finite() {
            self.target_coverage = 0.75;
        } else {
            self.target_coverage = self.target_coverage.clamp(0.0, 1.0);
        }
    }
}

/// Model- and domain-aware generation profile for Character Studio synthesis.
/// Dynamically tailors prompt phrasing, default steps/CFG/reference dimension, reference count cap,
/// and default negative prompt without mutating stored shot blueprints when switching models.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CharacterModelProfile {
    pub profile_label: &'static str,
    pub max_references: usize,
    pub default_steps: u32,
    pub default_guidance: Option<f32>,
    pub default_true_cfg: Option<f32>,
    pub default_max_ref_dim: u32,
    pub supports_negative: bool,
    pub default_negative_prompt: &'static str,
    pub detail_guidance: &'static str,
    pub tuning_note: &'static str,
}

impl CharacterModelProfile {
    pub fn resolve(adapter: ModelAdapter, model_id: &str, domain: CharacterDomainPreset) -> Self {
        let lower = model_id.to_ascii_lowercase();
        let is_base = lower.contains("base");
        let is_photo = matches!(
            domain,
            CharacterDomainPreset::Photorealistic | CharacterDomainPreset::Cinematic
        );
        let domain_negative = match domain {
            CharacterDomainPreset::Photorealistic | CharacterDomainPreset::Cinematic => {
                "clumped hair, plastic hair, smooth airbrushed skin, waxy, painterly, soft focus, blurry, deformed features"
            }
            CharacterDomainPreset::Stylized3d => {
                "blurry, muddy textures, inconsistent proportions, deformed features, flat lighting"
            }
            CharacterDomainPreset::Anime => {
                "blurry, muddy linework, inconsistent face proportions, deformed features, photorealistic skin"
            }
            CharacterDomainPreset::Custom => "blurry, soft focus, deformed features",
        };
        let base_detail_guidance = match domain {
            CharacterDomainPreset::Photorealistic | CharacterDomainPreset::Cinematic => {
                "Render distinct individual hair strands, wispy hairline hairs, natural skin pores, and crisp optical focus on the eyes."
            }
            CharacterDomainPreset::Stylized3d => {
                "Render clean sculpted hair strands, crisp surface materials, and consistent character geometry."
            }
            CharacterDomainPreset::Anime => {
                "Render crisp linework, separated hair locks, clean cel shading, and sharp eye detail."
            }
            CharacterDomainPreset::Custom => "",
        };

        match adapter {
            ModelAdapter::Flux2KleinKv if is_base => Self {
                profile_label: "FLUX.2-klein Base (Undistilled)",
                max_references: 4,
                default_steps: 45,
                default_guidance: Some(4.5),
                default_true_cfg: None,
                default_max_ref_dim: 1024,
                supports_negative: true,
                default_negative_prompt: domain_negative,
                detail_guidance: base_detail_guidance,
                tuning_note: "Undistilled Base: injects hair/skin optical cues, 45 steps, CFG 4.5, 1024 px refs, and anti-clumping negative prompt.",
            },
            ModelAdapter::Flux2KleinKv => Self {
                profile_label: "FLUX.2-klein Distilled (KV / Fast)",
                max_references: 4,
                default_steps: 6,
                default_guidance: None,
                default_true_cfg: None,
                default_max_ref_dim: 1024,
                supports_negative: false,
                default_negative_prompt: "",
                detail_guidance: "",
                tuning_note: "Step-distilled Klein: concise natural prose (no CFG/negative), 4–8 steps, and 1024 px multi-ref caching.",
            },
            ModelAdapter::Flux3Klein if is_base => Self {
                profile_label: "FLUX.3 Image Klein Base",
                max_references: 8,
                default_steps: 50,
                default_guidance: Some(3.5),
                default_true_cfg: None,
                default_max_ref_dim: 1024,
                supports_negative: true,
                default_negative_prompt: domain_negative,
                detail_guidance: base_detail_guidance,
                tuning_note: "FLUX.3 Base: full-scene prose with up to 8 multi-angle refs, 50 steps, CFG 3.5, and negative prompt.",
            },
            ModelAdapter::Flux3Klein => Self {
                profile_label: "FLUX.3 Image Klein Distilled",
                max_references: 8,
                default_steps: 16,
                default_guidance: None,
                default_true_cfg: None,
                default_max_ref_dim: 1024,
                supports_negative: false,
                default_negative_prompt: "",
                detail_guidance: "",
                tuning_note: "FLUX.3 Distilled: full-scene prose with up to 8 multi-angle refs, 16 steps (CFG-free).",
            },
            ModelAdapter::QwenImageEdit => Self {
                profile_label: "Qwen-Image-Edit",
                max_references: 3,
                default_steps: 40,
                default_guidance: None,
                default_true_cfg: Some(4.0),
                default_max_ref_dim: 1024,
                supports_negative: true,
                default_negative_prompt: domain_negative,
                detail_guidance: if is_photo {
                    "Preserve crisp hair strand detail and natural skin texture."
                } else {
                    ""
                },
                tuning_note: "Qwen-Image-Edit: uses `Picture 1/2/3` anchors, True CFG 4.0, 40 steps, and negative prompt.",
            },
            ModelAdapter::QwenImage if lower.contains("2.1") || lower.contains("2_1") => Self {
                profile_label: "Qwen-Image-2.1 (Multi-Ref)",
                max_references: 8,
                default_steps: 40,
                default_guidance: None,
                default_true_cfg: None,
                default_max_ref_dim: 1024,
                supports_negative: false,
                default_negative_prompt: "",
                detail_guidance: "",
                tuning_note: "Qwen-Image-2.1: uses `<image1>`..`<image8>` multi-angle references at 40 steps.",
            },
            ModelAdapter::Ideogram46 => Self {
                profile_label: "Ideogram 4.6",
                max_references: 4,
                default_steps: 12,
                default_guidance: None,
                default_true_cfg: None,
                default_max_ref_dim: 1024,
                supports_negative: false,
                default_negative_prompt: "",
                detail_guidance: "",
                tuning_note: "Ideogram 4.6: uses `image 1` surgical identity framing at 12 steps (CFG-free).",
            },
            ModelAdapter::Flux2Dev => Self {
                profile_label: "FLUX.2-dev (32B)",
                max_references: 4,
                default_steps: 32,
                default_guidance: Some(4.0),
                default_true_cfg: None,
                default_max_ref_dim: 1024,
                supports_negative: false,
                default_negative_prompt: "",
                detail_guidance: base_detail_guidance,
                tuning_note: "FLUX.2-dev: rich natural prose with micro-detail cues, 32 steps, CFG 4.0, up to 4 refs.",
            },
            ModelAdapter::Flux1 if lower.contains("kontext") => Self {
                profile_label: "FLUX.1-Kontext-dev",
                max_references: 1,
                default_steps: 28,
                default_guidance: Some(2.5),
                default_true_cfg: None,
                default_max_ref_dim: 1024,
                supports_negative: false,
                default_negative_prompt: "",
                detail_guidance: "",
                tuning_note: "FLUX.1-Kontext: routes each shot to the single closest-angle anchor at 28 steps, CFG 2.5.",
            },
            ModelAdapter::Sd15 => Self {
                profile_label: "Stable Diffusion 1.5",
                max_references: 1,
                default_steps: 30,
                default_guidance: Some(7.5),
                default_true_cfg: None,
                default_max_ref_dim: 768,
                supports_negative: true,
                default_negative_prompt: domain_negative,
                detail_guidance: "",
                tuning_note: "SD 1.5: concise CLIP-safe prompt, 30 steps, CFG 7.5, and negative prompt.",
            },
            _ => {
                let caps = adapter.capabilities(model_id);
                let (_, _, def_steps) = crate::workspace::steps_range_for_model(adapter, model_id);
                let def_g = if caps.uses_guidance_scale {
                    Some(crate::workspace::guidance_range_for_model(adapter, model_id).2)
                } else {
                    None
                };
                Self {
                    profile_label: adapter.label(),
                    max_references: match crate::models::character_reference_support(
                        adapter, model_id,
                    ) {
                        crate::models::ReferenceSupport::MultiRef => 4,
                        crate::models::ReferenceSupport::SingleRef
                        | crate::models::ReferenceSupport::Img2ImgOnly => 1,
                    },
                    default_steps: def_steps,
                    default_guidance: def_g,
                    default_true_cfg: caps.uses_true_cfg_scale.then_some(4.0),
                    default_max_ref_dim: 1024,
                    supports_negative: caps.uses_negative_prompt,
                    default_negative_prompt: if caps.uses_negative_prompt {
                        domain_negative
                    } else {
                        ""
                    },
                    detail_guidance: if caps.uses_negative_prompt {
                        base_detail_guidance
                    } else {
                        ""
                    },
                    tuning_note: "Model-default character synthesis settings with closest-angle anchor routing.",
                }
            }
        }
    }
}

fn part_conflicts_with_categories(part: &str, categories: &[ConceptCategory]) -> bool {
    // Never strip framing cues like `"footwear profile"` in Stage 1 side-profile prompts.
    let low = part.to_ascii_lowercase();
    if low.contains("footwear profile") {
        return false;
    }
    categories
        .iter()
        .any(|&cat| contains_word_term(part, cat.keywords()))
}

fn split_ascii_ci_once<'a>(s: &'a str, needle_lower: &str) -> Option<(&'a str, &'a str)> {
    let low = s.to_ascii_lowercase();
    let idx = low.find(needle_lower)?;
    Some((&s[..idx], &s[idx + needle_lower.len()..]))
}

fn rsplit_ascii_ci_once<'a>(s: &'a str, needle_lower: &str) -> Option<(&'a str, &'a str)> {
    let low = s.to_ascii_lowercase();
    let idx = low.rfind(needle_lower)?;
    Some((&s[..idx], &s[idx + needle_lower.len()..]))
}

/// Strips clauses matching any of `categories` from an `outfit_hint` string (e.g. removing
/// sneakers/boots/oxfords when a signature footwear tag is active, or removing jackets/coats when
/// a signature outerwear tag is active), preserving grammatical `"wearing ..."` structure.
pub fn strip_conflicting_outfit_categories(outfit: &str, categories: &[ConceptCategory]) -> String {
    let trimmed = outfit.trim();
    if trimmed.is_empty() || categories.is_empty() {
        return trimmed.to_owned();
    }
    if !part_conflicts_with_categories(trimmed, categories) {
        return trimmed.to_owned();
    }

    // Preserve any leading `"wearing "` / `"in "` / `"dressed in "` verb phrase while stripping items.
    let lower = trimmed.to_ascii_lowercase();
    let (prefix, rest) = if lower.starts_with("wearing ") {
        (&trimmed[..8], trimmed[8..].trim())
    } else if lower.starts_with("dressed in ") {
        (&trimmed[..11], trimmed[11..].trim())
    } else if lower.starts_with("in ") {
        (&trimmed[..3], trimmed[3..].trim())
    } else {
        ("", trimmed)
    };

    // Break comma-separated clauses AND internal connectors (` paired with `, ` finished with `,
    // ` and `, ` with `, ` plus `, ` over `) into clean sub-items.
    let mut kept: Vec<String> = Vec::new();
    for raw_comma in rest.split(',') {
        let mut piece = raw_comma.trim();
        if piece.is_empty() {
            continue;
        }
        // Strip leading conjunction on list items (`"and suede boots"`, `"with clean sneakers"`).
        for lead in ["and ", "paired with ", "finished with ", "with ", "plus "] {
            if piece.to_ascii_lowercase().starts_with(lead) {
                piece = piece[lead.len()..].trim();
                break;
            }
        }
        if piece.is_empty() {
            continue;
        }

        // First check if the piece is `<outerwear> over <innerwear>` where the left side conflicts
        // (e.g. `"tan trench coat over black trousers and leather boots"` with Outerwear active ->
        // keep `"black trousers and leather boots"`, then continue checking the right side!).
        if let Some((left, right)) = split_ascii_ci_once(piece, " over ") {
            let left_bad = part_conflicts_with_categories(left, categories);
            let right_bad = part_conflicts_with_categories(right, categories);
            if left_bad && !right_bad {
                kept.push(right.trim().to_owned());
                continue;
            } else if left_bad && right_bad {
                // Both sides have a conflict; try cleaning the right side individually below.
                piece = right.trim();
            } else if !left_bad && right_bad {
                // Keep left and try stripping just the conflicting tail off the right side
                // (e.g. `"tan trench coat over black trousers and leather boots"` with Footwear).
                if let Some((r_head, r_tail)) = rsplit_ascii_ci_once(right, " and ")
                    && !part_conflicts_with_categories(r_head, categories)
                    && part_conflicts_with_categories(r_tail, categories)
                {
                    kept.push(format!("{} over {}", left.trim(), r_head.trim()));
                    continue;
                }
                if let Some((r_head, r_tail)) = rsplit_ascii_ci_once(right, " with ")
                    && !part_conflicts_with_categories(r_head, categories)
                    && part_conflicts_with_categories(r_tail, categories)
                {
                    kept.push(format!("{} over {}", left.trim(), r_head.trim()));
                    continue;
                }
                kept.push(left.trim().to_owned());
                continue;
            }
        }

        if !part_conflicts_with_categories(piece, categories) {
            kept.push(piece.to_owned());
            continue;
        }

        // Piece itself conflicts — check if it joins a clean part and a conflicting part via
        // `" paired with "`, `" finished with "`, `" and "`, `" with "`, or `" plus "`.
        let mut salvaged = false;
        for conn in [
            " paired with ",
            " finished with ",
            " and ",
            " with ",
            " plus ",
        ] {
            if let Some((head, tail)) = rsplit_ascii_ci_once(piece, conn) {
                let head_bad = part_conflicts_with_categories(head, categories);
                let tail_bad = part_conflicts_with_categories(tail, categories);
                if !head_bad && tail_bad {
                    let h = head.trim();
                    if !h.is_empty() {
                        kept.push(h.to_owned());
                    }
                    salvaged = true;
                    break;
                } else if head_bad && !tail_bad {
                    // Only salvage `"<bad> and <good>"` or `"<bad> plus <good>"` (NOT `"wool coat with upturned collar"` where `tail` is a detail of the coat!).
                    if matches!(conn, " and " | " plus ") {
                        let t = tail.trim();
                        if !t.is_empty() {
                            kept.push(t.to_owned());
                        }
                    }
                    salvaged = true;
                    break;
                }
            }
        }
        let _ = salvaged;
    }

    if kept.is_empty() {
        return String::new();
    }
    let joined = match kept.len() {
        1 => kept.into_iter().next().unwrap_or_default(),
        2 => {
            if trimmed.contains(',') {
                format!("{}, and {}", kept[0], kept[1])
            } else {
                format!("{} and {}", kept[0], kept[1])
            }
        }
        _ => {
            let last = kept.pop().unwrap_or_default();
            format!("{}, and {last}", kept.join(", "))
        }
    };
    if prefix.is_empty() {
        joined
    } else {
        format!("{prefix}{joined}")
    }
}

/// Strips trailing/inline footwear clauses from an `outfit_hint` when a footwear signature
/// concept tag is active, preventing contradictory prompts and anti-bleed caption leakage.
#[cfg(test)]
pub fn strip_conflicting_footwear(outfit: &str) -> String {
    strip_conflicting_outfit_categories(outfit, &[ConceptCategory::Footwear])
}

/// Strips conflicting wardrobe/accessory sub-clauses from freeform `prompt_body` or
/// `caption_template` text when active signature concept tags own those categories,
/// without disturbing framing, camera angle, lighting, `{trigger}`, or `{outfit}` tokens.
pub fn strip_conflicting_scene_clauses(
    text: &str,
    categories: &[ConceptCategory],
    visual_descriptions_to_strip: &[&str],
) -> String {
    let mut working = text.trim().to_owned();
    if working.is_empty() {
        return working;
    }

    // 1. Remove any verbatim anti-bleed visual descriptions (used for LoRA captions).
    for &desc in visual_descriptions_to_strip {
        let d = desc.trim().trim_end_matches('.');
        if d.len() < 4 {
            continue;
        }
        let low = working.to_ascii_lowercase();
        let needle = d.to_ascii_lowercase();
        if let Some(pos) = low.find(&needle) {
            let end = pos + needle.len();
            // Also consume an immediately preceding `"wearing "` / `"in "` / `"with "` if present.
            let before = &working[..pos];
            let trimmed_before = before.trim_end();
            let cut_start = ["wearing", "carrying", "holding", "sporting"]
                .iter()
                .find_map(|verb| {
                    let b_low = trimmed_before.to_ascii_lowercase();
                    if b_low.ends_with(verb) {
                        let idx = trimmed_before.len() - verb.len();
                        if idx == 0 || !trimmed_before.as_bytes()[idx - 1].is_ascii_alphanumeric() {
                            return Some(idx);
                        }
                    }
                    None
                })
                .unwrap_or(pos);
            working = format!("{}{}", &working[..cut_start], &working[end..]);
        }
    }

    if categories.is_empty() || !part_conflicts_with_categories(&working, categories) {
        return cleanup_clause_punctuation(&working);
    }

    // Scene/framing words that indicate a comma clause describes camera/environment rather than
    // purely a conflicting garment item.
    const SCENE_ANCHOR_WORDS: &[&str] = &[
        "portrait",
        "close-up",
        "closeup",
        "full-body",
        "waist-up",
        "profile",
        "shot",
        "view",
        "camera",
        "lens",
        "light",
        "lighting",
        "shadow",
        "backdrop",
        "background",
        "street",
        "alley",
        "sidewalk",
        "room",
        "studio",
        "park",
        "window",
        "smile",
        "expression",
        "gaze",
        "posture",
        "stance",
        "stride",
        "walking",
        "standing",
        "seated",
        "sitting",
        "leaning",
        "turned",
        "facing",
        "looking",
        "silhouette",
    ];

    let had_trailing_period = working.ends_with('.');
    let body_no_dot = working.trim_end_matches('.');
    let mut kept_clauses: Vec<String> = Vec::new();
    for raw_clause in body_no_dot.split(',') {
        let clause = raw_clause.trim();
        if clause.is_empty() {
            continue;
        }
        if clause.contains("{trigger}") || clause.contains("{outfit}") {
            kept_clauses.push(clause.to_owned());
            continue;
        }
        if !part_conflicts_with_categories(clause, categories) {
            kept_clauses.push(clause.to_owned());
            continue;
        }
        // If this clause has NO scene/camera words, clean it as an outfit clause directly!
        if !contains_word_term(clause, SCENE_ANCHOR_WORDS) {
            let cleaned = strip_conflicting_outfit_categories(clause, categories);
            if !cleaned.is_empty() {
                kept_clauses.push(cleaned);
            }
            continue;
        }
        // Otherwise it's a mixed scene clause like `"Full-body walking shot in combat boots"` or
        // `"walking down a rainy alley wearing leather boots"` — strip only a trailing wardrobe
        // prepositional phrase if the tail is purely conflicting.
        let mut trimmed_clause = clause.to_owned();
        for prep in [
            " wearing ",
            " paired with ",
            " finished with ",
            " sporting ",
            " dressed in ",
            " in ",
            " with ",
        ] {
            if let Some((head, tail)) = rsplit_ascii_ci_once(&trimmed_clause, prep)
                && !head.trim().is_empty()
                && !contains_word_term(tail, SCENE_ANCHOR_WORDS)
                && part_conflicts_with_categories(tail, categories)
            {
                let cleaned_tail = strip_conflicting_outfit_categories(tail, categories);
                trimmed_clause = if cleaned_tail.is_empty() {
                    head.trim().to_owned()
                } else {
                    format!("{}{prep}{cleaned_tail}", head.trim())
                };
                break;
            }
        }
        if !trimmed_clause.is_empty() {
            kept_clauses.push(trimmed_clause);
        }
    }

    let mut out = kept_clauses.join(", ");
    if had_trailing_period && !out.is_empty() && !out.ends_with('.') {
        out.push('.');
    }
    cleanup_clause_punctuation(&out)
}

/// Cleans stray comma/space punctuation artifacts left after removing optional `{outfit}` or
/// conflicting clauses (e.g. `", , "` -> `", "`, `", ."` -> `"."`).
pub(crate) fn cleanup_clause_punctuation(raw: &str) -> String {
    let mut s = raw.trim().to_owned();
    while s.contains("  ") {
        s = s.replace("  ", " ");
    }
    while s.contains(", ,") {
        s = s.replace(", ,", ",");
    }
    s = s.replace(" ,", ",");
    s = s.replace(", .", ".");
    s = s.replace(",.", ".");
    s = s.replace("..", ".");
    s = s
        .trim_start_matches([',', ' '])
        .trim_end_matches([',', ' '])
        .to_owned();
    s
}

/// Visual domain preset governing prompt phrasing and default consistency scoring behavior.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CharacterDomainPreset {
    #[default]
    Photorealistic,
    Cinematic,
    Stylized3d,
    Anime,
    Custom,
}

impl CharacterDomainPreset {
    pub const ALL: [CharacterDomainPreset; 5] = [
        Self::Photorealistic,
        Self::Cinematic,
        Self::Stylized3d,
        Self::Anime,
        Self::Custom,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Self::Photorealistic => "photorealistic",
            Self::Cinematic => "cinematic",
            Self::Stylized3d => "stylized_3d",
            Self::Anime => "anime",
            Self::Custom => "custom",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Photorealistic => "Photorealistic",
            Self::Cinematic => "Cinematic Film",
            Self::Stylized3d => "3D / Stylized",
            Self::Anime => "Anime / Illustration",
            Self::Custom => "Custom",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Photorealistic => "Photo",
            Self::Cinematic => "Cinema",
            Self::Stylized3d => "3D",
            Self::Anime => "Anime",
            Self::Custom => "Custom",
        }
    }

    pub fn tooltip(self) -> &'static str {
        match self {
            Self::Photorealistic => {
                "Natural candid & editorial photography style with realistic skin texture, optical lenses, and natural lighting."
            }
            Self::Cinematic => {
                "Anamorphic film look with rich practical lighting, shallow depth of field, and atmospheric locations."
            }
            Self::Stylized3d => {
                "Stylized 3D animated film / game character rendering keeping consistent sculpting, proportions, and shading."
            }
            Self::Anime => {
                "2D anime / illustrated character art preserving linework, cel/painterly shading, and character design."
            }
            Self::Custom => {
                "Minimal stylistic suffix so you have full control over each shot prompt."
            }
        }
    }

    pub fn style_suffix(self) -> &'static str {
        match self {
            Self::Photorealistic => {
                "Natural editorial photograph, authentic skin texture, crisp focus, realistic lighting."
            }
            Self::Cinematic => {
                "Cinematic 35mm film still, natural film grain, atmospheric depth of field, motivated practical lighting."
            }
            Self::Stylized3d => {
                "High-detail stylized 3D character render, consistent character design, soft physically based lighting."
            }
            Self::Anime => {
                "Crisp high-detail anime illustration, consistent character design, clean linework and cohesive shading."
            }
            Self::Custom => "",
        }
    }

    pub fn medium_caption_prefix(self) -> &'static str {
        match self {
            Self::Photorealistic => "photograph of",
            Self::Cinematic => "cinematic film still of",
            Self::Stylized3d => "3D render of",
            Self::Anime => "anime illustration of",
            Self::Custom => "image of",
        }
    }
}

/// Stage 2 diverse dataset pack size preset.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CharacterPackSize {
    Compact12,
    #[default]
    Standard20,
    Comprehensive32,
    Custom,
}

impl CharacterPackSize {
    pub const ALL: [CharacterPackSize; 4] = [
        Self::Compact12,
        Self::Standard20,
        Self::Comprehensive32,
        Self::Custom,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Self::Compact12 => "compact_12",
            Self::Standard20 => "standard_20",
            Self::Comprehensive32 => "comprehensive_32",
            Self::Custom => "custom",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Compact12 => "Compact (12)",
            Self::Standard20 => "Standard (20)",
            Self::Comprehensive32 => "Full (32)",
            Self::Custom => "Custom",
        }
    }

    pub fn tooltip(self) -> &'static str {
        match self {
            Self::Compact12 => {
                "Fast 12-shot balanced dataset covering key angles, expressions, lighting, and full-body framing."
            }
            Self::Standard20 => {
                "Recommended 20-shot character LoRA pack with rich angle, framing, wardrobe, lighting, and expression variety."
            }
            Self::Comprehensive32 => {
                "Extensive 32-shot studio pack for maximum pose, lighting, expression, and camera-angle generalization."
            }
            Self::Custom => {
                "Configure any Stage 2 shot count (8–64) with on-the-fly diverse procedural or LLM shot generation, or edit shots manually."
            }
        }
    }
}

/// Which stage of the 2-stage progressive anchor workflow a shot belongs to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CharacterStage {
    Stage1Anchor,
    #[default]
    Stage2Dataset,
}

/// High-level framing / angle category used for coverage balance reporting and angle-aware scoring.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CharacterShotCategory {
    Anchor,
    CloseUp,
    #[default]
    MediumPortrait,
    WaistUp,
    FullBody,
    Profile,
    Lighting,
    Expression,
    Action,
    /// Tightly framed close-up/lower-body shot highlighting a signature concept/accessory
    /// (e.g. knee-down footwear shot, torso jacket detail). Face detection is optional here.
    AccessoryDetail,
}

impl CharacterShotCategory {
    pub fn short_label(self) -> &'static str {
        match self {
            Self::Anchor => "Anchor",
            Self::CloseUp => "Close-Up",
            Self::MediumPortrait => "Portrait",
            Self::WaistUp => "Waist-Up",
            Self::FullBody => "Full-Body",
            Self::Profile => "Profile",
            Self::Lighting => "Lighting",
            Self::Expression => "Expression",
            Self::Action => "Action",
            Self::AccessoryDetail => "Detail",
        }
    }
}

/// Identity consistency verification engine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CharacterScoringEngine {
    /// OpenCV YuNet + SFace face embedding scoring when faces are detected, with optional Vision LLM fallback.
    #[default]
    Auto,
    /// Strictly fast CPU OpenCV YuNet + SFace face embedding scoring (~30 ms/image).
    FaceEmbedding,
    /// Higher-precision InsightFace ArcFace ResNet-50 ONNX (`w600k_r50.onnx` via `onnxruntime`, falls back to SFace if absent).
    ArcFace,
    /// Local Vision LLM visual consistency judge (best for anime, creatures, and stylized non-human characters).
    VisionLlm,
}

impl CharacterScoringEngine {
    pub const ALL: [CharacterScoringEngine; 4] = [
        Self::Auto,
        Self::FaceEmbedding,
        Self::ArcFace,
        Self::VisionLlm,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::FaceEmbedding => "face_embedding",
            Self::ArcFace => "arcface",
            Self::VisionLlm => "vision_llm",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Auto => "Auto (SFace + VLM)",
            Self::FaceEmbedding => "SFace",
            Self::ArcFace => "ArcFace (ONNX)",
            Self::VisionLlm => "Vision LLM",
        }
    }

    pub fn tooltip(self) -> &'static str {
        match self {
            Self::Auto => {
                "Uses fast CPU OpenCV YuNet + SFace face embeddings (~30 ms/image), and falls back to Vision LLM if configured and no human face is detected."
            }
            Self::FaceEmbedding => {
                "Fast CPU-only OpenCV YuNet 5-point alignment + SFace ONNX cosine similarity + yaw/sharpness/dHash metrics."
            }
            Self::ArcFace => {
                "High-precision 512-D InsightFace ArcFace ResNet-50 ONNX (`w600k_r50.onnx`) via onnxruntime on CPU (automatically falls back to SFace if onnxruntime or weights are absent)."
            }
            Self::VisionLlm => {
                "Compares hero and candidate images side-by-side with your local Vision LLM (works for stylized, anime, and non-human characters)."
            }
        }
    }
}

/// Which subset of shots to queue when running a `CharacterDataset` work item.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CharacterRunMode {
    Stage1Anchors,
    Stage2Dataset,
    AllEnabled,
    SingleShot { shot_id: String, reroll_seed: bool },
}

/// Single shot specification inside a `CharacterDatasetConfig`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CharacterShotSpec {
    pub id: String,
    pub stage: CharacterStage,
    pub category: CharacterShotCategory,
    pub label: String,
    pub enabled: bool,
    /// Core scene/pose/framing/lighting/wardrobe instruction (uses `{outfit}` token when wardrobe varies).
    pub prompt_body: String,
    /// Anti-bleed LoRA training caption using `{trigger}` (and optional `{outfit}`) describing only variable attributes.
    pub caption_template: String,
    /// Varied outfit phrase used when `keep_signature_outfit == false`.
    pub outfit_hint: String,
    pub width: u32,
    pub height: u32,
    pub seed: u64,
    /// Target yaw orientation (`"front"`, `"three_quarter_left"`, `"three_quarter_right"`, `"profile_left"`, `"profile_right"`, `"any"`).
    pub expected_yaw: String,
    /// Active secondary concept tag IDs (`CharacterConceptTag::id`) applied to this shot.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub concept_tag_ids: Vec<String>,
}

impl Default for CharacterShotSpec {
    fn default() -> Self {
        Self {
            id: "shot-custom".to_owned(),
            stage: CharacterStage::Stage2Dataset,
            category: CharacterShotCategory::MediumPortrait,
            label: "Custom Shot".to_owned(),
            enabled: true,
            prompt_body: "Medium portrait shot, relaxed natural posture, soft daylight, neutral urban background, {outfit}.".to_owned(),
            caption_template: "{trigger}, medium portrait, relaxed posture, {outfit}, soft daylight, urban background".to_owned(),
            outfit_hint: "wearing a simple dark crewneck sweater".to_owned(),
            width: 896,
            height: 1152,
            seed: 1001,
            expected_yaw: "front".to_owned(),
            concept_tag_ids: Vec::new(),
        }
    }
}

/// One generated candidate image (linked to an `OutputRecord`) and its identity verification metrics.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CharacterCandidateMetrics {
    pub output_id: String,
    pub rel_path: String,
    pub seed: u64,
    /// Normalized identity similarity in `[0.0, 1.0]` from SFace/ArcFace cosine similarity.
    pub identity_score: Option<f32>,
    pub face_detected: bool,
    /// Minimum bounding-box edge (pixels) of the detected primary face.
    pub face_px: u32,
    /// Relative Laplacian focus score inside the face ROI (`0.0..=1.0`).
    pub sharpness: f32,
    /// Detected pose bucket (`"front"`, `"three_quarter_left"`, `"three_quarter_right"`, `"profile_left"`, `"profile_right"`).
    pub yaw_bucket: Option<String>,
    /// Output ID of an earlier near-duplicate candidate if dHash distance was below threshold.
    pub duplicate_of: Option<String>,
    /// Optional Vision LLM consistency rating in `[0.0, 1.0]`.
    pub vision_score: Option<f32>,
    pub vision_note: Option<String>,
    /// Whether this candidate is currently selected for export to `+ LoRA`.
    pub selected: bool,
    /// Whether this Stage 1 candidate is promoted as a multi-reference anchor for Stage 2.
    pub promoted_anchor: bool,
    /// Whether this candidate has already passed small-face detail restoration.
    #[serde(default)]
    pub polished: bool,
    /// Scoring engine that produced the stored metrics (used to skip re-scoring already-scored
    /// candidates during incremental post-run auto-scoring).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scored_engine: Option<CharacterScoringEngine>,
}

impl CharacterCandidateMetrics {
    /// Returns `true` when this candidate has already been evaluated under `engine`.
    pub fn is_scored_for(&self, engine: CharacterScoringEngine) -> bool {
        if self.scored_engine == Some(engine) {
            return true;
        }
        // Backwards compatibility for manifests saved before `scored_engine` existed.
        if self.scored_engine.is_none() {
            return match engine {
                CharacterScoringEngine::VisionLlm => self.vision_score.is_some(),
                CharacterScoringEngine::FaceEmbedding | CharacterScoringEngine::ArcFace => {
                    self.identity_score.is_some()
                }
                CharacterScoringEngine::Auto => self.effective_score().is_some(),
            };
        }
        false
    }

    /// Returns the best available consistency score in `[0.0, 1.0]` (preferring face embedding,
    /// falling back to Vision LLM rating when no human face was detected).
    pub fn effective_score(&self) -> Option<f32> {
        self.identity_score.or(self.vision_score)
    }

    pub fn yaw_short_label(&self) -> Option<&'static str> {
        match self.yaw_bucket.as_deref()? {
            "front" => Some("Front"),
            "three_quarter_left" => Some("3/4 L"),
            "three_quarter_right" => Some("3/4 R"),
            "profile_left" => Some("Prof L"),
            "profile_right" => Some("Prof R"),
            _ => None,
        }
    }
}

/// Dataset coverage & identity health summary displayed in the Character Studio UI.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DatasetCoverageSummary {
    pub stage1_enabled: usize,
    pub stage1_generated: usize,
    pub stage2_enabled: usize,
    pub stage2_generated: usize,
    pub selected_count: usize,
    pub promoted_anchors: usize,
    pub avg_identity_score: Option<f32>,
    pub close_ups: usize,
    pub portraits: usize,
    pub full_body: usize,
    pub profiles: usize,
    pub detail_shots: usize,
    pub yaw_buckets: Vec<String>,
    pub warnings: Vec<String>,
}

/// Full configuration for a `WorkItemKind::CharacterDataset` (`CHAR`) work item.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CharacterDatasetConfig {
    pub character_name: String,
    pub trigger_word: String,
    pub class_token: String,
    pub domain: CharacterDomainPreset,
    pub pack_size: CharacterPackSize,
    /// Target Stage 2 shot count when `pack_size == CharacterPackSize::Custom` (`8..=64`, default `40`).
    #[serde(default = "default_custom_shot_count")]
    pub custom_shot_count: u32,
    /// Keep the exact signature outfit across shots (useful for costumed/fictional characters;
    /// leave off for photorealistic LoRAs so clothing does not bake into the trigger word).
    pub keep_signature_outfit: bool,
    /// Optional Vision LLM extracted immutable identity traits (face, hair, build, style).
    pub identity_summary: String,
    /// Optional Vision LLM extracted removable hero traits (original shirt, original background)
    /// explicitly excluded/changed in Stage 2 prompts.
    pub removable_traits: String,
    /// Secondary LoRA trigger concepts (signature boots, jacket, glasses, props) kept strictly
    /// anti-bleed between generation prompts and LoRA captions.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub concept_tags: Vec<CharacterConceptTag>,
    /// Optional explicit negative prompt override for undistilled CFG models (`None` = use model
    /// profile default; `Some("")` = disable negative prompt).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub negative_prompt_override: Option<String>,
    /// Indicates concept tags were added/edited since the last shot-plan assignment.
    #[serde(default, skip_serializing_if = "is_false")]
    pub plan_needs_rebuild: bool,
    /// Number of random-seed candidates generated per shot (`1..=4`) for Best-of-K curation.
    pub candidates_per_shot: u32,
    /// When true, Stage 1 renders a single 2x2 turnaround grid and auto-splits it into 4 anchors.
    pub use_turnaround_grid_stage1: bool,
    /// Minimum similarity score (`0.15..=0.90`, default `0.42` for SFace) required to auto-select a shot.
    pub min_identity_score: f32,
    /// Automatically score newly completed shots once a character batch finishes.
    pub auto_score_after_run: bool,
    pub scoring_engine: CharacterScoringEngine,
    /// Optional genre/setting theme for 1-click Local LLM Stage 2 shot tailoring (e.g. "1920s noir detective").
    pub theme_hint: String,
    /// Legacy unused toggle kept for backwards-compatible deserialization of older manifests.
    #[serde(default, skip_serializing)]
    pub polish_small_faces: bool,
    /// Enable Diffusers IP-Adapter FaceID/Reference conditioning when using SDXL or non-Kontext FLUX.1 T2I.
    pub use_ip_adapter: bool,
    /// IP-Adapter conditioning strength (`0.1..=1.2`, default `0.65`) for SDXL / FLUX.1 T2I.
    pub ip_adapter_scale: f32,
    /// Virtual folder ID inside `Outputs` where this character's generated dataset images are filed.
    pub output_folder_id: Option<String>,
    /// Linked `WorkItemKind::LoraTrain` work item ID created/updated by the 1-click LoRA handoff.
    pub linked_lora_work_item_id: Option<String>,
    /// Optional `WorkItemKind::Story` work item ID that synthesized this character dataset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_story_work_item_id: Option<String>,
    /// Editable ordered Stage 1 + Stage 2 shot list.
    pub shots: Vec<CharacterShotSpec>,
    /// Generated candidates indexed by `CharacterShotSpec::id`.
    pub candidates: BTreeMap<String, Vec<CharacterCandidateMetrics>>,
    /// Shot IDs whose selection (`Kept`/`Skip`, candidate pick, or anchor promotion) was explicitly
    /// curated by the user and must never be overwritten by automatic Best-of-K scoring.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub manually_curated_shots: BTreeSet<String>,
}

impl Default for CharacterDatasetConfig {
    fn default() -> Self {
        Self::new_with_presets(
            "Character 1",
            CharacterDomainPreset::Photorealistic,
            CharacterPackSize::Standard20,
        )
    }
}

impl CharacterDatasetConfig {
    pub fn new_with_presets(
        character_name: impl Into<String>,
        domain: CharacterDomainPreset,
        pack_size: CharacterPackSize,
    ) -> Self {
        let character_name = character_name.into();
        let keep_signature_outfit = matches!(
            domain,
            CharacterDomainPreset::Stylized3d | CharacterDomainPreset::Anime
        );
        let shots = build_default_shots(domain, pack_size, keep_signature_outfit);
        Self {
            character_name,
            trigger_word: "ohwx".to_owned(),
            class_token: "person".to_owned(),
            domain,
            pack_size,
            custom_shot_count: DEFAULT_CUSTOM_STAGE2_SHOTS,
            keep_signature_outfit,
            identity_summary: String::new(),
            removable_traits: String::new(),
            concept_tags: Vec::new(),
            negative_prompt_override: None,
            plan_needs_rebuild: false,
            candidates_per_shot: 1,
            use_turnaround_grid_stage1: false,
            min_identity_score: 0.42,
            auto_score_after_run: true,
            scoring_engine: CharacterScoringEngine::Auto,
            theme_hint: String::new(),
            polish_small_faces: false,
            use_ip_adapter: true,
            ip_adapter_scale: 0.65,
            output_folder_id: None,
            linked_lora_work_item_id: None,
            source_story_work_item_id: None,
            shots,
            candidates: BTreeMap::new(),
            manually_curated_shots: BTreeSet::new(),
        }
    }

    pub fn is_default(&self) -> bool {
        static DEFAULT: std::sync::LazyLock<CharacterDatasetConfig> =
            std::sync::LazyLock::new(CharacterDatasetConfig::default);
        *self == *DEFAULT
    }

    /// Combines `trigger_word` and `class_token` into the canonical trigger phrase (e.g. `"mira9k woman"`).
    pub fn effective_trigger_phrase(&self) -> String {
        let tw = self.trigger_word.trim();
        let ct = self.class_token.trim();
        match (tw.is_empty(), ct.is_empty()) {
            (true, true) => String::new(),
            (false, true) => tw.to_owned(),
            (true, false) => ct.to_owned(),
            (false, false) => {
                if tw.split_whitespace().any(|w| w.eq_ignore_ascii_case(ct)) {
                    tw.to_owned()
                } else {
                    format!("{tw} {ct}")
                }
            }
        }
    }

    /// Rebuilds the Stage 1 + Stage 2 preset shot list while preserving any existing shot
    /// customizations (enabled toggle, prompts/captions, seeds), candidates, and curation locks
    /// for shot IDs shared with the target preset.
    pub fn apply_pack_preset(&mut self, pack_size: CharacterPackSize) {
        if self.pack_size == pack_size {
            return;
        }
        self.pack_size = pack_size;
        if pack_size == CharacterPackSize::Custom {
            return;
        }
        let existing_by_id: BTreeMap<String, CharacterShotSpec> = self
            .shots
            .iter()
            .map(|s| (s.id.clone(), s.clone()))
            .collect();
        let mut rebuilt = build_default_shots(self.domain, pack_size, self.keep_signature_outfit);
        for shot in &mut rebuilt {
            if let Some(prev) = existing_by_id.get(&shot.id) {
                *shot = prev.clone();
            }
        }
        let valid_ids: BTreeSet<String> = rebuilt.iter().map(|s| s.id.clone()).collect();
        self.shots = rebuilt;
        self.candidates.retain(|id, _| valid_ids.contains(id));
        self.manually_curated_shots
            .retain(|id| valid_ids.contains(id));
        if !self.concept_tags.is_empty() {
            self.assign_concept_tags_to_shots();
        }
    }

    /// Rebuilds the Stage 1 + Stage 2 shot list to `count` Stage 2 shots (`8..=64`) using the
    /// curated 1..=32 presets plus deterministic diverse procedural slots for `33..=64`.
    /// Non-destructive: preserves existing Stage 1 anchors, edits for shared shot IDs,
    /// generated candidates, and manual curation locks, and redistributes `concept_tags`.
    pub fn rebuild_stage2_for_count(&mut self, count: usize) {
        let clamped = count.clamp(
            super::character_presets::MIN_STAGE2_SHOT_COUNT_OVERRIDE,
            super::character_presets::MAX_STAGE2_SHOT_COUNT_OVERRIDE,
        );
        self.pack_size = CharacterPackSize::Custom;
        self.custom_shot_count = clamped as u32;
        let existing_by_id: BTreeMap<String, CharacterShotSpec> = self
            .shots
            .iter()
            .map(|s| (s.id.clone(), s.clone()))
            .collect();
        let mut rebuilt =
            build_default_shots_with_count(self.domain, clamped, self.keep_signature_outfit);
        for shot in &mut rebuilt {
            if let Some(prev) = existing_by_id.get(&shot.id) {
                *shot = prev.clone();
            }
        }
        let valid_ids: BTreeSet<String> = rebuilt.iter().map(|s| s.id.clone()).collect();
        self.shots = rebuilt;
        self.candidates.retain(|id, _| valid_ids.contains(id));
        self.manually_curated_shots
            .retain(|id| valid_ids.contains(id));
        if !self.concept_tags.is_empty() {
            self.assign_concept_tags_to_shots();
        }
    }

    /// Returns the number of Stage 2 shots currently in `self.shots`.
    pub fn stage2_shot_count(&self) -> usize {
        self.shots
            .iter()
            .filter(|s| s.stage == CharacterStage::Stage2Dataset)
            .count()
    }

    /// Returns the effective negative prompt for `(adapter, model_id)` honoring user overrides
    /// while auto-supplying model/domain defaults on undistilled CFG checkpoints.
    pub fn effective_negative_prompt(&self, adapter: ModelAdapter, model_id: &str) -> String {
        let profile = CharacterModelProfile::resolve(adapter, model_id, self.domain);
        if !profile.supports_negative {
            return String::new();
        }
        match self.negative_prompt_override.as_deref() {
            Some(ov) => ov.trim().to_owned(),
            None => profile.default_negative_prompt.to_owned(),
        }
    }

    /// Appends a new secondary LoRA concept tag with a unique ID and a disjoint rare trigger token
    /// (avoiding subword overlap with the main character `trigger_word`).
    pub fn add_concept_tag(&mut self) -> String {
        let used: BTreeSet<&str> = self.concept_tags.iter().map(|t| t.id.as_str()).collect();
        let next_num = (1usize..)
            .find(|n| !used.contains(format!("tag-{n}").as_str()))
            .unwrap_or(self.concept_tags.len() + 1);
        let id = format!("tag-{next_num}");
        let main_tok = self
            .trigger_word
            .split_whitespace()
            .next()
            .unwrap_or("")
            .to_ascii_lowercase();
        let used_tokens: BTreeSet<String> = self
            .concept_tags
            .iter()
            .map(|t| t.trigger_token.trim().to_ascii_lowercase())
            .collect();
        const RARE_POOL: &[&str] = &[
            "zqv9k", "vxk7r", "qzm4n", "kxp8w", "jtr6m", "bvn3q", "wcx5k", "hzm2p",
        ];
        let token = RARE_POOL
            .iter()
            .map(|s| (*s).to_owned())
            .find(|cand| *cand != main_tok && !used_tokens.contains(cand))
            .unwrap_or_else(|| format!("zqv{next_num}k"));
        self.concept_tags.push(CharacterConceptTag {
            id: id.clone(),
            trigger_token: token.clone(),
            label: format!("Signature Item {next_num}"),
            visual_description: String::new(),
            caption_phrase: format!("wearing {token}"),
            scope: ConceptVisibilityScope::FullBody,
            target_coverage: 0.75,
            anchor_in_stage1: true,
            reference_input: None,
            include_ref_in_lora: true,
        });
        self.plan_needs_rebuild = true;
        id
    }

    /// Removes a concept tag and strips its ID from all shots.
    pub fn remove_concept_tag(&mut self, tag_id: &str) {
        self.concept_tags.retain(|t| t.id != tag_id);
        for shot in &mut self.shots {
            shot.concept_tag_ids.retain(|id| id != tag_id);
        }
        if self.concept_tags.is_empty() {
            self.plan_needs_rebuild = false;
        }
    }

    /// Toggles `tag_id` on a single shot card without rebuilding the entire shot list.
    pub fn toggle_shot_concept_tag(&mut self, shot_id: &str, tag_id: &str) {
        if let Some(shot) = self.shots.iter_mut().find(|s| s.id == shot_id) {
            if let Some(pos) = shot.concept_tag_ids.iter().position(|id| id == tag_id) {
                shot.concept_tag_ids.remove(pos);
            } else if self.concept_tags.iter().any(|t| t.id == tag_id) {
                shot.concept_tag_ids.push(tag_id.to_owned());
            }
        }
    }

    /// Ensures all canonical Stage 1 anchors (including full-body left/right side profiles) exist
    /// without overwriting or deleting existing Stage 1 anchors, Stage 2 shots, or candidates.
    pub fn ensure_all_stage1_anchors(&mut self) -> usize {
        let existing_ids: BTreeSet<String> = self.shots.iter().map(|s| s.id.clone()).collect();
        let missing: Vec<CharacterShotSpec> =
            build_default_shots(self.domain, self.pack_size, self.keep_signature_outfit)
                .into_iter()
                .filter(|s| {
                    s.stage == CharacterStage::Stage1Anchor && !existing_ids.contains(&s.id)
                })
                .collect();
        let added = missing.len();
        if added > 0 {
            let insert_pos = self
                .shots
                .iter()
                .rposition(|s| s.stage == CharacterStage::Stage1Anchor)
                .map(|i| i + 1)
                .unwrap_or(0);
            for (offset, shot) in missing.into_iter().enumerate() {
                self.shots.insert(insert_pos + offset, shot);
            }
        }
        added
    }

    /// Deterministically assigns all configured `concept_tags` across eligible Stage 1 anchors
    /// (when `anchor_in_stage1` is enabled) and Stage 2 shots honoring each tag's `scope` and
    /// `target_coverage`, leaving remaining eligible shots as untagged contrast shots.
    /// Non-destructive: preserves all existing candidates, prompts, captions, and curation locks.
    pub fn assign_concept_tags_to_shots(&mut self) {
        self.ensure_all_stage1_anchors();
        let valid_tag_ids: BTreeSet<String> =
            self.concept_tags.iter().map(|t| t.id.clone()).collect();
        for shot in &mut self.shots {
            shot.concept_tag_ids.retain(|id| valid_tag_ids.contains(id));
        }

        let tags = self.concept_tags.clone();
        for tag in &tags {
            // Stage 1 anchors: assign to all eligible anchors if `anchor_in_stage1` is ON.
            for shot in &mut self.shots {
                if shot.stage != CharacterStage::Stage1Anchor {
                    continue;
                }
                let should_have = tag.anchor_in_stage1 && tag.scope.matches_shot(shot);
                let has = shot.concept_tag_ids.iter().any(|id| id == &tag.id);
                if should_have && !has {
                    shot.concept_tag_ids.push(tag.id.clone());
                } else if !should_have && has {
                    shot.concept_tag_ids.retain(|id| id != &tag.id);
                }
            }

            // Stage 2 shots: select `want` evenly-spaced eligible shots for angle diversity and
            // keep the remainder untagged as anti-bleed contrast shots.
            let eligible_indices: Vec<usize> = self
                .shots
                .iter()
                .enumerate()
                .filter(|(_, s)| {
                    s.stage == CharacterStage::Stage2Dataset
                        && s.enabled
                        && tag.scope.matches_shot(s)
                })
                .map(|(i, _)| i)
                .collect();

            // Clear old Stage 2 assignments for this tag on non-detail shots before re-distributing cleanly
            // (preserve explicit ownership on dedicated `AccessoryDetail` shots).
            for shot in &mut self.shots {
                if shot.stage == CharacterStage::Stage2Dataset
                    && shot.category != CharacterShotCategory::AccessoryDetail
                {
                    shot.concept_tag_ids.retain(|id| id != &tag.id);
                }
            }

            let total = eligible_indices.len();
            if total == 0 {
                continue;
            }
            let cov = tag.target_coverage.clamp(0.0, 1.0);
            if cov <= 0.0 {
                continue;
            }
            let want = ((total as f32 * cov).round() as usize).clamp(1, total);
            // Distribute evenly across eligible indices (maximizes yaw/angle spread).
            let mut chosen: BTreeSet<usize> = BTreeSet::new();
            if want == total {
                chosen.extend(eligible_indices.iter().copied());
            } else {
                for k in 0..want {
                    let pos = (k * total) / want;
                    if let Some(&shot_idx) = eligible_indices.get(pos) {
                        chosen.insert(shot_idx);
                    }
                }
                // Fill any rounding shortage from remaining indices.
                for &shot_idx in &eligible_indices {
                    if chosen.len() >= want {
                        break;
                    }
                    chosen.insert(shot_idx);
                }
            }
            for shot_idx in chosen {
                if let Some(shot) = self.shots.get_mut(shot_idx) {
                    shot.concept_tag_ids.push(tag.id.clone());
                }
            }
        }
        self.plan_needs_rebuild = false;
    }

    /// Returns `(stage1_tagged, stage2_tagged, stage2_contrast)` counts for `tag_id`.
    #[cfg(test)]
    pub fn concept_tag_coverage(&self, tag_id: &str) -> (usize, usize, usize) {
        let (s1, s2_main, s2_detail, _has_ref, s2_contrast) = self.concept_tag_readiness(tag_id);
        (s1, s2_main + s2_detail, s2_contrast)
    }

    /// Detailed training readiness breakdown for `tag_id`:
    /// `(stage1_tagged, stage2_regular_tagged, stage2_detail_tagged, has_ref_in_lora, stage2_contrast)`.
    pub fn concept_tag_readiness(&self, tag_id: &str) -> (usize, usize, usize, bool, usize) {
        let Some(tag) = self.concept_tags.iter().find(|t| t.id == tag_id) else {
            return (0, 0, 0, false, 0);
        };
        let mut s1_tagged = 0usize;
        let mut s2_main_tagged = 0usize;
        let mut s2_detail_tagged = 0usize;
        let mut s2_contrast = 0usize;
        for shot in &self.shots {
            if !shot.enabled {
                continue;
            }
            let has = shot.concept_tag_ids.iter().any(|id| id == tag_id);
            match shot.stage {
                CharacterStage::Stage1Anchor => {
                    if has {
                        s1_tagged += 1;
                    }
                }
                CharacterStage::Stage2Dataset => {
                    if has {
                        if shot.category == CharacterShotCategory::AccessoryDetail {
                            s2_detail_tagged += 1;
                        } else {
                            s2_main_tagged += 1;
                        }
                    } else if tag.scope.matches_shot(shot) {
                        s2_contrast += 1;
                    }
                }
            }
        }
        let has_ref_in_lora = tag.reference_input.is_some() && tag.include_ref_in_lora;
        (
            s1_tagged,
            s2_main_tagged,
            s2_detail_tagged,
            has_ref_in_lora,
            s2_contrast,
        )
    }

    /// Collects deduplicated secondary concept trigger tokens for `.safetensors` metadata,
    /// anti-bleed standalone product captions, and Prompt Expansion.
    pub fn effective_secondary_triggers(&self) -> Vec<String> {
        let mut out = Vec::new();
        for tag in &self.concept_tags {
            let tok = tag.trigger_token.trim();
            let chosen = if !tok.is_empty() {
                tok.to_owned()
            } else {
                tag.effective_caption_phrase()
            };
            if !chosen.is_empty() && !out.iter().any(|e: &String| e.eq_ignore_ascii_case(&chosen)) {
                out.push(chosen);
            }
        }
        out
    }

    /// Returns active `CharacterConceptTag` references assigned to `shot`.
    pub fn active_tags_for_shot<'a>(
        &'a self,
        shot: &CharacterShotSpec,
    ) -> Vec<&'a CharacterConceptTag> {
        shot.concept_tag_ids
            .iter()
            .filter_map(|id| self.concept_tags.iter().find(|t| t.id == *id))
            .collect()
    }

    /// Updates the domain preset and adjusts `keep_signature_outfit` only when switching between
    /// stylized/anime and photographic/cinematic families.
    pub fn apply_domain_preset(&mut self, domain: CharacterDomainPreset) {
        if self.domain == domain {
            return;
        }
        let was_stylized = matches!(
            self.domain,
            CharacterDomainPreset::Stylized3d | CharacterDomainPreset::Anime
        );
        let was_photo = matches!(
            self.domain,
            CharacterDomainPreset::Photorealistic | CharacterDomainPreset::Cinematic
        );
        self.domain = domain;
        if matches!(
            domain,
            CharacterDomainPreset::Stylized3d | CharacterDomainPreset::Anime
        ) && !was_stylized
        {
            self.keep_signature_outfit = true;
        } else if matches!(
            domain,
            CharacterDomainPreset::Photorealistic | CharacterDomainPreset::Cinematic
        ) && !was_photo
        {
            self.keep_signature_outfit = false;
        }
    }

    pub fn sanitize(&mut self) {
        self.custom_shot_count = self.custom_shot_count.clamp(
            super::character_presets::MIN_STAGE2_SHOT_COUNT_OVERRIDE as u32,
            super::character_presets::MAX_STAGE2_SHOT_COUNT_OVERRIDE as u32,
        );
        self.candidates_per_shot = self
            .candidates_per_shot
            .clamp(1, super::character_presets::MAX_CANDIDATES_PER_SHOT);
        if !self.min_identity_score.is_finite() {
            self.min_identity_score = 0.42;
        } else {
            self.min_identity_score = self.min_identity_score.clamp(0.0, 1.0);
        }
        if !self.ip_adapter_scale.is_finite() {
            self.ip_adapter_scale = 0.65;
        } else {
            self.ip_adapter_scale = self.ip_adapter_scale.clamp(0.0, 2.0);
        }
        let mut reserved: BTreeSet<String> = self
            .shots
            .iter()
            .map(|s| s.id.trim().to_owned())
            .filter(|id| !id.is_empty())
            .collect();
        let mut seen: BTreeSet<String> = BTreeSet::new();
        for shot in &mut self.shots {
            shot.width = ((shot.width.clamp(256, 4096) + 8) / 16) * 16;
            shot.height = ((shot.height.clamp(256, 4096) + 8) / 16) * 16;
            let trimmed = shot.id.trim().to_owned();
            if trimmed.is_empty() || !seen.insert(trimmed.clone()) {
                let unique = if trimmed.is_empty() || trimmed.starts_with("s2-custom-") {
                    let prefix = if shot.stage == CharacterStage::Stage1Anchor
                        && !trimmed.starts_with("s2-custom-")
                    {
                        "s1-custom"
                    } else {
                        "s2-custom"
                    };
                    (1usize..)
                        .map(|n| format!("{prefix}-{n}"))
                        .find(|cand| !seen.contains(cand) && !reserved.contains(cand))
                        .unwrap_or_else(|| format!("{prefix}-{}", seen.len() + 1))
                } else {
                    (2usize..)
                        .map(|n| format!("{trimmed}-{n}"))
                        .find(|cand| !seen.contains(cand) && !reserved.contains(cand))
                        .unwrap_or_else(|| format!("{trimmed}-{}", seen.len() + 1))
                };
                seen.insert(unique.clone());
                reserved.insert(unique.clone());
                shot.id = unique;
            } else if shot.id != trimmed {
                shot.id = trimmed;
            }
        }
        // Sanitize concept tags, guarantee unique IDs, and prune dangling shot tag refs.
        let mut seen_tags: BTreeSet<String> = BTreeSet::new();
        for (idx, tag) in self.concept_tags.iter_mut().enumerate() {
            tag.sanitize();
            let tid = tag.id.trim().to_owned();
            if tid.is_empty() || !seen_tags.insert(tid.clone()) {
                let unique = (1usize..)
                    .map(|n| format!("tag-{n}"))
                    .find(|cand| !seen_tags.contains(cand))
                    .unwrap_or_else(|| format!("tag-{}", idx + 1));
                seen_tags.insert(unique.clone());
                tag.id = unique;
            } else {
                tag.id = tid;
            }
        }
        for shot in &mut self.shots {
            shot.concept_tag_ids.retain(|id| seen_tags.contains(id));
        }
    }
}

mod curation;
mod prompts;
