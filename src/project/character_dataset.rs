//! Character Consistency & LoRA Dataset Studio configuration (`WorkItemKind::CharacterDataset`).
//!
//! Bootstraps a diverse, identity-consistent 12–32 image LoRA training dataset from a single
//! hero character image via 2-stage progressive anchor generation, automated identity/yaw scoring,
//! and 1-click handoff into `WorkItemKind::LoraTrain`.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

use super::character_presets::{
    DEFAULT_CUSTOM_STAGE2_SHOTS, MAX_STAGE2_SHOT_COUNT, MIN_STAGE2_SHOT_COUNT, build_default_shots,
    build_default_shots_with_count,
};
use super::{ModelAdapter, WorkInput};

fn is_false(v: &bool) -> bool {
    !*v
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
        }
    }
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

    pub fn is_footwear_like(&self) -> bool {
        if self.scope == ConceptVisibilityScope::FullBody {
            return true;
        }
        let combined = format!(
            "{} {} {}",
            self.trigger_token, self.label, self.visual_description
        )
        .to_ascii_lowercase();
        [
            "boot", "shoe", "sneaker", "loafer", "heel", "sandal", "footwear",
        ]
        .iter()
        .any(|kw| combined.contains(kw))
    }

    pub fn sanitize(&mut self) {
        self.trigger_token = self.trigger_token.trim().to_owned();
        self.label = self.label.trim().to_owned();
        self.visual_description = self.visual_description.trim().to_owned();
        self.caption_phrase = self.caption_phrase.trim().to_owned();
        if !self.target_coverage.is_finite() {
            self.target_coverage = 0.75;
        } else {
            self.target_coverage = self.target_coverage.clamp(0.25, 1.0);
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

/// Strips trailing footwear clauses from an `outfit_hint` when a footwear/full-body signature
/// concept tag is active, preventing contradictory prompts and anti-bleed caption leakage.
pub fn strip_conflicting_footwear(outfit: &str) -> String {
    let trimmed = outfit.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    const FOOTWEAR_KEYWORDS: &[&str] = &[
        "sneaker", "boot", "shoe", "loafer", "heel", "sandal", "footwear", "trainer",
    ];
    let has_footwear = |part: &str| {
        let low = part.to_ascii_lowercase();
        FOOTWEAR_KEYWORDS.iter().any(|kw| low.contains(kw))
    };
    if !has_footwear(trimmed) {
        return trimmed.to_owned();
    }

    // Handle comma-separated clauses first ("wearing a jacket, dark jeans, and work boots").
    if trimmed.contains(',') {
        let parts: Vec<&str> = trimmed.split(',').collect();
        let mut kept: Vec<String> = Vec::new();
        for raw in parts {
            let p = raw.trim();
            if p.is_empty() {
                continue;
            }
            let stripped_and = p
                .strip_prefix("and ")
                .or_else(|| p.strip_prefix("with "))
                .unwrap_or(p)
                .trim();
            if has_footwear(stripped_and) {
                continue;
            }
            kept.push(p.to_owned());
        }
        if !kept.is_empty() {
            if kept.len() == 1 {
                return kept.into_iter().next().unwrap_or_default();
            }
            let last = kept.pop().unwrap_or_default();
            let last_clean = last.strip_prefix("and ").unwrap_or(&last).trim();
            return format!("{}, and {last_clean}", kept.join(", "));
        }
    }

    // Handle non-comma " and <footwear>" suffix ("wearing a tan trench coat over black trousers and leather boots").
    if let Some(idx) = trimmed.to_ascii_lowercase().rfind(" and ") {
        let tail = &trimmed[idx + 5..];
        if has_footwear(tail) {
            return trimmed[..idx].trim_end_matches(',').trim().to_owned();
        }
    }
    trimmed.to_owned()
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
        let clamped = count.clamp(MIN_STAGE2_SHOT_COUNT, MAX_STAGE2_SHOT_COUNT);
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

    /// Appends a new secondary LoRA concept tag with a unique ID and suggested `<trigger>_item` token.
    pub fn add_concept_tag(&mut self) -> String {
        let used: BTreeSet<&str> = self.concept_tags.iter().map(|t| t.id.as_str()).collect();
        let next_num = (1usize..)
            .find(|n| !used.contains(format!("tag-{n}").as_str()))
            .unwrap_or(self.concept_tags.len() + 1);
        let id = format!("tag-{next_num}");
        let base_tok = self
            .trigger_word
            .split_whitespace()
            .next()
            .filter(|s| !s.is_empty())
            .unwrap_or("ohwx")
            .to_ascii_lowercase();
        let token = format!("{base_tok}_item{next_num}");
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
        self.plan_needs_rebuild = !self.concept_tags.is_empty();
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

            // Clear old Stage 2 assignments for this tag before re-distributing cleanly.
            for shot in &mut self.shots {
                if shot.stage == CharacterStage::Stage2Dataset {
                    shot.concept_tag_ids.retain(|id| id != &tag.id);
                }
            }

            let total = eligible_indices.len();
            if total == 0 {
                continue;
            }
            let want = ((total as f32 * tag.target_coverage.clamp(0.25, 1.0)).round() as usize)
                .clamp(1, total);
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
    pub fn concept_tag_coverage(&self, tag_id: &str) -> (usize, usize, usize) {
        let Some(tag) = self.concept_tags.iter().find(|t| t.id == tag_id) else {
            return (0, 0, 0);
        };
        let mut s1_tagged = 0usize;
        let mut s2_tagged = 0usize;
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
                        s2_tagged += 1;
                    } else if tag.scope.matches_shot(shot) {
                        s2_contrast += 1;
                    }
                }
            }
        }
        (s1_tagged, s2_tagged, s2_contrast)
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
        self.custom_shot_count = self
            .custom_shot_count
            .clamp(MIN_STAGE2_SHOT_COUNT as u32, MAX_STAGE2_SHOT_COUNT as u32);
        self.candidates_per_shot = self.candidates_per_shot.clamp(1, 4);
        if !self.min_identity_score.is_finite() {
            self.min_identity_score = 0.42;
        } else {
            self.min_identity_score = self.min_identity_score.clamp(0.15, 0.90);
        }
        if !self.ip_adapter_scale.is_finite() {
            self.ip_adapter_scale = 0.65;
        } else {
            self.ip_adapter_scale = self.ip_adapter_scale.clamp(0.10, 1.20);
        }
        let mut reserved: BTreeSet<String> = self
            .shots
            .iter()
            .map(|s| s.id.trim().to_owned())
            .filter(|id| !id.is_empty())
            .collect();
        let mut seen: BTreeSet<String> = BTreeSet::new();
        for shot in &mut self.shots {
            shot.width = ((shot.width.clamp(512, 1536) + 8) / 16) * 16;
            shot.height = ((shot.height.clamp(512, 1536) + 8) / 16) * 16;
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

        for (shot_id, list) in &mut self.candidates {
            if list.is_empty() {
                continue;
            }
            if self.manually_curated_shots.contains(shot_id)
                || list.iter().any(|c| c.promoted_anchor)
            {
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
