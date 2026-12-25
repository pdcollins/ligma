//! Character Consistency & LoRA Dataset Studio configuration (`WorkItemKind::CharacterDataset`).
//!
//! Bootstraps a diverse, identity-consistent 12–32 image LoRA training dataset from a single
//! hero character image via 2-stage progressive anchor generation, automated identity/yaw scoring,
//! and 1-click handoff into `WorkItemKind::LoraTrain`.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

use super::ModelAdapter;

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
            Self::Custom => "Keep your custom edited shot list without regenerating presets.",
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
}

impl CharacterCandidateMetrics {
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
    /// Keep the exact signature outfit across shots (useful for costumed/fictional characters;
    /// leave off for photorealistic LoRAs so clothing does not bake into the trigger word).
    pub keep_signature_outfit: bool,
    /// Optional Vision LLM extracted immutable identity traits (face, hair, build, style).
    pub identity_summary: String,
    /// Optional Vision LLM extracted removable hero traits (original shirt, original background)
    /// explicitly excluded/changed in Stage 2 prompts.
    pub removable_traits: String,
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
    /// Optional small-face (<140 px) CodeFormer/GFPGAN polish on wide & full-body shots.
    pub polish_small_faces: bool,
    /// Enable Diffusers IP-Adapter FaceID/Reference conditioning when using SDXL or non-Kontext FLUX.1 T2I.
    pub use_ip_adapter: bool,
    /// IP-Adapter conditioning strength (`0.1..=1.2`, default `0.65`) for SDXL / FLUX.1 T2I.
    pub ip_adapter_scale: f32,
    /// Virtual folder ID inside `Outputs` where this character's generated dataset images are filed.
    pub output_folder_id: Option<String>,
    /// Linked `WorkItemKind::LoraTrain` work item ID created/updated by the 1-click LoRA handoff.
    pub linked_lora_work_item_id: Option<String>,
    /// Editable ordered Stage 1 + Stage 2 shot list.
    pub shots: Vec<CharacterShotSpec>,
    /// Generated candidates indexed by `CharacterShotSpec::id`.
    pub candidates: BTreeMap<String, Vec<CharacterCandidateMetrics>>,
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
            keep_signature_outfit,
            identity_summary: String::new(),
            removable_traits: String::new(),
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
            shots,
            candidates: BTreeMap::new(),
        }
    }

    pub fn is_default(&self) -> bool {
        *self == Self::default()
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
                if tw.to_ascii_lowercase().contains(&ct.to_ascii_lowercase()) {
                    tw.to_owned()
                } else {
                    format!("{tw} {ct}")
                }
            }
        }
    }

    /// Rebuilds the Stage 1 + Stage 2 preset shot list while preserving any existing candidates
    /// whose shot IDs still exist in the rebuilt list.
    pub fn apply_pack_preset(&mut self, pack_size: CharacterPackSize) {
        self.pack_size = pack_size;
        if pack_size == CharacterPackSize::Custom {
            return;
        }
        let rebuilt = build_default_shots(self.domain, pack_size, self.keep_signature_outfit);
        let valid_ids: BTreeSet<String> = rebuilt.iter().map(|s| s.id.clone()).collect();
        self.shots = rebuilt;
        self.candidates.retain(|id, _| valid_ids.contains(id));
    }

    /// Updates the domain preset and adjusts default `keep_signature_outfit` if unchanged.
    pub fn apply_domain_preset(&mut self, domain: CharacterDomainPreset) {
        self.domain = domain;
        if matches!(
            domain,
            CharacterDomainPreset::Stylized3d | CharacterDomainPreset::Anime
        ) {
            self.keep_signature_outfit = true;
        } else if matches!(
            domain,
            CharacterDomainPreset::Photorealistic | CharacterDomainPreset::Cinematic
        ) {
            self.keep_signature_outfit = false;
        }
    }

    pub fn sanitize(&mut self) {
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
        for shot in &mut self.shots {
            shot.width = ((shot.width.clamp(512, 1536) + 8) / 16) * 16;
            shot.height = ((shot.height.clamp(512, 1536) + 8) / 16) * 16;
        }
    }

    /// Returns angle-adjusted identity acceptance threshold (side profiles naturally drop ~0.10
    /// on 2D face embedding models compared to frontal views).
    pub fn effective_threshold_for_shot(&self, shot: &CharacterShotSpec) -> f32 {
        let is_profile = shot.category == CharacterShotCategory::Profile
            || shot.expected_yaw.starts_with("profile");
        if is_profile {
            (self.min_identity_score - 0.10).clamp(0.20, 0.85)
        } else if shot.category == CharacterShotCategory::FullBody {
            (self.min_identity_score - 0.05).clamp(0.20, 0.85)
        } else {
            self.min_identity_score
        }
    }

    /// Resolves the outfit clause for `shot` honoring `keep_signature_outfit`.
    pub fn effective_outfit_phrase(&self, shot: &CharacterShotSpec) -> String {
        if self.keep_signature_outfit {
            "wearing the exact same signature outfit from the reference".to_owned()
        } else if !shot.outfit_hint.trim().is_empty() {
            shot.outfit_hint.trim().to_owned()
        } else {
            "wearing simple everyday clothing".to_owned()
        }
    }

    /// Composes an adapter-aware generation prompt for `shot` given `anchor_count` total
    /// reference images (`1` = Hero only, `2+` = Hero + promoted Stage 1 anchors).
    pub fn compose_shot_prompt(
        &self,
        adapter: ModelAdapter,
        model_id: &str,
        shot: &CharacterShotSpec,
        anchor_count: usize,
    ) -> String {
        let lower = model_id.to_ascii_lowercase();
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

        if !self.keep_signature_outfit
            && shot.stage == CharacterStage::Stage2Dataset
            && !self.removable_traits.trim().is_empty()
        {
            parts.push(format!(
                "Replace the original reference's {}.",
                self.removable_traits.trim().trim_end_matches('.')
            ));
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
        let mut parts = vec![
            anchor_lead.to_owned(),
            format!(
                "A clean 2x2 photographic character reference grid on a uniform neutral light-gray studio seamless backdrop, even softbox lighting, four equal square panels separated only by razor-thin borders with zero text or labels: top-left is a straight-on front close-up portrait with neutral expression; top-right is a 3/4 left portrait; bottom-left is a clean left side profile portrait; bottom-right is a full-body neutral standing view {outfit}."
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
    /// `<trigger_word> <class_token>` while describing variable scene, framing, pose, lighting,
    /// and outfit traits.
    pub fn build_anti_bleed_caption(&self, shot: &CharacterShotSpec) -> String {
        let phrase = self.effective_trigger_phrase();
        let trigger = if phrase.is_empty() {
            "the character".to_owned()
        } else {
            phrase
        };
        let outfit = if self.keep_signature_outfit {
            "in signature attire".to_owned()
        } else if !shot.outfit_hint.trim().is_empty() {
            shot.outfit_hint.trim().to_owned()
        } else {
            "in casual attire".to_owned()
        };
        let raw = shot
            .caption_template
            .replace("{trigger}", &trigger)
            .replace("{outfit}", &outfit);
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
    }

    /// Records a newly generated candidate output for `shot_id` (marking it selected by default
    /// if no candidate is currently selected for that shot).
    pub fn record_candidate(
        &mut self,
        shot_id: &str,
        output_id: String,
        rel_path: String,
        seed: u64,
    ) {
        let list = self.candidates.entry(shot_id.to_owned()).or_default();
        if list.iter().any(|c| c.output_id == output_id) {
            return;
        }
        let has_selected = list.iter().any(|c| c.selected);
        list.push(CharacterCandidateMetrics {
            output_id,
            rel_path,
            seed,
            selected: !has_selected,
            ..CharacterCandidateMetrics::default()
        });
    }

    /// Selects a specific candidate for `shot_id` (mutually exclusive within a shot so LoRA
    /// datasets don't get unbalanced duplicate slots unless toggled manually).
    pub fn set_candidate_selected(&mut self, shot_id: &str, output_id: &str, selected: bool) {
        if let Some(list) = self.candidates.get_mut(shot_id) {
            if selected {
                for cand in list.iter_mut() {
                    cand.selected = cand.output_id == output_id;
                }
            } else if let Some(cand) = list.iter_mut().find(|c| c.output_id == output_id) {
                cand.selected = false;
            }
        }
    }

    /// Toggles Stage 1 anchor promotion for a candidate output.
    pub fn toggle_anchor_promotion(&mut self, shot_id: &str, output_id: &str) -> bool {
        if let Some(list) = self.candidates.get_mut(shot_id)
            && let Some(cand) = list.iter_mut().find(|c| c.output_id == output_id)
        {
            cand.promoted_anchor = !cand.promoted_anchor;
            return cand.promoted_anchor;
        }
        false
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

    /// Applies Best-of-K automatic selection across all shots using angle-aware thresholds
    /// and duplicate filtering after scoring completes.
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
                    }
                    if has_gen {
                        sum.stage1_generated += 1;
                    }
                }
                CharacterStage::Stage2Dataset => {
                    if shot.enabled {
                        sum.stage2_enabled += 1;
                    }
                    if has_gen {
                        sum.stage2_generated += 1;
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

struct ShotBlueprint {
    id: &'static str,
    stage: CharacterStage,
    category: CharacterShotCategory,
    label: &'static str,
    prompt_body: &'static str,
    caption_template: &'static str,
    outfit_hint: &'static str,
    width: u32,
    height: u32,
    seed: u64,
    expected_yaw: &'static str,
}

const STAGE1_ANCHORS: &[ShotBlueprint] = &[
    ShotBlueprint {
        id: "s1-front",
        stage: CharacterStage::Stage1Anchor,
        category: CharacterShotCategory::Anchor,
        label: "Anchor: Front Neutral",
        prompt_body: "Clean straight-on front head-and-shoulders studio portrait facing directly toward the camera with a calm neutral expression, {outfit}, even softbox studio lighting against a clean light-gray seamless backdrop, sharp 85mm lens focus.",
        caption_template: "{trigger}, straight-on front head-and-shoulders studio portrait, neutral expression, {outfit}, even softbox lighting, neutral light-gray studio backdrop",
        outfit_hint: "wearing a plain fitted dark gray crewneck t-shirt",
        width: 1024,
        height: 1024,
        seed: 101,
        expected_yaw: "front",
    },
    ShotBlueprint {
        id: "s1-3q-left",
        stage: CharacterStage::Stage1Anchor,
        category: CharacterShotCategory::Anchor,
        label: "Anchor: 3/4 Left Studio",
        prompt_body: "Clean three-quarter left studio portrait with head and shoulders turned 35 degrees to the left, calm relaxed expression, {outfit}, soft balanced studio lighting against a clean neutral gray seamless backdrop, 85mm lens.",
        caption_template: "{trigger}, three-quarter left studio portrait, relaxed expression, {outfit}, soft studio lighting, neutral gray backdrop",
        outfit_hint: "wearing a plain fitted dark gray crewneck t-shirt",
        width: 896,
        height: 1152,
        seed: 102,
        expected_yaw: "three_quarter_left",
    },
    ShotBlueprint {
        id: "s1-profile",
        stage: CharacterStage::Stage1Anchor,
        category: CharacterShotCategory::Profile,
        label: "Anchor: Side Profile",
        prompt_body: "Clean left side-profile head-and-shoulders studio portrait turned 90 degrees showing exact nose bridge, brow, chin, and jawline silhouette, neutral expression, {outfit}, soft directional studio light on a clean neutral gray backdrop.",
        caption_template: "{trigger}, left side profile portrait, neutral expression, {outfit}, soft studio lighting, neutral gray backdrop",
        outfit_hint: "wearing a plain fitted dark gray crewneck t-shirt",
        width: 896,
        height: 1152,
        seed: 103,
        expected_yaw: "profile_left",
    },
    ShotBlueprint {
        id: "s1-fullbody",
        stage: CharacterStage::Stage1Anchor,
        category: CharacterShotCategory::FullBody,
        label: "Anchor: Full-Body Neutral",
        prompt_body: "Full-body head-to-toe studio standing shot facing forward in a relaxed natural stance showing accurate body proportions and posture, {outfit}, even soft studio lighting on a clean neutral gray seamless floor and backdrop.",
        caption_template: "{trigger}, full-body standing studio shot, relaxed forward stance, {outfit}, even studio lighting, neutral gray studio backdrop",
        outfit_hint: "wearing a plain dark t-shirt, fitted straight-leg jeans, and clean sneakers",
        width: 768,
        height: 1280,
        seed: 104,
        expected_yaw: "front",
    },
];

/// Ordered 32-shot Stage 2 matrix structured so the first 12 form a balanced `Compact12` pack,
/// the first 20 form a balanced `Standard20` pack, and all 32 form `Comprehensive32`.
const STAGE2_BLUEPRINTS: &[ShotBlueprint] = &[
    // --- 1..12: Core Compact12 coverage (close-ups, 3/4s, profile, expressions, lighting, full-body) ---
    ShotBlueprint {
        id: "s2-01",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::CloseUp,
        label: "Window Light Close-Up",
        prompt_body: "Tight head-and-shoulders close-up portrait looking toward camera with a gentle authentic smile, {outfit}, soft directional natural window light from the side, softly blurred warm apartment interior background, 85mm shallow depth of field.",
        caption_template: "{trigger}, tight close-up portrait, gentle smile, {outfit}, soft side window light, warm blurred indoor background",
        outfit_hint: "wearing a ribbed oatmeal knit sweater",
        width: 1024,
        height: 1024,
        seed: 201,
        expected_yaw: "front",
    },
    ShotBlueprint {
        id: "s2-02",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::MediumPortrait,
        label: "Golden Hour 3/4 Right",
        prompt_body: "Medium portrait turned three-quarters to the right looking slightly off-camera, relaxed calm expression, {outfit}, warm golden hour sunset rim light along hair and shoulders, sunlit city street bokeh background.",
        caption_template: "{trigger}, medium three-quarter right portrait, looking off-camera, {outfit}, golden hour sunlight rim light, sunlit street background",
        outfit_hint: "wearing an olive canvas field jacket over a white tee",
        width: 896,
        height: 1152,
        seed: 202,
        expected_yaw: "three_quarter_right",
    },
    ShotBlueprint {
        id: "s2-03",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::Expression,
        label: "Candid Laugh Cafe",
        prompt_body: "Waist-up candid shot seated at a wooden coffee shop table mid-laugh with natural crinkled eyes and relaxed posture, {outfit}, warm indoor pendant lamps and daylight through café window.",
        caption_template: "{trigger}, waist-up candid shot seated at cafe table, laughing warmly, {outfit}, warm cafe interior lighting",
        outfit_hint: "wearing a faded indigo denim overshirt",
        width: 1024,
        height: 1024,
        seed: 203,
        expected_yaw: "three_quarter_left",
    },
    ShotBlueprint {
        id: "s2-04",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::Profile,
        label: "Right Profile Overcast",
        prompt_body: "Medium close-up right side profile looking toward the right edge of frame, thoughtful calm expression, {outfit}, soft overcast outdoor daylight along a quiet brick walkway with soft background blur.",
        caption_template: "{trigger}, right side profile portrait, thoughtful expression, {outfit}, soft overcast daylight, brick street background",
        outfit_hint: "wearing a charcoal wool coat with upturned collar",
        width: 896,
        height: 1152,
        seed: 204,
        expected_yaw: "profile_right",
    },
    ShotBlueprint {
        id: "s2-05",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::FullBody,
        label: "Full-Body Walking Street",
        prompt_body: "Full-body candid shot walking naturally along a tree-lined urban sidewalk toward camera at a slight angle, relaxed confident stride, {outfit}, crisp afternoon daylight with dappled tree shadows.",
        caption_template: "{trigger}, full-body walking candid shot on city sidewalk, relaxed stride, {outfit}, crisp afternoon sunlight, dappled tree shadows",
        outfit_hint: "wearing a tan trench coat over black trousers and leather boots",
        width: 768,
        height: 1280,
        seed: 205,
        expected_yaw: "three_quarter_left",
    },
    ShotBlueprint {
        id: "s2-06",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::Lighting,
        label: "Evening Neon Moody",
        prompt_body: "Medium portrait at dusk on a rainy downtown sidewalk, serious composed expression looking toward camera, {outfit}, subtle cool cyan and warm amber storefront neon reflections lighting the face.",
        caption_template: "{trigger}, medium portrait at dusk on rainy street, serious expression, {outfit}, cool cyan and warm amber neon lighting",
        outfit_hint: "wearing a matte black zip-up bomber jacket",
        width: 896,
        height: 1152,
        seed: 206,
        expected_yaw: "front",
    },
    ShotBlueprint {
        id: "s2-07",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::WaistUp,
        label: "High-Angle Desk Portrait",
        prompt_body: "Waist-up shot captured from a slight high angle looking up toward camera with a focused attentive expression, leaning lightly on a minimalist desk, {outfit}, soft cool daylight in a bright modern studio.",
        caption_template: "{trigger}, slight high-angle waist-up portrait leaning on desk, focused expression, {outfit}, bright minimalist studio daylight",
        outfit_hint: "wearing a crisp light-blue button-down shirt with rolled sleeves",
        width: 1024,
        height: 1024,
        seed: 207,
        expected_yaw: "front",
    },
    ShotBlueprint {
        id: "s2-08",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::FullBody,
        label: "Full-Body Park Seated",
        prompt_body: "Full-body wide environmental shot seated casually on a wooden park bench angled slightly to the left, relaxed posture looking toward camera, {outfit}, soft late-afternoon park greenery and warm sun.",
        caption_template: "{trigger}, full-body shot seated casually on wooden park bench, relaxed posture, {outfit}, late-afternoon park sunlight",
        outfit_hint: "wearing a forest green hoodie, khaki chinos, and white canvas sneakers",
        width: 1152,
        height: 896,
        seed: 208,
        expected_yaw: "three_quarter_left",
    },
    ShotBlueprint {
        id: "s2-09",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::CloseUp,
        label: "Low-Angle Dramatic Rim",
        prompt_body: "Close-up portrait photographed from a subtle low angle with determined calm gaze, {outfit}, moody warm key light on one side and crisp rim light separating hair from a dark textured backdrop.",
        caption_template: "{trigger}, subtle low-angle close-up portrait, determined gaze, {outfit}, dramatic side key light and rim light, dark studio background",
        outfit_hint: "wearing a tailored navy blazer over a dark turtleneck",
        width: 896,
        height: 1152,
        seed: 209,
        expected_yaw: "three_quarter_right",
    },
    ShotBlueprint {
        id: "s2-10",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::WaistUp,
        label: "Over-Shoulder Look Back",
        prompt_body: "Waist-up shot from behind at a three-quarter rear angle as the character glances back over their shoulder toward camera with a soft subtle smile, {outfit}, sunlit stone terrace and coastal haze behind.",
        caption_template: "{trigger}, waist-up over-the-shoulder glance back toward camera, subtle smile, {outfit}, bright coastal terrace sunlight",
        outfit_hint: "wearing a relaxed cream linen shirt",
        width: 896,
        height: 1152,
        seed: 210,
        expected_yaw: "three_quarter_right",
    },
    ShotBlueprint {
        id: "s2-11",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::MediumPortrait,
        label: "Overcast Outdoor Front",
        prompt_body: "Medium chest-up portrait facing camera with a natural relaxed neutral expression, {outfit}, even diffused overcast daylight outdoors in front of weathered concrete architecture.",
        caption_template: "{trigger}, medium front portrait, neutral expression, {outfit}, diffused overcast daylight, concrete architectural background",
        outfit_hint: "wearing a burgundy crewneck sweatshirt",
        width: 1024,
        height: 1024,
        seed: 211,
        expected_yaw: "front",
    },
    ShotBlueprint {
        id: "s2-12",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::Action,
        label: "Full-Body Waterfront Stride",
        prompt_body: "Full-body horizontal lifestyle shot walking along a breezy wooden boardwalk beside calm water, mid-step turned three-quarters right, natural expression, {outfit}, clear morning coastal sunlight.",
        caption_template: "{trigger}, full-body horizontal shot walking along wooden waterfront boardwalk, {outfit}, bright morning coastal sunlight",
        outfit_hint: "wearing a lightweight slate windbreaker, dark joggers, and running shoes",
        width: 1280,
        height: 768,
        seed: 212,
        expected_yaw: "three_quarter_right",
    },
    // --- 13..20: Standard20 expansion ---
    ShotBlueprint {
        id: "s2-13",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::CloseUp,
        label: "Thoughtful 3/4 Left Close-Up",
        prompt_body: "Tight close-up turned three-quarters left looking thoughtfully downward and slightly off-frame, relaxed lips, {outfit}, soft warm tungsten lamp light in a quiet wooden library.",
        caption_template: "{trigger}, tight three-quarter left close-up looking down thoughtfully, {outfit}, warm tungsten lamp light, wooden library background",
        outfit_hint: "wearing a textured brown herringbone jacket",
        width: 1024,
        height: 1024,
        seed: 213,
        expected_yaw: "three_quarter_left",
    },
    ShotBlueprint {
        id: "s2-14",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::Expression,
        label: "Curious Raised-Brow Front",
        prompt_body: "Head-and-shoulders front portrait with a slightly inquisitive expression and subtle half-smile, {outfit}, bright airy daylight inside a glass conservatory with soft green foliage behind.",
        caption_template: "{trigger}, head-and-shoulders front portrait, inquisitive half-smile, {outfit}, airy greenhouse daylight, soft foliage background",
        outfit_hint: "wearing a soft sage green cotton polo",
        width: 896,
        height: 1152,
        seed: 214,
        expected_yaw: "front",
    },
    ShotBlueprint {
        id: "s2-15",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::Profile,
        label: "Left Profile Golden Backlight",
        prompt_body: "Medium close-up pure left side profile silhouetted gently against warm golden afternoon backlight with soft fill on the cheek, calm serene expression, {outfit}, open sunlit meadow backdrop.",
        caption_template: "{trigger}, left side profile portrait, serene expression, {outfit}, warm golden afternoon backlight, sunlit meadow background",
        outfit_hint: "wearing a charcoal knitted cardigan",
        width: 1024,
        height: 1024,
        seed: 215,
        expected_yaw: "profile_left",
    },
    ShotBlueprint {
        id: "s2-16",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::WaistUp,
        label: "Arms Folded Studio Editorial",
        prompt_body: "Waist-up three-quarter right editorial portrait standing relaxed with arms lightly folded, confident poised expression facing camera, {outfit}, crisp softbox key light against a warm beige plaster wall.",
        caption_template: "{trigger}, waist-up editorial portrait with arms lightly folded, confident expression, {outfit}, softbox key light, warm plaster wall",
        outfit_hint: "wearing a minimalist black tailored vest over a white shirt",
        width: 896,
        height: 1152,
        seed: 216,
        expected_yaw: "three_quarter_right",
    },
    ShotBlueprint {
        id: "s2-17",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::Lighting,
        label: "Hard Sun Architectural Shadow",
        prompt_body: "Medium portrait outdoors in crisp direct mid-afternoon sunlight casting clean geometric architectural shadows across the wall behind, slight squint and relaxed expression, {outfit}.",
        caption_template: "{trigger}, medium portrait in crisp direct afternoon sunlight, clean architectural shadows, {outfit}, concrete wall background",
        outfit_hint: "wearing a white heavy cotton tee and subtle silver chain",
        width: 896,
        height: 1152,
        seed: 217,
        expected_yaw: "front",
    },
    ShotBlueprint {
        id: "s2-18",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::FullBody,
        label: "Full-Body Leaning Wall",
        prompt_body: "Full-body standing portrait leaning casually with one shoulder against a textured brick courtyard wall, hands relaxed in pockets, looking toward camera, {outfit}, soft late-morning outdoor light.",
        caption_template: "{trigger}, full-body portrait leaning casually against brick courtyard wall, hands in pockets, {outfit}, soft morning outdoor light",
        outfit_hint: "wearing a washed black denim jacket, grey tee, dark jeans, and suede boots",
        width: 768,
        height: 1280,
        seed: 218,
        expected_yaw: "three_quarter_left",
    },
    ShotBlueprint {
        id: "s2-19",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::Action,
        label: "Waist-Up Coffee Cup Stroll",
        prompt_body: "Candid waist-up mid-motion shot holding a paper coffee cup while walking past shop windows, looking slightly left with a natural relaxed expression, {outfit}, cool morning city light.",
        caption_template: "{trigger}, candid waist-up shot holding coffee cup walking past shop windows, {outfit}, cool morning street light",
        outfit_hint: "wearing a camel wool overcoat and knit scarf",
        width: 1152,
        height: 896,
        seed: 219,
        expected_yaw: "three_quarter_left",
    },
    ShotBlueprint {
        id: "s2-20",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::MediumPortrait,
        label: "Warm Fireplace Evening",
        prompt_body: "Medium portrait seated indoors in cozy warm low-key evening light from a nearby hearth and table lamp, calm gentle smile facing three-quarters right, {outfit}, soft dark living room background.",
        caption_template: "{trigger}, medium portrait seated indoors in warm low-key evening light, gentle smile, {outfit}, cozy dark living room background",
        outfit_hint: "wearing a rust-colored chunky knit sweater",
        width: 1024,
        height: 1024,
        seed: 220,
        expected_yaw: "three_quarter_right",
    },
    // --- 21..32: Comprehensive32 expansion ---
    ShotBlueprint {
        id: "s2-21",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::CloseUp,
        label: "Blue Hour Twilight Close-Up",
        prompt_body: "Close-up portrait outdoors during cool blue-hour twilight with distant warm streetlights glowing softly behind, calm reflective expression, {outfit}, crisp shallow depth of field.",
        caption_template: "{trigger}, close-up outdoor portrait during blue-hour twilight, distant warm streetlights, calm expression, {outfit}",
        outfit_hint: "wearing a dark navy quilted puffer vest over a grey long-sleeve",
        width: 896,
        height: 1152,
        seed: 221,
        expected_yaw: "front",
    },
    ShotBlueprint {
        id: "s2-22",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::Expression,
        label: "Focused Reading Profile-3/4",
        prompt_body: "Medium waist-up candid shot angled three-quarters left while reading a hardcover book at a sunlit window seat, absorbed calm expression, {outfit}, soft natural morning daylight.",
        caption_template: "{trigger}, waist-up candid three-quarter left shot reading a book at a sunlit window seat, {outfit}, soft morning daylight",
        outfit_hint: "wearing a soft heather-grey fleece pullover",
        width: 1152,
        height: 896,
        seed: 222,
        expected_yaw: "three_quarter_left",
    },
    ShotBlueprint {
        id: "s2-23",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::FullBody,
        label: "Full-Body Staircase Ascent",
        prompt_body: "Full-body environmental shot captured from a slight low angle walking up wide stone museum steps turned three-quarters right, natural poised stride, {outfit}, bright diffused daylight.",
        caption_template: "{trigger}, full-body low-angle shot walking up wide stone steps, {outfit}, bright diffused outdoor daylight",
        outfit_hint: "wearing a structured charcoal blazer, white tee, tailored trousers, and loafers",
        width: 768,
        height: 1280,
        seed: 223,
        expected_yaw: "three_quarter_right",
    },
    ShotBlueprint {
        id: "s2-24",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::Lighting,
        label: "Overhead Subway Fluorescent",
        prompt_body: "Medium portrait standing inside a clean tiled transit station under cool overhead fluorescent lighting, candid unposed expression looking slightly off-camera, {outfit}, shallow background blur.",
        caption_template: "{trigger}, medium candid portrait in tiled transit station, cool overhead fluorescent light, {outfit}",
        outfit_hint: "wearing a dark olive parka with hood down",
        width: 896,
        height: 1152,
        seed: 224,
        expected_yaw: "three_quarter_right",
    },
    ShotBlueprint {
        id: "s2-25",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::Profile,
        label: "Right Profile Studio Rim",
        prompt_body: "Clean right side-profile head-and-shoulders portrait illuminated by crisp side key light and subtle rim light on a dark slate studio background, composed expression, {outfit}.",
        caption_template: "{trigger}, right side profile studio portrait, crisp side key light and rim light, dark slate background, {outfit}",
        outfit_hint: "wearing a simple black mock-neck sweater",
        width: 1024,
        height: 1024,
        seed: 225,
        expected_yaw: "profile_right",
    },
    ShotBlueprint {
        id: "s2-26",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::Action,
        label: "Waist-Up Adjusting Jacket",
        prompt_body: "Dynamic waist-up candid shot adjusting jacket collar while stepping out of a doorway into bright morning sunlight, slight natural smile, {outfit}, crisp urban street bokeh.",
        caption_template: "{trigger}, candid waist-up shot adjusting jacket collar in doorway, slight smile, {outfit}, bright morning sunlight",
        outfit_hint: "wearing a cognac leather jacket over a dark grey tee",
        width: 896,
        height: 1152,
        seed: 226,
        expected_yaw: "front",
    },
    ShotBlueprint {
        id: "s2-27",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::CloseUp,
        label: "Warm Smile 3/4 Right Close-Up",
        prompt_body: "Tight head-and-shoulders close-up turned three-quarters right with a bright genuine smile and sparkling eyes, {outfit}, soft outdoor shaded porch light with warm sunlit garden behind.",
        caption_template: "{trigger}, tight three-quarter right close-up with bright genuine smile, {outfit}, shaded porch light, sunlit garden bokeh",
        outfit_hint: "wearing a soft terracotta cotton crewneck",
        width: 1024,
        height: 1024,
        seed: 227,
        expected_yaw: "three_quarter_right",
    },
    ShotBlueprint {
        id: "s2-28",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::FullBody,
        label: "Full-Body Rooftop Horizon",
        prompt_body: "Full-body wide cinematic shot standing near a concrete rooftop parapet overlooking a sunlit city skyline at golden hour, turned three-quarters left looking out over the view, {outfit}.",
        caption_template: "{trigger}, full-body wide shot standing on concrete rooftop at golden hour, city skyline behind, {outfit}",
        outfit_hint: "wearing an oversized sand hoodie, dark utility pants, and trail sneakers",
        width: 1280,
        height: 768,
        seed: 228,
        expected_yaw: "three_quarter_left",
    },
    ShotBlueprint {
        id: "s2-29",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::WaistUp,
        label: "Kitchen Morning Candid",
        prompt_body: "Waist-up candid indoor portrait leaning against a sunlit minimalist kitchen counter holding a ceramic mug, relaxed warm expression facing camera, {outfit}, airy morning window light.",
        caption_template: "{trigger}, waist-up candid indoor portrait leaning on kitchen counter with ceramic mug, {outfit}, bright morning window light",
        outfit_hint: "wearing a relaxed striped cotton long-sleeve shirt",
        width: 1024,
        height: 1024,
        seed: 229,
        expected_yaw: "front",
    },
    ShotBlueprint {
        id: "s2-30",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::Expression,
        label: "Serious Low-Key 3/4 Left",
        prompt_body: "Medium close-up turned three-quarters left with intense calm focus and brows slightly knitted, {outfit}, classic Rembrandt triangle studio lighting on a muted dark charcoal backdrop.",
        caption_template: "{trigger}, medium three-quarter left portrait, serious focused expression, {outfit}, Rembrandt studio lighting, dark charcoal backdrop",
        outfit_hint: "wearing a dark slate collared overshirt",
        width: 896,
        height: 1152,
        seed: 230,
        expected_yaw: "three_quarter_left",
    },
    ShotBlueprint {
        id: "s2-31",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::Action,
        label: "Full-Body Alleyway Back-Turn",
        prompt_body: "Full-body shot walking away along a quiet cobblestone lane and turning head three-quarters back toward camera with a relaxed expression, {outfit}, warm late-afternoon side light.",
        caption_template: "{trigger}, full-body shot on cobblestone lane turning back toward camera, {outfit}, warm late-afternoon side light",
        outfit_hint: "wearing a dark waxed canvas chore coat, raw denim jeans, and work boots",
        width: 768,
        height: 1280,
        seed: 231,
        expected_yaw: "three_quarter_right",
    },
    ShotBlueprint {
        id: "s2-32",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::MediumPortrait,
        label: "Bright High-Key Studio Front",
        prompt_body: "Medium head-and-shoulders high-key studio portrait facing directly forward with an approachable open expression, {outfit}, bright wraparound white studio softbox lighting on clean off-white background.",
        caption_template: "{trigger}, high-key front studio portrait, approachable expression, {outfit}, bright wraparound softbox lighting, off-white background",
        outfit_hint: "wearing a soft powder-blue crewneck knit sweater",
        width: 1024,
        height: 1024,
        seed: 232,
        expected_yaw: "front",
    },
];

fn blueprint_to_spec(bp: &ShotBlueprint, keep_signature_outfit: bool) -> CharacterShotSpec {
    CharacterShotSpec {
        id: bp.id.to_owned(),
        stage: bp.stage,
        category: bp.category,
        label: bp.label.to_owned(),
        enabled: true,
        prompt_body: bp.prompt_body.to_owned(),
        caption_template: bp.caption_template.to_owned(),
        outfit_hint: if keep_signature_outfit {
            String::new()
        } else {
            bp.outfit_hint.to_owned()
        },
        width: bp.width,
        height: bp.height,
        seed: bp.seed,
        expected_yaw: bp.expected_yaw.to_owned(),
    }
}

/// Builds the default 2-stage shot matrix (Stage 1 canonical studio anchors + Stage 2 diverse pack).
pub fn build_default_shots(
    _domain: CharacterDomainPreset,
    pack_size: CharacterPackSize,
    keep_signature_outfit: bool,
) -> Vec<CharacterShotSpec> {
    let mut shots: Vec<CharacterShotSpec> = STAGE1_ANCHORS
        .iter()
        .map(|bp| blueprint_to_spec(bp, keep_signature_outfit))
        .collect();
    let count = match pack_size {
        CharacterPackSize::Compact12 => 12,
        CharacterPackSize::Standard20 | CharacterPackSize::Custom => 20,
        CharacterPackSize::Comprehensive32 => STAGE2_BLUEPRINTS.len(),
    };
    shots.extend(
        STAGE2_BLUEPRINTS
            .iter()
            .take(count)
            .map(|bp| blueprint_to_spec(bp, keep_signature_outfit)),
    );
    shots
}
