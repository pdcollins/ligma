//! Portable, self-contained `Project` schema (`project.json`) and atomic disk I/O.
//! Separates project-level hardware/offload `SystemConfig` from per-`WorkItem` creative
//! prompts, inputs (including output-to-input chaining), models, and tuning parameters.

#![allow(dead_code)]

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub const PROJECT_FILE: &str = "project.json";
pub const PROJECT_SCHEMA_VERSION: u32 = 2;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProjectPrompts {
    pub positive: String,
    pub negative: String,
    pub expand_prompt: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProjectModels {
    pub image_model: Option<String>,
    pub video_model: Option<String>,
    pub llm_model: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WorkflowRef {
    pub name: String,
    pub kind: String,
    pub config: serde_json::Value,
}

impl Default for WorkflowRef {
    fn default() -> Self {
        Self {
            name: String::new(),
            kind: "image".to_owned(),
            config: serde_json::Value::Object(serde_json::Map::new()),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceMode {
    #[default]
    Auto,
    Cuda,
    Mps,
    Cpu,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DTypeMode {
    #[default]
    Bfloat16,
    Float16,
    Float32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OffloadMode {
    None,
    ModelCpu,
    #[default]
    SequentialCpu,
    GroupLeaf,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantizationMode {
    #[default]
    None,
    BnbNf4,
    Gguf,
}

/// Project-level hardware, Python runtime, and VRAM offload settings shared across work items.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SystemConfig {
    pub python_bin: String,
    pub device: DeviceMode,
    pub dtype: DTypeMode,
    pub cuda_alloc_conf: String,
    pub cuda_memory_fraction: Option<f32>,
    pub allow_tf32: bool,
    pub offload_mode: OffloadMode,
    pub group_offload_non_blocking: bool,
    pub group_offload_use_stream: bool,
    pub quantization: QuantizationMode,
    pub bnb_skip_modules: Vec<String>,
    pub vae_tiling: bool,
    pub vae_slicing: bool,
    pub reuse_pipeline_across_items: bool,
    pub precompute_and_unload_text_encoder: bool,
    pub skip_existing_outputs: bool,
    pub max_reference_dim: u32,
}

impl Default for SystemConfig {
    fn default() -> Self {
        Self {
            python_bin: ".venv/bin/python".to_owned(),
            device: DeviceMode::Auto,
            dtype: DTypeMode::Bfloat16,
            cuda_alloc_conf: "expandable_segments:True".to_owned(),
            cuda_memory_fraction: Some(0.92),
            allow_tf32: true,
            offload_mode: OffloadMode::SequentialCpu,
            group_offload_non_blocking: true,
            group_offload_use_stream: false,
            quantization: QuantizationMode::None,
            bnb_skip_modules: vec!["adaln_modulation".to_owned()],
            vae_tiling: true,
            vae_slicing: true,
            reuse_pipeline_across_items: true,
            precompute_and_unload_text_encoder: true,
            skip_existing_outputs: true,
            max_reference_dim: 768,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkItemKind {
    ImageGenerate,
    VideoGenerate,
    VideoConcat,
}

impl WorkItemKind {
    pub fn badge(self) -> &'static str {
        match self {
            WorkItemKind::ImageGenerate => "IMG",
            WorkItemKind::VideoGenerate => "VID",
            WorkItemKind::VideoConcat => "CAT",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelAdapter {
    Flux2KleinKv,
    Ideogram46,
    QwenImageEdit,
    Wan22,
    VideoConcat,
    Mock,
}

impl ModelAdapter {
    pub fn id(self) -> &'static str {
        match self {
            ModelAdapter::Flux2KleinKv => "flux2_klein_kv",
            ModelAdapter::Ideogram46 => "ideogram46",
            ModelAdapter::QwenImageEdit => "qwen_image_edit",
            ModelAdapter::Wan22 => "wan22",
            ModelAdapter::VideoConcat => "video_concat",
            ModelAdapter::Mock => "mock",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptFormat {
    #[default]
    Plain,
    IdeogramJson,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputRole {
    #[default]
    Reference,
    FirstFrame,
    LastFrame,
    VideoClip,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "source", rename_all = "snake_case")]
pub enum WorkInput {
    AssetFile {
        path: String,
        role: InputRole,
    },
    WorkItemOutput {
        work_item_id: String,
        role: InputRole,
    },
}

impl WorkInput {
    pub fn role(&self) -> InputRole {
        match self {
            WorkInput::AssetFile { role, .. } | WorkInput::WorkItemOutput { role, .. } => *role,
        }
    }
}

/// Per-work-item model tuning parameters (seeds, steps, guidance, resolution, video timing).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelTuning {
    pub seed: u64,
    pub steps: u32,
    pub width: u32,
    pub height: u32,
    pub resize_output: Option<[u32; 2]>,
    pub guidance_scale: Option<f32>,
    pub guidance_scale_2: Option<f32>,
    pub true_cfg_scale: Option<f32>,
    pub flow_shift: Option<f32>,
    pub scheduler: Option<String>,
    pub num_frames: Option<u32>,
    pub fps: Option<u32>,
    pub drop_first_frame: bool,
    pub num_images_per_prompt: u32,
    pub gguf_file: Option<String>,
    pub lora_weights: Option<String>,
    pub extra: BTreeMap<String, serde_json::Value>,
}

impl Default for ModelTuning {
    fn default() -> Self {
        Self {
            seed: 42,
            steps: 8,
            width: 1024,
            height: 1024,
            resize_output: None,
            guidance_scale: None,
            guidance_scale_2: None,
            true_cfg_scale: None,
            flow_shift: None,
            scheduler: None,
            num_frames: None,
            fps: None,
            drop_first_frame: false,
            num_images_per_prompt: 1,
            gguf_file: None,
            lora_weights: None,
            extra: BTreeMap::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WorkItem {
    pub id: String,
    pub name: String,
    pub description: String,
    pub kind: WorkItemKind,
    pub adapter: ModelAdapter,
    pub model_id: String,
    pub prompt: String,
    pub negative_prompt: String,
    pub prompt_format: PromptFormat,
    pub prompt_file: Option<String>,
    pub expand_prompt: bool,
    pub inputs: Vec<WorkInput>,
    pub tuning: ModelTuning,
    pub output_path: String,
    pub queued: bool,
}

impl Default for WorkItem {
    fn default() -> Self {
        Self::new_image("wi-001", "Image 1")
    }
}

impl WorkItem {
    pub fn new_image(id: impl Into<String>, name: impl Into<String>) -> Self {
        let id = id.into();
        let slug = sanitize_id_for_path(&id);
        Self {
            id,
            name: name.into(),
            description: String::new(),
            kind: WorkItemKind::ImageGenerate,
            adapter: ModelAdapter::Flux2KleinKv,
            model_id: "black-forest-labs/FLUX.2-klein-9b-kv".to_owned(),
            prompt: "Editorial portrait with natural lighting and crisp texture.".to_owned(),
            negative_prompt: String::new(),
            prompt_format: PromptFormat::Plain,
            prompt_file: None,
            expand_prompt: false,
            inputs: Vec::new(),
            tuning: ModelTuning {
                seed: 42,
                steps: 8,
                width: 1024,
                height: 1024,
                ..ModelTuning::default()
            },
            output_path: format!("outputs/{slug}.png"),
            queued: true,
        }
    }

    pub fn new_video(id: impl Into<String>, name: impl Into<String>) -> Self {
        let id = id.into();
        let slug = sanitize_id_for_path(&id);
        Self {
            id,
            name: name.into(),
            description: String::new(),
            kind: WorkItemKind::VideoGenerate,
            adapter: ModelAdapter::Wan22,
            model_id: "Wan-AI/Wan2.2-TI2V-5B-Diffusers".to_owned(),
            prompt: "Subject breathes gently and blinks naturally. Locked-off static camera, zero camera movement. Natural lighting, realistic skin texture.".to_owned(),
            negative_prompt: "camera movement, zoom, pan, tilt, morphing outfit, CGI, plastic skin, blurry".to_owned(),
            prompt_format: PromptFormat::Plain,
            prompt_file: None,
            expand_prompt: false,
            inputs: Vec::new(),
            tuning: ModelTuning {
                seed: 42,
                steps: 30,
                width: 704,
                height: 1280,
                guidance_scale: Some(3.5),
                flow_shift: Some(3.5),
                scheduler: Some("unipc".to_owned()),
                num_frames: Some(121),
                fps: Some(24),
                ..ModelTuning::default()
            },
            output_path: format!("outputs/{slug}.mp4"),
            queued: true,
        }
    }

    pub fn new_concat(id: impl Into<String>, name: impl Into<String>) -> Self {
        let id = id.into();
        let slug = sanitize_id_for_path(&id);
        Self {
            id,
            name: name.into(),
            description: "Lossless ffmpeg concatenation of prior video clips".to_owned(),
            kind: WorkItemKind::VideoConcat,
            adapter: ModelAdapter::VideoConcat,
            model_id: "ffmpeg-concat".to_owned(),
            prompt: String::new(),
            negative_prompt: String::new(),
            prompt_format: PromptFormat::Plain,
            prompt_file: None,
            expand_prompt: false,
            inputs: Vec::new(),
            tuning: ModelTuning {
                steps: 1,
                fps: Some(24),
                ..ModelTuning::default()
            },
            output_path: format!("outputs/{slug}.mp4"),
            queued: true,
        }
    }
}

fn sanitize_id_for_path(id: &str) -> String {
    let clean: String = id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    if clean.is_empty() {
        "item".to_owned()
    } else {
        clean
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Project {
    pub schema_version: u32,
    pub name: String,
    pub output_dir: String,
    pub assets_dir: String,
    pub prompts_dir: String,
    pub reference_images: Vec<String>,
    pub prompts: ProjectPrompts,
    pub models: ProjectModels,
    pub workflows: Vec<WorkflowRef>,
    pub system: SystemConfig,
    pub work_items: Vec<WorkItem>,
}

impl Default for Project {
    fn default() -> Self {
        Self {
            schema_version: PROJECT_SCHEMA_VERSION,
            name: "Untitled".to_owned(),
            output_dir: "outputs".to_owned(),
            assets_dir: "assets".to_owned(),
            prompts_dir: "prompts".to_owned(),
            reference_images: Vec::new(),
            prompts: ProjectPrompts::default(),
            models: ProjectModels::default(),
            workflows: Vec::new(),
            system: SystemConfig::default(),
            work_items: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ProjectHandle {
    pub root: PathBuf,
    pub project: Project,
}

#[derive(Debug)]
pub enum ProjectError {
    InvalidName,
    InvalidPath { field: &'static str, value: String },
    DuplicateWorkItemId(String),
    EmptyWorkItemId,
    MissingManifest(PathBuf),
    Io(io::Error),
    Parse(serde_json::Error),
}

impl fmt::Display for ProjectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ProjectError::InvalidName => write!(f, "project name cannot be empty"),
            ProjectError::InvalidPath { field, value } => {
                write!(
                    f,
                    "project field `{field}` must be a safe relative path, got `{value}`"
                )
            }
            ProjectError::DuplicateWorkItemId(id) => {
                write!(f, "duplicate work item id `{id}`")
            }
            ProjectError::EmptyWorkItemId => write!(f, "work item id cannot be empty"),
            ProjectError::MissingManifest(path) => {
                write!(f, "no {PROJECT_FILE} found at {}", path.display())
            }
            ProjectError::Io(e) => write!(f, "project I/O error: {e}"),
            ProjectError::Parse(e) => write!(f, "project JSON error: {e}"),
        }
    }
}

impl std::error::Error for ProjectError {}

impl From<io::Error> for ProjectError {
    fn from(err: io::Error) -> Self {
        ProjectError::Io(err)
    }
}

impl From<serde_json::Error> for ProjectError {
    fn from(err: serde_json::Error) -> Self {
        ProjectError::Parse(err)
    }
}

/// Ensures `rel` is a non-empty, portable relative path with no parent traversal (`..`),
/// root prefixes, or Windows drive letters.
pub fn validate_relative_path(field: &'static str, rel: &str) -> Result<(), ProjectError> {
    let trimmed = rel.trim();
    if trimmed.is_empty()
        || trimmed.starts_with('/')
        || trimmed.starts_with('\\')
        || trimmed.contains('\\')
        || (trimmed.len() >= 2 && trimmed.as_bytes()[1] == b':')
    {
        return Err(ProjectError::InvalidPath {
            field,
            value: rel.to_owned(),
        });
    }
    let path = Path::new(trimmed);
    if path.is_absolute() {
        return Err(ProjectError::InvalidPath {
            field,
            value: rel.to_owned(),
        });
    }
    let mut saw_normal = false;
    for comp in path.components() {
        match comp {
            Component::Normal(_) => saw_normal = true,
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(ProjectError::InvalidPath {
                    field,
                    value: rel.to_owned(),
                });
            }
        }
    }
    if !saw_normal {
        return Err(ProjectError::InvalidPath {
            field,
            value: rel.to_owned(),
        });
    }
    Ok(())
}

impl Project {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into().trim().to_owned(),
            ..Self::default()
        }
    }

    pub fn next_work_item_id(&self, prefix: &str) -> String {
        let existing: HashSet<&str> = self.work_items.iter().map(|w| w.id.as_str()).collect();
        for n in 1..10_000 {
            let candidate = format!("{prefix}-{n:03}");
            if !existing.contains(candidate.as_str()) {
                return candidate;
            }
        }
        format!("{prefix}-extra")
    }

    pub fn validate(&self) -> Result<(), ProjectError> {
        if self.name.trim().is_empty() {
            return Err(ProjectError::InvalidName);
        }
        validate_relative_path("output_dir", &self.output_dir)?;
        validate_relative_path("assets_dir", &self.assets_dir)?;
        validate_relative_path("prompts_dir", &self.prompts_dir)?;
        for img in &self.reference_images {
            validate_relative_path("reference_images", img)?;
        }
        let mut seen_ids = HashSet::new();
        for item in &self.work_items {
            if item.id.trim().is_empty() {
                return Err(ProjectError::EmptyWorkItemId);
            }
            if !seen_ids.insert(item.id.as_str()) {
                return Err(ProjectError::DuplicateWorkItemId(item.id.clone()));
            }
            validate_relative_path("work_item.output_path", &item.output_path)?;
            if let Some(pf) = &item.prompt_file {
                validate_relative_path("work_item.prompt_file", pf)?;
            }
            for input in &item.inputs {
                if let WorkInput::AssetFile { path, .. } = input {
                    validate_relative_path("work_item.inputs.path", path)?;
                }
            }
        }
        Ok(())
    }

    /// Scaffolds a new portable project at `root` (`project.json`, `assets/`, `prompts/`, `outputs/`).
    pub fn create(root: &Path, name: impl Into<String>) -> Result<ProjectHandle, ProjectError> {
        let project = Project::new(name);
        project.validate()?;
        fs::create_dir_all(root)?;
        fs::create_dir_all(root.join(&project.output_dir))?;
        fs::create_dir_all(root.join(&project.assets_dir))?;
        fs::create_dir_all(root.join(&project.prompts_dir))?;
        project.save(root)?;
        Ok(ProjectHandle {
            root: root.to_path_buf(),
            project,
        })
    }

    /// Loads a project from either a project directory containing `project.json`
    /// or a direct path to `project.json`.
    pub fn load(path: &Path) -> Result<ProjectHandle, ProjectError> {
        let (root, manifest_path) = if path.is_dir() {
            (path.to_path_buf(), path.join(PROJECT_FILE))
        } else if path.file_name().and_then(|n| n.to_str()) == Some(PROJECT_FILE) {
            let root = path
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from("."));
            (root, path.to_path_buf())
        } else {
            return Err(ProjectError::MissingManifest(path.to_path_buf()));
        };

        let raw = match fs::read_to_string(&manifest_path) {
            Ok(s) => s,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                return Err(ProjectError::MissingManifest(manifest_path));
            }
            Err(e) => return Err(ProjectError::Io(e)),
        };

        let mut project: Project = serde_json::from_str(&raw)?;
        if project.schema_version == 0 {
            project.schema_version = PROJECT_SCHEMA_VERSION;
        }
        project.validate()?;
        Ok(ProjectHandle { root, project })
    }

    /// Validates and atomically writes `project.json` inside `root`.
    pub fn save(&self, root: &Path) -> Result<(), ProjectError> {
        self.validate()?;
        fs::create_dir_all(root)?;
        let json = self.to_export_json()?;
        let manifest_path = root.join(PROJECT_FILE);
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_path = root.join(format!(".{PROJECT_FILE}.tmp.{}.{seq}", std::process::id()));
        fs::write(&tmp_path, json)?;
        if let Err(err) = fs::rename(&tmp_path, &manifest_path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(ProjectError::Io(err));
        }
        Ok(())
    }

    /// Serializes a validated portable JSON manifest suitable for export.
    pub fn to_export_json(&self) -> Result<String, ProjectError> {
        self.validate()?;
        Ok(serde_json::to_string_pretty(self)?)
    }
}

/// Lists relative file paths inside a project subdirectory (`prompts`, `assets`, `outputs`).
pub fn list_relative_files(project_root: &Path, sub_dir: &str) -> Vec<String> {
    let base = project_root.join(sub_dir);
    let mut results = Vec::new();
    let mut stack = vec![base];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.is_file()
                && let Ok(rel) = path.strip_prefix(project_root)
            {
                let rel_str = rel.to_string_lossy().replace('\\', "/");
                results.push(rel_str);
            }
        }
    }
    results.sort();
    results
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unique_temp_dir(label: &str) -> PathBuf {
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "ligma-project-test-{label}-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn create_scaffolds_layout_and_loads_by_dir_or_manifest() {
        let dir = unique_temp_dir("create");
        let root = dir.join("winter-poster");
        let handle = Project::create(&root, "Winter Poster").unwrap();

        assert!(root.join(PROJECT_FILE).is_file());
        assert!(root.join("assets").is_dir());
        assert!(root.join("prompts").is_dir());
        assert!(root.join("outputs").is_dir());
        assert_eq!(handle.project.name, "Winter Poster");

        let from_dir = Project::load(&root).unwrap();
        assert_eq!(from_dir, handle);

        let from_file = Project::load(&root.join(PROJECT_FILE)).unwrap();
        assert_eq!(from_file, handle);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_updates_manifest_with_work_items_and_system_config() {
        let dir = unique_temp_dir("save");
        let mut handle = Project::create(&dir, "Portrait Study").unwrap();
        handle.project.system.offload_mode = OffloadMode::GroupLeaf;
        handle.project.system.max_reference_dim = 1024;

        let mut headshot = WorkItem::new_image("headshot-1", "Headshot 1");
        headshot.inputs.push(WorkInput::AssetFile {
            path: "assets/ref1.png".to_owned(),
            role: InputRole::Reference,
        });
        let mut composite = WorkItem::new_image("composite-1", "Composite 1");
        composite.inputs.push(WorkInput::WorkItemOutput {
            work_item_id: "headshot-1".to_owned(),
            role: InputRole::Reference,
        });
        handle.project.work_items.push(headshot);
        handle.project.work_items.push(composite);

        handle.project.save(&handle.root).unwrap();
        let reloaded = Project::load(&handle.root).unwrap();
        assert_eq!(reloaded.project, handle.project);

        let exported = reloaded.project.to_export_json().unwrap();
        let parsed: Project = serde_json::from_str(&exported).unwrap();
        assert_eq!(parsed, handle.project);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn loads_legacy_v1_project_json_cleanly() {
        let dir = unique_temp_dir("legacy");
        let legacy =
            r#"{"schema_version":1,"name":"Legacy","output_dir":"outputs","assets_dir":"assets"}"#;
        fs::write(dir.join(PROJECT_FILE), legacy).unwrap();
        let loaded = Project::load(&dir).unwrap();
        assert_eq!(loaded.project.name, "Legacy");
        assert_eq!(loaded.project.prompts_dir, "prompts");
        assert_eq!(loaded.project.system, SystemConfig::default());
        assert!(loaded.project.work_items.is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn validation_rejects_empty_name_duplicate_ids_and_unsafe_paths() {
        let bad_name = Project::new("   ");
        assert!(matches!(
            bad_name.validate(),
            Err(ProjectError::InvalidName)
        ));

        for bad_path in [
            "",
            ".",
            "/etc/passwd",
            "../outside.png",
            "assets/../../secret.png",
            "C:\\Windows\\system32",
            "assets\\ref.png",
        ] {
            let mut p = Project::new("Valid");
            p.reference_images.push(bad_path.to_owned());
            assert!(
                matches!(p.validate(), Err(ProjectError::InvalidPath { .. })),
                "expected invalid path error for {bad_path:?}"
            );
        }

        let mut dup = Project::new("Dup");
        dup.work_items.push(WorkItem::new_image("wi-001", "A"));
        dup.work_items.push(WorkItem::new_image("wi-001", "B"));
        assert!(matches!(
            dup.validate(),
            Err(ProjectError::DuplicateWorkItemId(_))
        ));
    }

    #[test]
    fn save_does_not_overwrite_valid_manifest_on_validation_error() {
        let dir = unique_temp_dir("preserve");
        let mut handle = Project::create(&dir, "Safe").unwrap();
        handle.project.name = String::new();
        assert!(handle.project.save(&dir).is_err());

        let still_valid = Project::load(&dir).unwrap();
        assert_eq!(still_valid.project.name, "Safe");
        let _ = fs::remove_dir_all(&dir);
    }
}
