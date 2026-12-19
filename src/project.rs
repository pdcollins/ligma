//! Portable, self-contained `Project` schema (`project.json`) and atomic disk I/O.
//! All asset, output, and reference paths are strictly relative to the project root so
//! projects can be exported, imported, or executed on another machine in the future.

#![allow(dead_code)]

use serde::{Deserialize, Serialize};
use std::fmt;
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub const PROJECT_FILE: &str = "project.json";
pub const PROJECT_SCHEMA_VERSION: u32 = 1;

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

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Project {
    pub schema_version: u32,
    pub name: String,
    pub output_dir: String,
    pub assets_dir: String,
    pub reference_images: Vec<String>,
    pub prompts: ProjectPrompts,
    pub models: ProjectModels,
    pub workflows: Vec<WorkflowRef>,
}

impl Default for Project {
    fn default() -> Self {
        Self {
            schema_version: PROJECT_SCHEMA_VERSION,
            name: "Untitled".to_owned(),
            output_dir: "outputs".to_owned(),
            assets_dir: "assets".to_owned(),
            reference_images: Vec::new(),
            prompts: ProjectPrompts::default(),
            models: ProjectModels::default(),
            workflows: Vec::new(),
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

    pub fn validate(&self) -> Result<(), ProjectError> {
        if self.name.trim().is_empty() {
            return Err(ProjectError::InvalidName);
        }
        validate_relative_path("output_dir", &self.output_dir)?;
        validate_relative_path("assets_dir", &self.assets_dir)?;
        for img in &self.reference_images {
            validate_relative_path("reference_images", img)?;
        }
        Ok(())
    }

    /// Scaffolds a new portable project at `root` (`project.json`, `assets/`, `outputs/`).
    pub fn create(root: &Path, name: impl Into<String>) -> Result<ProjectHandle, ProjectError> {
        let project = Project::new(name);
        project.validate()?;
        fs::create_dir_all(root)?;
        fs::create_dir_all(root.join(&project.output_dir))?;
        fs::create_dir_all(root.join(&project.assets_dir))?;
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
        assert!(root.join("outputs").is_dir());
        assert_eq!(handle.project.name, "Winter Poster");

        let from_dir = Project::load(&root).unwrap();
        assert_eq!(from_dir, handle);

        let from_file = Project::load(&root.join(PROJECT_FILE)).unwrap();
        assert_eq!(from_file, handle);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_updates_manifest_and_exports_valid_json() {
        let dir = unique_temp_dir("save");
        let mut handle = Project::create(&dir, "Portrait Study").unwrap();
        handle.project.prompts.positive = "editorial studio portrait".to_owned();
        handle.project.prompts.expand_prompt = true;
        handle.project.models.image_model = Some("black-forest-labs/FLUX.2-klein-9b-kv".to_owned());
        handle
            .project
            .reference_images
            .push("assets/ref1.png".to_owned());

        handle.project.save(&handle.root).unwrap();
        let reloaded = Project::load(&handle.root).unwrap();
        assert_eq!(reloaded.project, handle.project);

        let exported = reloaded.project.to_export_json().unwrap();
        let parsed: Project = serde_json::from_str(&exported).unwrap();
        assert_eq!(parsed, handle.project);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn validation_rejects_empty_name_and_unsafe_paths() {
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
