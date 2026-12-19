//! Local Hugging Face cache scanner and use-case categorization.
//! Always invoke `scan_hf_cache` off the Rune UI thread.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::hf::auth::default_hf_home;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelCategory {
    LocalInference,
    ImageGeneration,
    VideoGeneration,
    Other,
}

impl ModelCategory {
    pub const PRIMARY: [ModelCategory; 3] = [
        ModelCategory::LocalInference,
        ModelCategory::ImageGeneration,
        ModelCategory::VideoGeneration,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ModelCategory::LocalInference => "Local Inference",
            ModelCategory::ImageGeneration => "Image Generation",
            ModelCategory::VideoGeneration => "Video Generation",
            ModelCategory::Other => "Other",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachedModel {
    pub repo_id: String,
    pub category: ModelCategory,
    pub size_bytes: u64,
    pub snapshot_count: usize,
    pub path: PathBuf,
}

#[derive(Debug)]
pub struct CacheError(pub io::Error);

impl fmt::Display for CacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "HF cache scan error: {}", self.0)
    }
}

impl std::error::Error for CacheError {}

impl From<io::Error> for CacheError {
    fn from(err: io::Error) -> Self {
        CacheError(err)
    }
}

/// Resolves the Hugging Face `hub/` directory (`override` -> `$HF_HOME/hub` -> `~/.cache/huggingface/hub`).
pub fn resolve_hf_hub_dir(override_dir: Option<&Path>) -> PathBuf {
    if let Some(dir) = override_dir {
        if dir.file_name().and_then(|n| n.to_str()) == Some("hub") {
            return dir.to_path_buf();
        }
        return dir.join("hub");
    }
    default_hf_home().join("hub")
}

/// Parses a Hugging Face cache folder name (`models--<org>--<repo>`) into `<org>/<repo>`.
pub fn parse_cache_repo_id(dir_name: &str) -> Option<String> {
    let rest = dir_name.strip_prefix("models--")?;
    if rest.is_empty() {
        return None;
    }
    match rest.split_once("--") {
        Some((org, repo)) if !org.is_empty() && !repo.is_empty() => Some(format!("{org}/{repo}")),
        _ => Some(rest.to_owned()),
    }
}

/// Classifies a model repo into a primary use case using repo ID + optional snapshot filenames.
pub fn classify_model(repo_id: &str, snapshot_files: &[String]) -> ModelCategory {
    let lower = repo_id.to_ascii_lowercase();

    let video_markers = [
        "wan2",
        "wan-",
        "wan_",
        "i2v",
        "t2v",
        "ti2v",
        "video",
        "ltx",
        "cogvideo",
        "hunyuanvideo",
        "mochi",
    ];
    if video_markers.iter().any(|m| lower.contains(m)) {
        return ModelCategory::VideoGeneration;
    }

    let image_markers = [
        "flux",
        "ideogram",
        "qwen-image",
        "sdxl",
        "stable-diffusion",
        "imagen",
        "kolors",
        "auraflow",
        "hidream",
        "z-image",
    ];
    if image_markers.iter().any(|m| lower.contains(m)) {
        return ModelCategory::ImageGeneration;
    }

    let has_model_index = snapshot_files
        .iter()
        .any(|f| f.eq_ignore_ascii_case("model_index.json"));
    if has_model_index {
        return ModelCategory::ImageGeneration;
    }

    let llm_markers = [
        "gguf",
        "qwen",
        "llama",
        "mistral",
        "gemma",
        "phi-",
        "deepseek",
        "smollm",
        "olmo",
        "command-r",
    ];
    if llm_markers.iter().any(|m| lower.contains(m)) {
        return ModelCategory::LocalInference;
    }

    let has_config_json = snapshot_files
        .iter()
        .any(|f| f.eq_ignore_ascii_case("config.json"));
    if has_config_json {
        return ModelCategory::LocalInference;
    }

    ModelCategory::Other
}

/// Scans `hub_dir` for cached `models--*` entries. Returns an empty list if `hub_dir` does not exist.
pub fn scan_hf_cache(
    hub_dir: &Path,
    overrides: &BTreeMap<String, ModelCategory>,
) -> Result<Vec<CachedModel>, CacheError> {
    let entries = match fs::read_dir(hub_dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(CacheError(e)),
    };

    let mut models = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if !ft.is_dir() {
            continue;
        }
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        let Some(repo_id) = parse_cache_repo_id(&name) else {
            continue;
        };

        let snapshots_dir = path.join("snapshots");
        let (snapshot_count, snapshot_files) = inspect_snapshots(&snapshots_dir);

        let blobs_dir = path.join("blobs");
        let size_bytes = if blobs_dir.is_dir() {
            sum_regular_files(&blobs_dir)
        } else {
            sum_regular_files(&snapshots_dir)
        };

        let category = overrides
            .get(&repo_id)
            .copied()
            .unwrap_or_else(|| classify_model(&repo_id, &snapshot_files));

        models.push(CachedModel {
            repo_id,
            category,
            size_bytes,
            snapshot_count,
            path,
        });
    }

    models.sort_by(|a, b| a.category.cmp(&b.category).then(a.repo_id.cmp(&b.repo_id)));
    Ok(models)
}

/// Safely removes a cached Hugging Face model directory (`models--*`) that is a direct child
/// of `hub_dir`. Refuses paths outside `hub_dir` or without the `models--` prefix.
pub fn delete_cached_model(hub_dir: &Path, model_path: &Path) -> Result<(), CacheError> {
    let hub_canon = fs::canonicalize(hub_dir)?;
    let model_canon = fs::canonicalize(model_path)?;
    let is_direct_child = model_canon.parent() == Some(hub_canon.as_path());
    let has_models_prefix = model_canon
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.starts_with("models--"));
    if !is_direct_child || !has_models_prefix {
        return Err(CacheError(io::Error::new(
            io::ErrorKind::InvalidInput,
            "refusing to delete path outside Hugging Face hub cache",
        )));
    }
    fs::remove_dir_all(&model_canon)?;
    Ok(())
}

fn inspect_snapshots(snapshots_dir: &Path) -> (usize, Vec<String>) {
    let Ok(entries) = fs::read_dir(snapshots_dir) else {
        return (0, Vec::new());
    };
    let mut count = 0usize;
    let mut files = Vec::new();
    for entry in entries.flatten() {
        if entry.file_type().is_ok_and(|ft| ft.is_dir()) {
            count += 1;
            if files.is_empty()
                && let Ok(inner) = fs::read_dir(entry.path())
            {
                for item in inner.flatten() {
                    if let Some(name) = item.file_name().to_str() {
                        files.push(name.to_owned());
                    }
                }
            }
        }
    }
    (count, files)
}

fn sum_regular_files(root: &Path) -> u64 {
    let mut total = 0u64;
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(meta) = fs::symlink_metadata(entry.path()) else {
                continue;
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.is_file() {
                total = total.saturating_add(meta.len());
            } else if meta.is_dir() {
                stack.push(entry.path());
            }
        }
    }
    total
}

pub fn format_bytes(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    const GB: f64 = MB * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.1} GB", b / GB)
    } else if b >= MB {
        format!("{:.0} MB", b / MB)
    } else if b >= KB {
        format!("{:.0} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_hub(label: &str) -> PathBuf {
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "ligma-hf-cache-{label}-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn seed_model(hub: &Path, cache_name: &str, blob_bytes: usize, snap_file: &str) {
        let model_dir = hub.join(cache_name);
        let blobs = model_dir.join("blobs");
        let snap = model_dir.join("snapshots").join("rev1");
        fs::create_dir_all(&blobs).unwrap();
        fs::create_dir_all(&snap).unwrap();
        fs::write(blobs.join("blob0"), vec![0u8; blob_bytes]).unwrap();
        fs::write(snap.join(snap_file), b"{}").unwrap();
    }

    #[test]
    fn missing_cache_dir_returns_empty() {
        let dir = temp_hub("missing").join("does-not-exist");
        let models = scan_hf_cache(&dir, &BTreeMap::new()).unwrap();
        assert!(models.is_empty());
    }

    #[test]
    fn scans_categorizes_and_applies_overrides() {
        let hub = temp_hub("scan");
        seed_model(
            &hub,
            "models--black-forest-labs--FLUX.2-klein-9b-kv",
            4096,
            "model_index.json",
        );
        seed_model(
            &hub,
            "models--Wan-AI--Wan2.2-TI2V-5B-Diffusers",
            8192,
            "model_index.json",
        );
        seed_model(
            &hub,
            "models--unsloth--Qwen-Image-Edit-2511-GGUF",
            2048,
            "qwen-image-edit-2511-Q4_K_M.gguf",
        );
        seed_model(&hub, "models--Qwen--Qwen3-8B-GGUF", 1024, "qwen3.gguf");

        let models = scan_hf_cache(&hub, &BTreeMap::new()).unwrap();
        assert_eq!(models.len(), 4);

        let by_id: BTreeMap<_, _> = models
            .iter()
            .map(|m| (m.repo_id.as_str(), (m.category, m.size_bytes)))
            .collect();
        assert_eq!(
            by_id["black-forest-labs/FLUX.2-klein-9b-kv"],
            (ModelCategory::ImageGeneration, 4096)
        );
        assert_eq!(
            by_id["Wan-AI/Wan2.2-TI2V-5B-Diffusers"],
            (ModelCategory::VideoGeneration, 8192)
        );
        assert_eq!(
            by_id["unsloth/Qwen-Image-Edit-2511-GGUF"],
            (ModelCategory::ImageGeneration, 2048)
        );
        assert_eq!(
            by_id["Qwen/Qwen3-8B-GGUF"],
            (ModelCategory::LocalInference, 1024)
        );

        let mut overrides = BTreeMap::new();
        overrides.insert("Qwen/Qwen3-8B-GGUF".to_owned(), ModelCategory::Other);
        let overridden = scan_hf_cache(&hub, &overrides).unwrap();
        let qwen = overridden
            .iter()
            .find(|m| m.repo_id == "Qwen/Qwen3-8B-GGUF")
            .unwrap();
        assert_eq!(qwen.category, ModelCategory::Other);

        let _ = fs::remove_dir_all(&hub);
    }

    #[test]
    fn delete_cached_model_removes_valid_entry_and_blocks_outside_paths() {
        let hub = temp_hub("delete");
        seed_model(&hub, "models--Qwen--Qwen3-8B-GGUF", 1024, "qwen3.gguf");
        let target = hub.join("models--Qwen--Qwen3-8B-GGUF");
        assert!(target.is_dir());

        // Must refuse a sibling directory that is not a models-- cache dir.
        let non_model = hub.join("other-dir");
        fs::create_dir_all(&non_model).unwrap();
        assert!(delete_cached_model(&hub, &non_model).is_err());
        assert!(non_model.is_dir());

        // Must refuse parent/unrelated path.
        assert!(delete_cached_model(&hub, &hub).is_err());

        // Deletes valid models-- directory cleanly.
        delete_cached_model(&hub, &target).unwrap();
        assert!(!target.exists());

        let _ = fs::remove_dir_all(&hub);
    }

    #[test]
    fn format_bytes_scales_cleanly() {
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(2048), "2 KB");
        assert_eq!(format_bytes(5 * 1024 * 1024), "5 MB");
        assert_eq!(format_bytes(13_743_895_347), "12.8 GB");
    }
}
