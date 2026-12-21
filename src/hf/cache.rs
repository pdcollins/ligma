//! Local Hugging Face cache scanner and use-case categorization.
//! Always invoke `scan_hf_cache` off the Rune UI thread.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::hf::auth::default_hf_home;
use crate::hf::hub::{self, DownloadSelection};
use crate::project::ModelAdapter;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelCategory {
    LocalInference,
    ImageGeneration,
    VideoGeneration,
    AudioGeneration,
    Other,
}

impl ModelCategory {
    pub const PRIMARY: [ModelCategory; 4] = [
        ModelCategory::LocalInference,
        ModelCategory::ImageGeneration,
        ModelCategory::VideoGeneration,
        ModelCategory::AudioGeneration,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ModelCategory::LocalInference => "Local Inference",
            ModelCategory::ImageGeneration => "Image Generation",
            ModelCategory::VideoGeneration => "Video Generation",
            ModelCategory::AudioGeneration => "Audio Generation",
            ModelCategory::Other => "Other",
        }
    }
}

fn default_supported() -> bool {
    true
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CachedGgufVariant {
    /// Human-readable quant label (e.g. `UD-Q4_K_M`, `Q4_K_M`).
    pub label: String,
    /// Primary `.gguf` relative path (shard 1 for multi-shard GGUFs).
    pub primary_file: String,
    /// All relative file paths belonging to this variant (all shards).
    pub files: Vec<String>,
    /// Summed byte size across all cached shards of this variant.
    pub size_bytes: u64,
    /// True if a multi-shard GGUF is missing one or more expected shards.
    #[serde(default)]
    pub incomplete: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CachedFileEntry {
    pub path: String,
    pub size_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CachedModel {
    pub repo_id: String,
    pub category: ModelCategory,
    pub size_bytes: u64,
    pub snapshot_count: usize,
    #[serde(default)]
    pub path: PathBuf,
    #[serde(default)]
    pub gguf_files: Vec<String>,
    /// Detailed per-variant GGUF metadata (labels, shard lists, exact sizes, shard completeness).
    #[serde(default)]
    pub gguf_variants: Vec<CachedGgufVariant>,
    /// Cached multimodal Vision projector files (`*mmproj*.gguf`) with sizes.
    #[serde(default)]
    pub mmproj_files: Vec<CachedFileEntry>,
    /// Cached weight file relative paths (`.gguf`, `.safetensors`, `.bin`, `.ckpt`, `.pt`) for exact variant matching.
    #[serde(default)]
    pub cached_weight_files: Vec<String>,
    /// Whether ligma has a compatible pipeline adapter or `llama-server` GGUF support for this model.
    #[serde(default = "default_supported")]
    pub supported: bool,
    /// Exact diffusion/audio adapter detected from `model_index.json` / `modular_model_index.json` / `config.json` or repo ID.
    #[serde(default)]
    pub detected_adapter: Option<ModelAdapter>,
    /// All categories this model can serve (e.g., `[VideoGeneration, AudioGeneration]` for `MiniMax-H3` & `LTX-2.x`).
    /// When empty (legacy/synthetic), falls back to `detected_adapter.supported_categories()` or `[category]`.
    #[serde(default)]
    pub supported_categories: Vec<ModelCategory>,
    /// True when unresolved `.incomplete` blobs or missing sharded weights were detected in this cache entry.
    #[serde(default)]
    pub incomplete: bool,
    /// Total bytes occupied by unresolved `.incomplete` partial download blobs in `blobs/`.
    #[serde(default)]
    pub incomplete_bytes: u64,
    /// Number of unresolved `.incomplete` partial download files in `blobs/`.
    #[serde(default)]
    pub incomplete_blob_count: usize,
    /// Persisted download selection (`.ligma-download.json`) from an interrupted download, if any.
    #[serde(default)]
    pub pending_download_selection: Option<DownloadSelection>,
}

impl CachedModel {
    /// Returns true if every weight file in `files` is present in this cached model's snapshots.
    pub fn has_all_weight_files(&self, files: &[String]) -> bool {
        let weight_targets: Vec<&str> = files
            .iter()
            .map(String::as_str)
            .filter(|f| is_weight_file_path(f))
            .collect();
        if weight_targets.is_empty() {
            return !self.incomplete;
        }
        weight_targets.iter().all(|wanted| {
            self.cached_weight_files.iter().any(|c| c == wanted)
                || self.gguf_files.iter().any(|g| g == wanted)
                || self.mmproj_files.iter().any(|m| m.path == *wanted)
                || self
                    .gguf_variants
                    .iter()
                    .any(|v| !v.incomplete && v.files.iter().any(|f| f == wanted))
        })
    }

    /// Returns the display label with size for a cached GGUF file (e.g. `UD-Q4_K_M (35.2 GB)`).
    pub fn format_gguf_option_label(&self, rel_path: &str) -> String {
        if let Some(v) = self
            .gguf_variants
            .iter()
            .find(|v| v.primary_file == rel_path)
        {
            if v.size_bytes > 0 {
                return format!("{} ({})", v.label, format_bytes(v.size_bytes));
            }
            return v.label.clone();
        }
        crate::hf::variants::friendly_gguf_label(rel_path)
    }

    /// Returns all media categories this cached model can serve.
    pub fn effective_categories(&self) -> Vec<ModelCategory> {
        if !self.supported_categories.is_empty() {
            return self.supported_categories.clone();
        }
        if let Some(adapter) = self.detected_adapter {
            let mut cats = adapter.supported_categories(&self.repo_id);
            if !cats.contains(&self.category) {
                cats.insert(0, self.category);
            }
            return cats;
        }
        vec![self.category]
    }

    /// Returns true if this model can be used for `cat` (supports multi-function models like Video+Audio).
    pub fn supports_category(&self, cat: ModelCategory) -> bool {
        if !self.supported_categories.is_empty() {
            return self.supported_categories.contains(&cat);
        }
        if let Some(adapter) = self.detected_adapter
            && adapter.supported_categories(&self.repo_id).contains(&cat)
        {
            return true;
        }
        self.category == cat
    }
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

    // Check audio markers before video markers so V2A Foley models like `tencent/HunyuanVideo-Foley`
    // classify under AudioGeneration rather than VideoGeneration.
    let audio_markers = [
        "foley",
        "mmaudio",
        "stable-audio",
        "stable_audio",
        "audioldm",
        "musicldm",
        "musicgen",
        "audiogen",
        "tangoflux",
        "thinksound",
        "ace-step",
        "ace-music",
        "riffusion",
        "suno/bark",
        "/bark-",
        "bark-small",
        "text-to-audio",
    ];
    if audio_markers.iter().any(|m| lower.contains(m)) || lower.ends_with("/bark") {
        return ModelCategory::AudioGeneration;
    }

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
        "hunyuan-video",
        "minimax-h3",
        "minimax_h3",
        "minimaxh3",
        "mochi",
    ];
    if video_markers.iter().any(|m| lower.contains(m)) {
        return ModelCategory::VideoGeneration;
    }

    let image_markers = [
        "flux",
        "kontext",
        "ideogram",
        "qwen-image",
        "qwen_image",
        "sdxl",
        "realvisxl",
        "juggernaut-xl",
        "juggernautxl",
        "animagine-xl",
        "stable-diffusion",
        "sd3.5",
        "sd35",
        "sd-v1",
        "dreamshaper",
        "realistic_vision",
        "imagen",
        "kolors",
        "auraflow",
        "hidream",
        "z-image",
        "z_image",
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

/// Maps a Hugging Face Diffusers `_class_name` (from `model_index.json` or `diffusers:<Class>`
/// Hub tag) or Transformers `architectures` / `model_type` (from `config.json`) to a supported
/// `(ModelCategory, ModelAdapter)`.
pub fn adapter_from_pipeline_class(class_name: &str) -> Option<(ModelCategory, ModelAdapter)> {
    crate::models::adapter_from_pipeline_class(class_name)
}

/// Strictly matches a repo ID against ligma's supported image, video, and audio model families.
pub fn detect_supported_repo_id(repo_id: &str) -> Option<(ModelCategory, ModelAdapter)> {
    crate::models::detect_supported_repo_id(repo_id)
}

#[derive(Default)]
struct SnapshotMeta {
    pipeline_class: Option<String>,
    config_classes: Vec<String>,
    missing_weights: bool,
    gguf_variants: Vec<CachedGgufVariant>,
    mmproj_files: Vec<CachedFileEntry>,
    cached_weight_files: Vec<String>,
}

fn resolve_cached_model_support(
    repo_id: &str,
    snapshot_files: &[String],
    gguf_files: &[String],
    meta: &SnapshotMeta,
    override_cat: Option<ModelCategory>,
) -> (ModelCategory, bool, Option<ModelAdapter>) {
    // 1. Authoritative Diffusers `model_index.json` `_class_name` — supports custom-named fine-tunes!
    if let Some(ref cls) = meta.pipeline_class {
        if let Some((cat, adapter)) = adapter_from_pipeline_class(cls) {
            return (override_cat.unwrap_or(cat), true, Some(adapter));
        }
        // Fall through to strict repo-ID detection for custom subclasses / `ModularPipeline`
        // (e.g., `MiniMax-H3`, community wrappers) while still rejecting unsupported architectures
        // like AuraFlow or Kandinsky.
        if let Some((cat, adapter)) = detect_supported_repo_id(repo_id) {
            return (override_cat.unwrap_or(cat), true, Some(adapter));
        }
        let fallback_cat = override_cat.unwrap_or_else(|| classify_model(repo_id, snapshot_files));
        return (fallback_cat, false, None);
    }

    // 2. Transformers `config.json` `architectures` / `model_type` (e.g., MusicGen, Bark).
    for cls in &meta.config_classes {
        if let Some((cat, adapter)) = adapter_from_pipeline_class(cls) {
            return (override_cat.unwrap_or(cat), true, Some(adapter));
        }
    }

    // 3. Repo ID matches a known supported non-`model_index.json` family (GGUF diffusion, V2A Foley).
    if let Some((cat, adapter)) = detect_supported_repo_id(repo_id) {
        return (override_cat.unwrap_or(cat), true, Some(adapter));
    }

    // 4. Local GGUF LLM / Vision LLM (`llama-server` runs any GGUF repo).
    if !gguf_files.is_empty() {
        return (
            override_cat.unwrap_or(ModelCategory::LocalInference),
            true,
            None,
        );
    }

    // 5. Unrecognized / incompatible checkpoint (kept visible in HF cache so user can inspect/delete).
    let cat = override_cat.unwrap_or_else(|| classify_model(repo_id, snapshot_files));
    (cat, false, None)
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
        let (snapshot_count, snapshot_files, gguf_files, meta) = inspect_snapshots(&snapshots_dir);
        let (incomplete_blob_count, incomplete_bytes) =
            inspect_incomplete_blobs(&path.join("blobs"));
        let incomplete = incomplete_blob_count > 0 || meta.missing_weights;
        let pending_download_selection = hub::load_pending_download_selection(&path);

        let (_, size_bytes) = collect_model_files(&path);

        let (category, supported, detected_adapter) = resolve_cached_model_support(
            &repo_id,
            &snapshot_files,
            &gguf_files,
            &meta,
            overrides.get(&repo_id).copied(),
        );
        let supported_categories = match detected_adapter {
            Some(adapter) => {
                let mut cats = adapter.supported_categories(&repo_id);
                if !cats.contains(&category) {
                    cats.insert(0, category);
                }
                cats
            }
            None => vec![category],
        };

        models.push(CachedModel {
            repo_id,
            category,
            size_bytes,
            snapshot_count,
            path,
            gguf_files,
            gguf_variants: meta.gguf_variants,
            mmproj_files: meta.mmproj_files,
            cached_weight_files: meta.cached_weight_files,
            supported,
            detected_adapter,
            supported_categories,
            incomplete,
            incomplete_bytes,
            incomplete_blob_count,
            pending_download_selection,
        });
    }

    models.sort_by(|a, b| a.category.cmp(&b.category).then(a.repo_id.cmp(&b.repo_id)));
    Ok(models)
}

/// Safely removes a cached Hugging Face model directory (`models--*`) that is a direct child
/// of `hub_dir`. Refuses paths outside `hub_dir` or without the `models--` prefix.
/// Also prunes any shared blobs under `<hub_dir>/blobs/` that were referenced by the deleted
/// model and are no longer referenced by any remaining cached repo.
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

    let shared_blobs_canon = fs::canonicalize(hub_canon.join("blobs")).ok();
    let candidate_shared: Vec<PathBuf> = match &shared_blobs_canon {
        Some(shared_dir) if shared_dir.is_dir() => {
            let (files, _) = collect_model_files(&model_canon);
            files
                .into_iter()
                .filter(|p| p.starts_with(shared_dir) && p != shared_dir)
                .collect()
        }
        _ => Vec::new(),
    };

    fs::remove_dir_all(&model_canon)?;

    if let Some(shared_dir) = shared_blobs_canon
        && !candidate_shared.is_empty()
    {
        prune_unreferenced_shared_blobs(&hub_canon, &shared_dir, &candidate_shared);
    }
    Ok(())
}

/// Removes a single cached GGUF variant (all its shard files) from `model_path` and prunes
/// any local or hub-shared blobs no longer referenced by other files. If no selectable GGUF
/// weight files remain in the repo afterwards, removes the entire `models--*` cache directory
/// and returns `Ok(true)`; otherwise returns `Ok(false)`.
pub fn delete_cached_gguf_variant(
    hub_dir: &Path,
    model_path: &Path,
    variant_files: &[String],
) -> Result<bool, CacheError> {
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
            "refusing to modify path outside Hugging Face hub cache",
        )));
    }

    let safe_rels: Vec<PathBuf> = variant_files
        .iter()
        .filter_map(|rel| crate::bundle::validate_bundle_rel_path(rel).ok())
        .collect();
    if safe_rels.is_empty() {
        return Ok(false);
    }

    let local_blobs_canon = fs::canonicalize(model_canon.join("blobs")).ok();
    let shared_blobs_canon = fs::canonicalize(hub_canon.join("blobs")).ok();
    let mut candidate_local_blobs: HashSet<PathBuf> = HashSet::new();
    let mut candidate_shared_blobs: Vec<PathBuf> = Vec::new();

    let snapshots_dir = model_canon.join("snapshots");
    if let Ok(snaps) = fs::read_dir(&snapshots_dir) {
        for snap in snaps.flatten() {
            if !snap.file_type().is_ok_and(|ft| ft.is_dir()) {
                continue;
            }
            let snap_root = snap.path();
            for rel in &safe_rels {
                let target = snap_root.join(rel);
                if fs::symlink_metadata(&target).is_err() {
                    continue;
                }
                if let Ok(canon) = fs::canonicalize(&target) {
                    if let Some(ref lb) = local_blobs_canon
                        && canon.starts_with(lb)
                        && canon != *lb
                    {
                        candidate_local_blobs.insert(canon.clone());
                    }
                    if let Some(ref sb) = shared_blobs_canon
                        && canon.starts_with(sb)
                        && canon != *sb
                    {
                        candidate_shared_blobs.push(canon);
                    }
                }
                let _ = fs::remove_file(&target);
                // Clean up now-empty parent subdirectories inside the snapshot.
                let mut parent = target.parent();
                while let Some(dir) = parent {
                    if dir == snap_root || !dir.starts_with(&snap_root) {
                        break;
                    }
                    if fs::remove_dir(dir).is_err() {
                        break;
                    }
                    parent = dir.parent();
                }
            }
        }
    }

    // Check if any selectable GGUF weight files remain across snapshots.
    let mut remaining_ggufs = Vec::new();
    let mut seen_remaining = HashSet::new();
    if let Ok(snaps) = fs::read_dir(&snapshots_dir) {
        for snap in snaps.flatten() {
            if snap.file_type().is_ok_and(|ft| ft.is_dir()) {
                let snap_root = snap.path();
                collect_gguf_entries(
                    &snap_root,
                    &snap_root,
                    &mut seen_remaining,
                    &mut remaining_ggufs,
                );
            }
        }
    }
    if remaining_ggufs.is_empty() {
        delete_cached_model(hub_dir, model_path)?;
        return Ok(true);
    }

    // Prune unreferenced local blobs inside `model_canon/blobs`.
    if !candidate_local_blobs.is_empty() {
        let mut still_referenced = HashSet::new();
        let mut ignored = 0u64;
        collect_canonical_files(&snapshots_dir, &mut still_referenced, &mut ignored);
        for blob in candidate_local_blobs {
            if !still_referenced.contains(&blob) {
                let _ = fs::remove_file(&blob);
            }
        }
    }

    // Prune unreferenced hub-shared blobs.
    if let Some(shared_dir) = shared_blobs_canon
        && !candidate_shared_blobs.is_empty()
    {
        prune_unreferenced_shared_blobs(&hub_canon, &shared_dir, &candidate_shared_blobs);
    }

    Ok(false)
}

/// Removes all `*.incomplete` temporary partial download blobs inside `model_path/blobs/`
/// (plus any stale `.ligma-download.json` tracker) to reclaim disk space from cancelled or
/// interrupted downloads. Completed snapshots and blobs are never touched.
/// Returns `(removed_file_count, freed_bytes)`.
pub fn clean_incomplete_blobs(
    hub_dir: &Path,
    model_path: &Path,
) -> Result<(usize, u64), CacheError> {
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
            "refusing to modify path outside Hugging Face hub cache",
        )));
    }

    let blobs_dir = model_canon.join("blobs");
    let mut removed = 0usize;
    let mut freed = 0u64;
    if let Ok(entries) = fs::read_dir(&blobs_dir) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            if let Some(s) = name.to_str()
                && s.ends_with(".incomplete")
            {
                let sz = entry.metadata().map(|m| m.len()).unwrap_or(0);
                if fs::remove_file(entry.path()).is_ok() {
                    removed += 1;
                    freed = freed.saturating_add(sz);
                }
            }
        }
    }
    let _ = fs::remove_file(model_canon.join(hub::PENDING_DOWNLOAD_FILE));
    Ok((removed, freed))
}

/// Returns `(unresolved_count, unresolved_bytes)` for `.incomplete` blobs whose finished `<etag>`
/// file does NOT exist yet. Interrupted `huggingface_hub` attempts leave behind stale
/// `<etag>.<rand>.incomplete` files even after a subsequent run completes `<etag>` — those
/// superseded temp files must NOT falsely mark a working model as incomplete.
fn inspect_incomplete_blobs(blobs_dir: &Path) -> (usize, u64) {
    let Ok(entries) = fs::read_dir(blobs_dir) else {
        return (0, 0);
    };
    let mut completed = HashSet::<String>::new();
    let mut incomplete_entries = Vec::<(String, u64)>::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(s) = name.to_str() else {
            continue;
        };
        if let Some(prefix) = s.strip_suffix(".incomplete") {
            let etag = prefix.split('.').next().unwrap_or(prefix);
            if !etag.is_empty() {
                let sz = entry.metadata().map(|m| m.len()).unwrap_or(0);
                incomplete_entries.push((etag.to_owned(), sz));
            }
        } else if !s.ends_with(".lock") {
            completed.insert(s.to_owned());
        }
    }
    let mut count = 0usize;
    let mut bytes = 0u64;
    for (etag, sz) in incomplete_entries {
        if !completed.contains(&etag) {
            count += 1;
            bytes = bytes.saturating_add(sz);
        }
    }
    (count, bytes)
}

/// Removes stale `<etag>.*.incomplete` files inside `blobs_dir` whose completed `<etag>` blob
/// already exists (reclaiming gigabytes of orphaned partial downloads after a resume succeeds).
pub fn prune_superseded_incomplete_blobs(blobs_dir: &Path) {
    let Ok(entries) = fs::read_dir(blobs_dir) else {
        return;
    };
    let mut completed = HashSet::<String>::new();
    let mut candidates = Vec::<(String, PathBuf)>::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(s) = name.to_str() else {
            continue;
        };
        if let Some(prefix) = s.strip_suffix(".incomplete") {
            let etag = prefix.split('.').next().unwrap_or(prefix);
            if !etag.is_empty() {
                candidates.push((etag.to_owned(), entry.path()));
            }
        } else if !s.ends_with(".lock") {
            completed.insert(s.to_owned());
        }
    }
    for (etag, path) in candidates {
        if completed.contains(&etag) {
            let _ = fs::remove_file(path);
        }
    }
}

fn snapshot_has_missing_weights(snap_root: &Path) -> bool {
    let weight_subdirs = [
        "transformer",
        "unet",
        "text_encoder",
        "text_encoder_2",
        "vae",
    ];
    for sub in weight_subdirs {
        let dir = snap_root.join(sub);
        if !dir.is_dir() {
            continue;
        }
        // Check sharded safetensors index files for missing shard symlinks/files.
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        let mut has_config = false;
        let mut has_weight_file = false;
        for item in entries.flatten() {
            let name = item.file_name();
            let Some(s) = name.to_str() else {
                continue;
            };
            let lower = s.to_ascii_lowercase();
            if lower == "config.json" {
                has_config = true;
            }
            if lower.ends_with(".safetensors.index.json")
                && let Some(idx_val) = read_json_small(&item.path())
                && let Some(map) = idx_val.get("weight_map").and_then(|v| v.as_object())
            {
                let mut checked = HashSet::new();
                for shard in map.values().filter_map(|v| v.as_str()) {
                    if checked.insert(shard) && !dir.join(shard).exists() {
                        return true;
                    }
                }
            }
            if (lower.ends_with(".safetensors")
                || lower.ends_with(".bin")
                || lower.ends_with(".gguf")
                || lower.ends_with(".pt")
                || lower.ends_with(".ckpt"))
                && item.path().exists()
            {
                has_weight_file = true;
            }
        }
        if has_config && !has_weight_file {
            return true;
        }
    }
    false
}

fn read_json_small(path: &Path) -> Option<serde_json::Value> {
    let meta = fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() > 256 * 1024 {
        return None;
    }
    let raw = fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

fn is_weight_file_path(rel_path: &str) -> bool {
    let lower = rel_path.to_ascii_lowercase();
    lower.ends_with(".gguf")
        || lower.ends_with(".safetensors")
        || lower.ends_with(".bin")
        || lower.ends_with(".ckpt")
        || lower.ends_with(".pt")
        || lower.ends_with(".pth")
}

fn inspect_snapshots(snapshots_dir: &Path) -> (usize, Vec<String>, Vec<String>, SnapshotMeta) {
    let Ok(entries) = fs::read_dir(snapshots_dir) else {
        return (0, Vec::new(), Vec::new(), SnapshotMeta::default());
    };
    let mut count = 0usize;
    let mut files = Vec::new();
    let mut gguf_files = Vec::new();
    let mut seen_gguf = HashSet::new();
    let mut meta = SnapshotMeta::default();

    // Collect every weight file and detailed GGUF/mmproj entry across snapshots.
    let mut weight_file_set: HashSet<String> = HashSet::new();
    let mut mmproj_map: BTreeMap<String, u64> = BTreeMap::new();
    struct GgufGroup {
        parent_dir: String,
        stem: String,
        expected_total: Option<usize>,
        shards: BTreeMap<String, (usize, u64)>,
        seen_canons: HashSet<PathBuf>,
    }
    let mut gguf_groups: BTreeMap<(String, String), GgufGroup> = BTreeMap::new();

    for entry in entries.flatten() {
        if entry.file_type().is_ok_and(|ft| ft.is_dir()) {
            count += 1;
            let snap_root = entry.path();
            if files.is_empty()
                && let Ok(inner) = fs::read_dir(&snap_root)
            {
                for item in inner.flatten() {
                    if let Some(name) = item.file_name().to_str() {
                        files.push(name.to_owned());
                    }
                }
            }
            if meta.pipeline_class.is_none()
                && let Some(val) = read_json_small(&snap_root.join("model_index.json"))
                    .or_else(|| read_json_small(&snap_root.join("modular_model_index.json")))
                && let Some(cls) = val
                    .get("_class_name")
                    .or_else(|| val.get("_blocks_name"))
                    .and_then(|v| v.as_str())
            {
                meta.pipeline_class = Some(cls.to_owned());
            }
            if meta.config_classes.is_empty()
                && let Some(val) = read_json_small(&snap_root.join("config.json"))
            {
                if let Some(archs) = val.get("architectures").and_then(|v| v.as_array()) {
                    for a in archs.iter().filter_map(|v| v.as_str()) {
                        meta.config_classes.push(a.to_owned());
                    }
                }
                if let Some(mt) = val.get("model_type").and_then(|v| v.as_str()) {
                    meta.config_classes.push(mt.to_owned());
                }
            }
            if !meta.missing_weights && snapshot_has_missing_weights(&snap_root) {
                meta.missing_weights = true;
            }
            collect_gguf_entries(&snap_root, &snap_root, &mut seen_gguf, &mut gguf_files);

            // Walk snapshot recursively for weight files, mmproj, and GGUF shard details.
            let mut stack = vec![snap_root.clone()];
            while let Some(dir) = stack.pop() {
                let Ok(rd) = fs::read_dir(&dir) else {
                    continue;
                };
                for item in rd.flatten() {
                    let p = item.path();
                    let Ok(smeta) = fs::symlink_metadata(&p) else {
                        continue;
                    };
                    if smeta.file_type().is_dir() {
                        stack.push(p);
                        continue;
                    }
                    let Ok(rel) = p.strip_prefix(&snap_root) else {
                        continue;
                    };
                    let rel_str = rel.to_string_lossy().replace('\\', "/");
                    if !is_weight_file_path(&rel_str) {
                        continue;
                    }
                    // Verify backing target exists (not a broken symlink).
                    let Ok(canon) = fs::canonicalize(&p) else {
                        continue;
                    };
                    let Ok(tmeta) = fs::metadata(&canon) else {
                        continue;
                    };
                    if !tmeta.is_file() {
                        continue;
                    }
                    let fsize = tmeta.len();
                    weight_file_set.insert(rel_str.clone());

                    let lower = rel_str.to_ascii_lowercase();
                    if lower.ends_with(".gguf") {
                        let (parent_dir, file_name) = match rel_str.rsplit_once('/') {
                            Some((d, n)) => (d, n),
                            None => ("", rel_str.as_str()),
                        };
                        if file_name.to_ascii_lowercase().contains("mmproj") {
                            mmproj_map.entry(rel_str).or_insert(fsize);
                        } else {
                            let (stem, shard_idx, expected_total) =
                                match crate::hf::variants::parse_gguf_shard(file_name) {
                                    Some((s, idx, total)) => (s.to_owned(), idx, Some(total)),
                                    None => {
                                        let s = &file_name[..file_name.len().saturating_sub(5)];
                                        (s.to_owned(), 1, None)
                                    }
                                };
                            let key = (parent_dir.to_owned(), stem.clone());
                            let grp = gguf_groups.entry(key).or_insert_with(|| GgufGroup {
                                parent_dir: parent_dir.to_owned(),
                                stem,
                                expected_total,
                                shards: BTreeMap::new(),
                                seen_canons: HashSet::new(),
                            });
                            if grp.expected_total.is_none() {
                                grp.expected_total = expected_total;
                            }
                            if grp.seen_canons.insert(canon) {
                                grp.shards.insert(rel_str, (shard_idx, fsize));
                            } else {
                                grp.shards.entry(rel_str).or_insert((shard_idx, 0));
                            }
                        }
                    }
                }
            }
        }
    }

    // Build `CachedGgufVariant` list and flag missing GGUF shards.
    let mut gguf_variants: Vec<CachedGgufVariant> = Vec::with_capacity(gguf_groups.len());
    for (_, grp) in gguf_groups {
        let mut shard_list: Vec<(usize, String, u64)> = grp
            .shards
            .into_iter()
            .map(|(path, (idx, sz))| (idx, path, sz))
            .collect();
        shard_list.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        let incomplete_shards = grp.expected_total.is_some_and(|total| {
            total > 1
                && (1..=total).any(|needed| !shard_list.iter().any(|(idx, _, _)| *idx == needed))
        });
        if incomplete_shards {
            meta.missing_weights = true;
        }
        let total_size: u64 = shard_list.iter().map(|s| s.2).sum();
        let files_vec: Vec<String> = shard_list.iter().map(|s| s.1.clone()).collect();
        let primary_file = files_vec.first().cloned().unwrap_or_default();
        let (label, _) = crate::hf::variants::extract_gguf_quant(&grp.stem, &grp.parent_dir);
        gguf_variants.push(CachedGgufVariant {
            label,
            primary_file,
            files: files_vec,
            size_bytes: total_size,
            incomplete: incomplete_shards,
        });
    }
    gguf_variants.sort_by(|a, b| a.size_bytes.cmp(&b.size_bytes).then(a.label.cmp(&b.label)));

    meta.gguf_variants = gguf_variants;
    meta.mmproj_files = mmproj_map
        .into_iter()
        .map(|(path, size_bytes)| CachedFileEntry { path, size_bytes })
        .collect();
    let mut cached_weights: Vec<String> = weight_file_set.into_iter().collect();
    cached_weights.sort();
    meta.cached_weight_files = cached_weights;

    gguf_files.sort();
    (count, files, gguf_files, meta)
}

fn is_selectable_gguf_entry(rel_path: &str) -> bool {
    let lower = rel_path.to_ascii_lowercase();
    if !lower.ends_with(".gguf") {
        return false;
    }
    let file_name = Path::new(&lower)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("");
    if file_name.contains("mmproj") {
        return false;
    }
    // For multi-shard GGUF files (`*-00001-of-00002.gguf`), only expose shard 00001
    // because llama-server automatically loads subsequent shards from the same folder.
    // Slice raw UTF-8 bytes so multi-byte filenames before `-of-` can never panic.
    let bytes = file_name.as_bytes();
    if let Some(idx) = file_name.find("-of-")
        && idx >= 6
    {
        let shard_prefix = &bytes[idx - 6..idx];
        if shard_prefix[0] == b'-'
            && shard_prefix[1..].iter().all(u8::is_ascii_digit)
            && shard_prefix != b"-00001"
        {
            return false;
        }
    }
    true
}

fn collect_gguf_entries(
    snap_root: &Path,
    dir: &Path,
    seen: &mut HashSet<String>,
    out: &mut Vec<String>,
) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        let Ok(meta) = fs::symlink_metadata(&p) else {
            continue;
        };
        if meta.file_type().is_dir() {
            collect_gguf_entries(snap_root, &p, seen, out);
        } else if let Ok(rel) = p.strip_prefix(snap_root) {
            let rel_str = rel.to_string_lossy().replace('\\', "/");
            if is_selectable_gguf_entry(&rel_str) && seen.insert(rel_str.clone()) {
                out.push(rel_str);
            }
        }
    }
}

/// Resolves an absolute `.gguf` file path for `model_id` (either a direct local `.gguf` path
/// or a cached Hugging Face repo under `hub_dir`), optionally matching `preferred_file`.
pub fn resolve_cached_gguf_path(
    hub_dir: &Path,
    model_id: &str,
    preferred_file: Option<&str>,
) -> Option<PathBuf> {
    let trimmed = model_id.trim();
    if trimmed.is_empty() {
        return None;
    }
    let direct = Path::new(trimmed);
    if direct.is_file() {
        return Some(direct.to_path_buf());
    }
    let cache_dir_name = format!("models--{}", trimmed.replace('/', "--"));
    let snapshots_dir = hub_dir.join(cache_dir_name).join("snapshots");
    let entries = fs::read_dir(&snapshots_dir).ok()?;

    let preferred = preferred_file.map(str::trim).filter(|s| !s.is_empty());
    let mut candidates: Vec<(String, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        if !entry.file_type().is_ok_and(|ft| ft.is_dir()) {
            continue;
        }
        let snap_root = entry.path();
        if let Some(pref) = preferred {
            let exact = snap_root.join(pref);
            if exact.exists() {
                return Some(exact);
            }
        }
        let mut seen = HashSet::new();
        let mut found = Vec::new();
        collect_gguf_entries(&snap_root, &snap_root, &mut seen, &mut found);
        for rel in found {
            let full = snap_root.join(&rel);
            if let Some(pref) = preferred
                && (rel == pref || rel.ends_with(pref))
            {
                return Some(full);
            }
            candidates.push((rel, full));
        }
    }
    candidates.sort_by(|a, b| a.0.cmp(&b.0));
    candidates.into_iter().next().map(|(_, p)| p)
}

/// Collects all unique canonical backing files referenced under a model's `blobs/` and
/// `snapshots/` directories, following symlinks (including hub-level shared `hub/blobs/`
/// targets) while deduplicating repeated references across snapshots.
fn collect_model_files(model_dir: &Path) -> (HashSet<PathBuf>, u64) {
    let mut seen = HashSet::new();
    let mut total = 0u64;
    for sub in ["blobs", "snapshots"] {
        collect_canonical_files(&model_dir.join(sub), &mut seen, &mut total);
    }
    (seen, total)
}

fn collect_canonical_files(root: &Path, seen: &mut HashSet<PathBuf>, total: &mut u64) {
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let entry_path = entry.path();
            let Ok(meta) = fs::symlink_metadata(&entry_path) else {
                continue;
            };
            let ft = meta.file_type();
            if ft.is_dir() {
                stack.push(entry_path);
            } else if ft.is_file() || ft.is_symlink() {
                let Ok(canon) = fs::canonicalize(&entry_path) else {
                    continue;
                };
                if seen.contains(&canon) {
                    continue;
                }
                if let Ok(target_meta) = fs::metadata(&canon)
                    && target_meta.is_file()
                {
                    *total = total.saturating_add(target_meta.len());
                    seen.insert(canon);
                }
            }
        }
    }
}

fn prune_unreferenced_shared_blobs(
    hub_canon: &Path,
    shared_blobs_canon: &Path,
    candidates: &[PathBuf],
) {
    let Ok(entries) = fs::read_dir(hub_canon) else {
        return;
    };
    let mut still_referenced = HashSet::new();
    let mut ignored_bytes = 0u64;
    for entry in entries.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if !ft.is_dir() {
            continue;
        }
        let name = entry.file_name();
        if name == "blobs" || name == ".locks" {
            continue;
        }
        let repo_dir = entry.path();
        for sub in ["blobs", "snapshots"] {
            collect_canonical_files(
                &repo_dir.join(sub),
                &mut still_referenced,
                &mut ignored_bytes,
            );
        }
    }

    for blob in candidates {
        if still_referenced.contains(blob) {
            continue;
        }
        if !blob.starts_with(shared_blobs_canon) || blob == shared_blobs_canon {
            continue;
        }
        if fs::remove_file(blob).is_ok()
            && let Some(parent) = blob.parent()
            && parent != shared_blobs_canon
            && parent.starts_with(shared_blobs_canon)
        {
            // Non-recursive: only removes the `<xx>` shard folder if it is now empty.
            let _ = fs::remove_dir(parent);
        }
    }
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
        fs::write(snap.join(snap_file), b"").unwrap();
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

        assert_eq!(
            classify_model("Lightricks/LTX-2.5-Diffusers", &[]),
            ModelCategory::VideoGeneration
        );
        assert_eq!(
            classify_model(
                "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v",
                &[]
            ),
            ModelCategory::VideoGeneration
        );
        assert_eq!(
            classify_model("zai-org/CogVideoX-5b", &[]),
            ModelCategory::VideoGeneration
        );
        assert_eq!(
            classify_model("Tongyi-MAI/Z-Image-Turbo", &[]),
            ModelCategory::ImageGeneration
        );
        assert_eq!(
            classify_model("SG161222/RealVisXL_V5.0", &[]),
            ModelCategory::ImageGeneration
        );
        assert_eq!(
            classify_model("Qwen/Qwen-Image-2.1", &[]),
            ModelCategory::ImageGeneration
        );
        assert_eq!(
            classify_model("HiDream-ai/HiDream-I1-Full", &[]),
            ModelCategory::ImageGeneration
        );
        assert_eq!(
            classify_model("stabilityai/stable-audio-open-1.0", &[]),
            ModelCategory::AudioGeneration
        );
        assert_eq!(
            classify_model("cvssp/audioldm2-large", &[]),
            ModelCategory::AudioGeneration
        );
        assert_eq!(
            classify_model("facebook/musicgen-stereo-medium", &[]),
            ModelCategory::AudioGeneration
        );
        assert_eq!(
            classify_model("hkchengrex/MMAudio", &[]),
            ModelCategory::AudioGeneration
        );
        assert_eq!(
            classify_model("tencent/HunyuanVideo-Foley", &[]),
            ModelCategory::AudioGeneration
        );
        assert_eq!(
            classify_model("declare-lab/TangoFlux", &[]),
            ModelCategory::AudioGeneration
        );
        assert_eq!(
            classify_model("suno/bark-small", &[]),
            ModelCategory::AudioGeneration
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

    #[cfg(unix)]
    #[test]
    fn follows_shared_hub_blob_symlinks_without_double_counting() {
        use std::os::unix::fs::symlink;

        let hub = temp_hub("shared-blobs");
        let shared_shard = hub.join("blobs").join("ec");
        fs::create_dir_all(&shared_shard).unwrap();
        let big_blob = shared_shard.join("ec93f3f7");
        fs::write(&big_blob, vec![7u8; 16_384]).unwrap();

        let model_dir = hub.join("models--black-forest-labs--FLUX.2-klein-9b-kv");
        let repo_blobs = model_dir.join("blobs");
        let snap1 = model_dir.join("snapshots").join("rev1");
        let snap2 = model_dir.join("snapshots").join("rev2");
        fs::create_dir_all(&repo_blobs).unwrap();
        fs::create_dir_all(&snap1).unwrap();
        fs::create_dir_all(&snap2).unwrap();

        // Small regular config blob inside repo blobs + symlinked large weight blob in hub/blobs.
        fs::write(repo_blobs.join("cfg_blob"), vec![1u8; 512]).unwrap();
        symlink("../../blobs/ec/ec93f3f7", repo_blobs.join("weight_blob")).unwrap();
        // Broken symlink must be ignored safely.
        symlink("../../blobs/ec/missing", repo_blobs.join("broken_blob")).unwrap();

        // Two snapshots both pointing to the same repo blobs must not double-count.
        symlink("../../blobs/cfg_blob", snap1.join("model_index.json")).unwrap();
        symlink(
            "../../blobs/weight_blob",
            snap1.join("transformer.safetensors"),
        )
        .unwrap();
        symlink(
            "../../blobs/weight_blob",
            snap2.join("transformer.safetensors"),
        )
        .unwrap();

        let models = scan_hf_cache(&hub, &BTreeMap::new()).unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].repo_id, "black-forest-labs/FLUX.2-klein-9b-kv");
        assert_eq!(models[0].category, ModelCategory::ImageGeneration);
        assert_eq!(models[0].snapshot_count, 2);
        assert_eq!(models[0].size_bytes, 16_384 + 512);

        let _ = fs::remove_dir_all(&hub);
    }

    #[cfg(unix)]
    #[test]
    fn delete_cached_model_prunes_unreferenced_shared_blobs_only() {
        use std::os::unix::fs::symlink;

        let hub = temp_hub("delete-shared");
        let shard_a = hub.join("blobs").join("aa");
        let shard_shared = hub.join("blobs").join("bb");
        fs::create_dir_all(&shard_a).unwrap();
        fs::create_dir_all(&shard_shared).unwrap();
        let only_a = shard_a.join("aa1111");
        let shared_ab = shard_shared.join("bb2222");
        fs::write(&only_a, vec![0u8; 4096]).unwrap();
        fs::write(&shared_ab, vec![0u8; 8192]).unwrap();

        let model_a = hub.join("models--org--model-a");
        let model_b = hub.join("models--org--model-b");
        fs::create_dir_all(model_a.join("blobs")).unwrap();
        fs::create_dir_all(model_b.join("blobs")).unwrap();
        symlink("../../blobs/aa/aa1111", model_a.join("blobs/unique")).unwrap();
        symlink("../../blobs/bb/bb2222", model_a.join("blobs/shared")).unwrap();
        symlink("../../blobs/bb/bb2222", model_b.join("blobs/shared")).unwrap();

        delete_cached_model(&hub, &model_a).unwrap();

        assert!(!model_a.exists());
        assert!(
            !only_a.exists(),
            "unreferenced shared blob should be pruned"
        );
        assert!(!shard_a.exists(), "empty shard folder should be pruned");
        assert!(
            shared_ab.exists(),
            "shared blob still referenced by model-b must be preserved"
        );
        assert!(model_b.exists());

        let _ = fs::remove_dir_all(&hub);
    }

    #[test]
    fn inspects_model_index_and_config_for_finetunes_and_unsupported_models() {
        let hub = temp_hub("support-inspect");

        // 1. Custom-named SDXL fine-tune with no "sdxl" in repo name -> detected via model_index.json!
        let ft_snap = hub
            .join("models--studio--CyberPortraitV5")
            .join("snapshots")
            .join("rev1");
        fs::create_dir_all(&ft_snap).unwrap();
        fs::write(
            ft_snap.join("model_index.json"),
            r#"{"_class_name": "StableDiffusionXLPipeline"}"#,
        )
        .unwrap();

        // 2. Unsupported diffusers architecture -> supported = false
        let aura_snap = hub
            .join("models--fal--AuraFlow-v0.3")
            .join("snapshots")
            .join("rev1");
        fs::create_dir_all(&aura_snap).unwrap();
        fs::write(
            aura_snap.join("model_index.json"),
            r#"{"_class_name": "AuraFlowPipeline"}"#,
        )
        .unwrap();

        // 3. Transformers audio model detected via config.json (even with custom name)
        let mg_snap = hub
            .join("models--custom--ambient-composer")
            .join("snapshots")
            .join("rev1");
        fs::create_dir_all(&mg_snap).unwrap();
        fs::write(
            mg_snap.join("config.json"),
            r#"{"architectures": ["MusicgenForConditionalGeneration"], "model_type": "musicgen"}"#,
        )
        .unwrap();

        // 4. Local GGUF LLM -> supported = true
        let gguf_snap = hub
            .join("models--org--MyLocalLLM-GGUF")
            .join("snapshots")
            .join("rev1");
        fs::create_dir_all(&gguf_snap).unwrap();
        fs::write(gguf_snap.join("model-Q4_K_M.gguf"), b"gguf").unwrap();

        // 5. Non-GGUF safetensors LLM / Whisper -> supported = false
        let whisper_snap = hub
            .join("models--openai--whisper-large-v3")
            .join("snapshots")
            .join("rev1");
        fs::create_dir_all(&whisper_snap).unwrap();
        fs::write(
            whisper_snap.join("config.json"),
            r#"{"architectures": ["WhisperForConditionalGeneration"], "model_type": "whisper"}"#,
        )
        .unwrap();

        let models = scan_hf_cache(&hub, &BTreeMap::new()).unwrap();
        let by_id = |id: &str| models.iter().find(|m| m.repo_id == id).unwrap();

        let ft = by_id("studio/CyberPortraitV5");
        assert!(ft.supported);
        assert_eq!(ft.category, ModelCategory::ImageGeneration);
        assert_eq!(ft.detected_adapter, Some(ModelAdapter::Sdxl));

        let aura = by_id("fal/AuraFlow-v0.3");
        assert!(!aura.supported);
        assert_eq!(aura.detected_adapter, None);

        let mg = by_id("custom/ambient-composer");
        assert!(mg.supported);
        assert_eq!(mg.category, ModelCategory::AudioGeneration);
        assert_eq!(mg.detected_adapter, Some(ModelAdapter::MusicGen));

        let llm = by_id("org/MyLocalLLM-GGUF");
        assert!(llm.supported);
        assert_eq!(llm.category, ModelCategory::LocalInference);

        let wh = by_id("openai/whisper-large-v3");
        assert!(!wh.supported);

        // 6. Partial download with `.incomplete` blob or missing shard -> incomplete = true!
        let partial_root = hub.join("models--black-forest-labs--FLUX.2-klein-4B");
        let partial_blobs = partial_root.join("blobs");
        let partial_snap = partial_root.join("snapshots").join("rev1");
        fs::create_dir_all(&partial_blobs).unwrap();
        fs::create_dir_all(partial_snap.join("transformer")).unwrap();
        fs::write(partial_blobs.join("abc123.incomplete"), b"partial").unwrap();
        fs::write(
            partial_snap.join("model_index.json"),
            r#"{"_class_name": "Flux2KleinPipeline"}"#,
        )
        .unwrap();
        fs::write(partial_snap.join("transformer/config.json"), r#"{}"#).unwrap();

        let models2 = scan_hf_cache(&hub, &BTreeMap::new()).unwrap();
        let klein = models2
            .iter()
            .find(|m| m.repo_id == "black-forest-labs/FLUX.2-klein-4B")
            .unwrap();
        assert!(klein.supported);
        assert!(klein.incomplete);

        // Once the finished blob & weight file arrive, stale `.incomplete` siblings must NOT
        // keep flagging the model as incomplete!
        fs::write(partial_blobs.join("abc123"), b"complete-weight").unwrap();
        fs::write(
            partial_snap.join("transformer/diffusion_pytorch_model.safetensors"),
            b"complete-weight",
        )
        .unwrap();
        let models3 = scan_hf_cache(&hub, &BTreeMap::new()).unwrap();
        let klein_done = models3
            .iter()
            .find(|m| m.repo_id == "black-forest-labs/FLUX.2-klein-4B")
            .unwrap();
        assert!(klein_done.supported);
        assert!(!klein_done.incomplete);

        prune_superseded_incomplete_blobs(&partial_blobs);
        assert!(!partial_blobs.join("abc123.incomplete").exists());
        assert!(partial_blobs.join("abc123").exists());

        // 7. ModularPipeline (`modular_model_index.json`) multi-capability Video+Audio detection!
        let h3_snap = hub
            .join("models--MiniMaxAI--MiniMax-H3")
            .join("snapshots")
            .join("rev1");
        fs::create_dir_all(&h3_snap).unwrap();
        fs::write(
            h3_snap.join("modular_model_index.json"),
            r#"{"_class_name": "MiniMaxH3ModularPipeline", "_blocks_name": "MiniMaxH3Blocks"}"#,
        )
        .unwrap();
        let models4 = scan_hf_cache(&hub, &BTreeMap::new()).unwrap();
        let h3 = models4
            .iter()
            .find(|m| m.repo_id == "MiniMaxAI/MiniMax-H3")
            .unwrap();
        assert!(h3.supported);
        assert_eq!(h3.detected_adapter, Some(ModelAdapter::MiniMaxH3));
        assert!(h3.supports_category(ModelCategory::VideoGeneration));
        assert!(h3.supports_category(ModelCategory::AudioGeneration));
        assert!(!h3.supports_category(ModelCategory::ImageGeneration));

        let _ = fs::remove_dir_all(&hub);
    }

    #[test]
    fn scans_gguf_variants_detects_missing_shards_and_deletes_single_variant() {
        let hub = temp_hub("gguf-variants");
        let model_dir = hub.join("models--huihui-ai--Huihui-Qwen4-35B-A3B-abliterated-GGUF");
        let snap = model_dir.join("snapshots").join("rev1");
        let q4_dir = snap.join("UD-Q4_K_M");
        fs::create_dir_all(&q4_dir).unwrap();
        // Complete 2-shard UD-Q4_K_M + single-file Q8_0 + mmproj
        fs::write(
            q4_dir.join("model-UD-Q4_K_M-00001-of-00002.gguf"),
            vec![1u8; 4096],
        )
        .unwrap();
        fs::write(
            q4_dir.join("model-UD-Q4_K_M-00002-of-00002.gguf"),
            vec![2u8; 2048],
        )
        .unwrap();
        fs::write(snap.join("model-Q8_0.gguf"), vec![3u8; 8192]).unwrap();
        fs::write(snap.join("mmproj-BF16.gguf"), vec![4u8; 1024]).unwrap();

        let models = scan_hf_cache(&hub, &BTreeMap::new()).unwrap();
        assert_eq!(models.len(), 1);
        let m = &models[0];
        assert!(!m.incomplete);
        assert_eq!(m.gguf_variants.len(), 2);
        assert_eq!(m.mmproj_files.len(), 1);
        assert_eq!(m.mmproj_files[0].size_bytes, 1024);

        let q4 = m
            .gguf_variants
            .iter()
            .find(|v| v.label == "UD-Q4_K_M")
            .unwrap();
        assert_eq!(q4.size_bytes, 6144);
        assert_eq!(q4.files.len(), 2);
        assert!(!q4.incomplete);
        assert!(m.has_all_weight_files(&q4.files));

        // Delete ONLY UD-Q4_K_M: repo stays alive with Q8_0 intact!
        let removed_repo = delete_cached_gguf_variant(&hub, &model_dir, &q4.files).unwrap();
        assert!(!removed_repo);
        assert!(!q4_dir.exists());

        let models2 = scan_hf_cache(&hub, &BTreeMap::new()).unwrap();
        assert_eq!(models2.len(), 1);
        assert_eq!(models2[0].gguf_variants.len(), 1);
        assert_eq!(models2[0].gguf_variants[0].label, "Q8_0");

        // Add a broken 1-of-2 shard -> incomplete must flip to true!
        fs::write(
            snap.join("model-UD-Q5_K_M-00001-of-00002.gguf"),
            vec![5u8; 512],
        )
        .unwrap();
        let models3 = scan_hf_cache(&hub, &BTreeMap::new()).unwrap();
        assert!(models3[0].incomplete);
        let q5 = models3[0]
            .gguf_variants
            .iter()
            .find(|v| v.label == "UD-Q5_K_M")
            .unwrap();
        assert!(q5.incomplete);

        // Deleting the last remaining variants removes the entire repo folder cleanly.
        let all_remaining: Vec<String> = models3[0]
            .gguf_variants
            .iter()
            .flat_map(|v| v.files.clone())
            .collect();
        let removed_all = delete_cached_gguf_variant(&hub, &model_dir, &all_remaining).unwrap();
        assert!(removed_all);
        assert!(!model_dir.exists());

        let _ = fs::remove_dir_all(&hub);
    }

    #[test]
    fn tracks_incomplete_blob_bytes_persisted_selection_and_cleans_partial_blobs() {
        let hub = temp_hub("incomplete-clean");
        let model_dir = hub.join("models--huihui-ai--Huihui-Qwen4-35B-A3B-abliterated-GGUF");
        let blobs = model_dir.join("blobs");
        let snap = model_dir.join("snapshots").join("rev1");
        fs::create_dir_all(&blobs).unwrap();
        fs::create_dir_all(&snap).unwrap();

        fs::write(
            snap.join("model-UD-Q4_K_M-00002-of-00002.gguf"),
            vec![1u8; 4096],
        )
        .unwrap();
        fs::write(blobs.join("partial1.abc.incomplete"), vec![2u8; 8192]).unwrap();
        fs::write(blobs.join("partial2.def.incomplete"), vec![3u8; 2048]).unwrap();

        let sel = DownloadSelection::Files {
            variant_label: "UD-Q4_K_M".to_owned(),
            files: vec![
                "model-UD-Q4_K_M-00001-of-00002.gguf".to_owned(),
                "model-UD-Q4_K_M-00002-of-00002.gguf".to_owned(),
            ],
            exclude_globs: Vec::new(),
            total_bytes: Some(12_288),
        };
        // Persist `.ligma-download.json` directly into `model_dir` (since temp_hub is our hub root).
        fs::write(
            model_dir.join(hub::PENDING_DOWNLOAD_FILE),
            serde_json::to_string_pretty(&sel).unwrap(),
        )
        .unwrap();

        let models = scan_hf_cache(&hub, &BTreeMap::new()).unwrap();
        assert_eq!(models.len(), 1);
        let m = &models[0];
        assert!(m.incomplete);
        assert_eq!(m.incomplete_blob_count, 2);
        assert_eq!(m.incomplete_bytes, 10_240);
        assert_eq!(m.pending_download_selection.as_ref(), Some(&sel));

        // Cleaning partial blobs removes `.incomplete` files & tracker without touching snapshots.
        let (removed, freed) = clean_incomplete_blobs(&hub, &model_dir).unwrap();
        assert_eq!(removed, 2);
        assert_eq!(freed, 10_240);
        assert!(snap.join("model-UD-Q4_K_M-00002-of-00002.gguf").exists());

        let models2 = scan_hf_cache(&hub, &BTreeMap::new()).unwrap();
        assert_eq!(models2[0].incomplete_blob_count, 0);
        assert_eq!(models2[0].incomplete_bytes, 0);
        assert!(models2[0].pending_download_selection.is_none());
        // Still flagged incomplete because shard 1 of 2 is missing!
        assert!(models2[0].incomplete);

        let _ = fs::remove_dir_all(&hub);
    }
}
