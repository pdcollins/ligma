//! Portable, pure-Rust project & execution job bundle format (`.ligma-bundle`).
//!
//! Wire format:
//! - 16-byte magic header: `LIGMA_BUNDLE_V1\n`
//! - 8-byte little-endian `u64`: UTF-8 JSON `BundleManifest` byte length
//! - `BundleManifest` JSON bytes
//! - Concatenated raw file payloads in exact `manifest.files` order (verified by size + FNV-1a 64)
//!
//! Used both for exporting/importing self-contained projects across machines and for
//! streaming minimal work-item job payloads (config + referenced assets) between LAN client and server.

use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Component, Path, PathBuf};

use crate::project::{Project, ProjectHandle, SystemConfig};
use crate::queue::PlannedStep;

pub const BUNDLE_MAGIC: &[u8; 16] = b"LIGMA_BUNDLE_V1\n";
pub const BUNDLE_VERSION: u32 = 1;
const MAX_MANIFEST_BYTES: u64 = 64 * 1024 * 1024; // 64 MiB safety ceiling for manifest JSON
const MAX_JOB_BUNDLE_EXTRACTED_BYTES: u64 = 2 * 1024 * 1024 * 1024; // 2 GiB cap for untrusted LAN jobs
const MAX_PROJECT_BUNDLE_EXTRACTED_BYTES: u64 = 64 * 1024 * 1024 * 1024; // 64 GiB cap for local project exports

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BundleKind {
    Project,
    Job,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleFileEntry {
    pub rel_path: String,
    pub size_bytes: u64,
    pub fnv1a_64: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JobBundleSpec {
    pub project_name: String,
    pub client_name: String,
    pub system: SystemConfig,
    pub steps: Vec<PlannedStep>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BundleManifest {
    pub version: u32,
    pub kind: BundleKind,
    pub project_name: String,
    #[serde(default)]
    pub project: Option<Project>,
    #[serde(default)]
    pub job: Option<JobBundleSpec>,
    #[serde(default)]
    pub files: Vec<BundleFileEntry>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BundleSummary {
    pub file_count: usize,
    pub total_bytes: u64,
}

#[derive(Debug)]
pub enum BundleError {
    Io(io::Error),
    Json(serde_json::Error),
    InvalidMagic,
    UnsupportedVersion(u32),
    UnexpectedKind {
        expected: BundleKind,
        got: BundleKind,
    },
    ManifestTooLarge(u64),
    PayloadTooLarge(u64),
    MissingPayload(&'static str),
    UnsafePath(String),
    ChecksumMismatch {
        rel_path: String,
        expected: u64,
        actual: u64,
    },
    Project(String),
}

impl fmt::Display for BundleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BundleError::Io(e) => write!(f, "bundle I/O error: {e}"),
            BundleError::Json(e) => write!(f, "bundle manifest JSON error: {e}"),
            BundleError::InvalidMagic => write!(f, "not a valid ligma bundle (invalid magic)"),
            BundleError::UnsupportedVersion(v) => write!(f, "unsupported bundle version {v}"),
            BundleError::UnexpectedKind { expected, got } => {
                write!(f, "expected {expected:?} bundle, got {got:?}")
            }
            BundleError::ManifestTooLarge(n) => write!(f, "bundle manifest too large ({n} bytes)"),
            BundleError::PayloadTooLarge(n) => {
                write!(f, "bundle extracted payload exceeds limit ({n} bytes)")
            }
            BundleError::MissingPayload(field) => {
                write!(f, "bundle manifest missing required `{field}` payload")
            }
            BundleError::UnsafePath(p) => write!(f, "unsafe relative path in bundle: `{p}`"),
            BundleError::ChecksumMismatch {
                rel_path,
                expected,
                actual,
            } => write!(
                f,
                "checksum mismatch for `{rel_path}` (expected {expected:#018x}, got {actual:#018x})"
            ),
            BundleError::Project(e) => write!(f, "project error: {e}"),
        }
    }
}

impl std::error::Error for BundleError {}

impl From<io::Error> for BundleError {
    fn from(e: io::Error) -> Self {
        BundleError::Io(e)
    }
}

impl From<serde_json::Error> for BundleError {
    fn from(e: serde_json::Error) -> Self {
        BundleError::Json(e)
    }
}

/// Validates that a bundle entry path is strictly relative, normalized, and cannot escape `dest_dir`.
pub fn validate_bundle_rel_path(rel: &str) -> Result<PathBuf, BundleError> {
    if rel.is_empty()
        || rel.contains('\0')
        || rel.contains('\\')
        || (rel.len() >= 2 && rel.as_bytes()[1] == b':')
    {
        return Err(BundleError::UnsafePath(rel.to_owned()));
    }
    let path = Path::new(rel);
    if path.is_absolute() {
        return Err(BundleError::UnsafePath(rel.to_owned()));
    }
    let mut clean = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Normal(part) => clean.push(part),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(BundleError::UnsafePath(rel.to_owned()));
            }
        }
    }
    if clean.as_os_str().is_empty() {
        return Err(BundleError::UnsafePath(rel.to_owned()));
    }
    Ok(clean)
}

/// Validates an untrusted model ID or Hugging Face repo identifier received over LAN or from
/// a bundle archive. Rejects absolute paths, traversal, backslashes, NUL bytes, and flag-like
/// leading dashes.
pub fn validate_untrusted_model_id(raw: &str) -> Result<(), BundleError> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.starts_with('-')
        || trimmed.starts_with('~')
        || trimmed.starts_with('/')
        || trimmed.contains("..")
        || trimmed.contains('\\')
        || trimmed.contains('\0')
        || (trimmed.len() >= 2 && trimmed.as_bytes()[1] == b':')
        || Path::new(trimmed).is_absolute()
    {
        return Err(BundleError::UnsafePath(raw.to_owned()));
    }
    Ok(())
}

fn hash_and_size_file(path: &Path) -> io::Result<(u64, u64)> {
    let mut file = File::open(path)?;
    let mut buf = [0u8; 64 * 1024];
    let mut size = 0u64;
    let mut hash = crate::project::FNV1A_64_OFFSET_BASIS;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        size = size.saturating_add(n as u64);
        hash = crate::project::fnv1a_64_update(hash, &buf[..n]);
    }
    Ok((size, hash))
}

fn write_bundle<W: Write>(
    mut writer: W,
    manifest: &BundleManifest,
    file_sources: &[PathBuf],
) -> Result<BundleSummary, BundleError> {
    let manifest_bytes = serde_json::to_vec(manifest)?;
    writer.write_all(BUNDLE_MAGIC)?;
    writer.write_all(&(manifest_bytes.len() as u64).to_le_bytes())?;
    writer.write_all(&manifest_bytes)?;

    let mut total_bytes = (BUNDLE_MAGIC.len() + 8 + manifest_bytes.len()) as u64;
    let mut buf = [0u8; 64 * 1024];

    for (entry, src_path) in manifest.files.iter().zip(file_sources.iter()) {
        let mut src = File::open(src_path)?;
        let mut copied = 0u64;
        loop {
            let n = src.read(&mut buf)?;
            if n == 0 {
                break;
            }
            writer.write_all(&buf[..n])?;
            copied = copied.saturating_add(n as u64);
        }
        if copied != entry.size_bytes {
            return Err(BundleError::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "file `{}` changed size during bundling (expected {}, wrote {copied})",
                    entry.rel_path, entry.size_bytes
                ),
            )));
        }
        total_bytes = total_bytes.saturating_add(copied);
    }
    writer.flush()?;

    Ok(BundleSummary {
        file_count: manifest.files.len(),
        total_bytes,
    })
}

fn read_bundle_manifest<R: Read>(
    reader: &mut R,
    expected_kind: BundleKind,
) -> Result<BundleManifest, BundleError> {
    let mut magic = [0u8; 16];
    reader.read_exact(&mut magic)?;
    if &magic != BUNDLE_MAGIC {
        return Err(BundleError::InvalidMagic);
    }

    let mut len_buf = [0u8; 8];
    reader.read_exact(&mut len_buf)?;
    let manifest_len = u64::from_le_bytes(len_buf);
    if manifest_len > MAX_MANIFEST_BYTES {
        return Err(BundleError::ManifestTooLarge(manifest_len));
    }

    let mut manifest_bytes = Vec::with_capacity((manifest_len as usize).min(65_536));
    reader
        .by_ref()
        .take(manifest_len)
        .read_to_end(&mut manifest_bytes)?;
    if manifest_bytes.len() as u64 != manifest_len {
        return Err(BundleError::Io(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "truncated bundle manifest",
        )));
    }
    let manifest: BundleManifest = serde_json::from_slice(&manifest_bytes)?;

    if manifest.version != BUNDLE_VERSION {
        return Err(BundleError::UnsupportedVersion(manifest.version));
    }
    if manifest.kind != expected_kind {
        return Err(BundleError::UnexpectedKind {
            expected: expected_kind,
            got: manifest.kind,
        });
    }

    let max_bytes = match expected_kind {
        BundleKind::Job => MAX_JOB_BUNDLE_EXTRACTED_BYTES,
        BundleKind::Project => MAX_PROJECT_BUNDLE_EXTRACTED_BYTES,
    };

    // Validate cumulative size and every relative path before writing any files to disk.
    let mut total_declared: u64 = 0;
    for entry in &manifest.files {
        validate_bundle_rel_path(&entry.rel_path)?;
        total_declared = total_declared.saturating_add(entry.size_bytes);
        if total_declared > max_bytes {
            return Err(BundleError::PayloadTooLarge(total_declared));
        }
    }

    Ok(manifest)
}

fn extract_bundle_files<R: Read>(
    reader: &mut R,
    files: &[BundleFileEntry],
    dest_dir: &Path,
) -> Result<(), BundleError> {
    fs::create_dir_all(dest_dir)?;

    let mut buf = [0u8; 64 * 1024];
    for entry in files {
        let safe_rel = validate_bundle_rel_path(&entry.rel_path)?;
        // Reject any pre-existing symlink along the target path prefix to prevent symlink traversal.
        let mut prefix = dest_dir.to_path_buf();
        for comp in safe_rel.components() {
            prefix.push(comp);
            if let Ok(meta) = fs::symlink_metadata(&prefix)
                && meta.file_type().is_symlink()
            {
                return Err(BundleError::UnsafePath(entry.rel_path.clone()));
            }
        }
        let out_path = dest_dir.join(&safe_rel);
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }

        let mut out_file = BufWriter::new(File::create(&out_path)?);
        let mut remaining = entry.size_bytes;
        let mut hash = crate::project::FNV1A_64_OFFSET_BASIS;

        while remaining > 0 {
            let to_read = (remaining as usize).min(buf.len());
            reader.read_exact(&mut buf[..to_read])?;
            hash = crate::project::fnv1a_64_update(hash, &buf[..to_read]);
            out_file.write_all(&buf[..to_read])?;
            remaining -= to_read as u64;
        }
        out_file.flush()?;

        if hash != entry.fnv1a_64 {
            let _ = fs::remove_file(&out_path);
            return Err(BundleError::ChecksumMismatch {
                rel_path: entry.rel_path.clone(),
                expected: entry.fnv1a_64,
                actual: hash,
            });
        }
    }

    Ok(())
}

fn collect_relative_files_in_dir(project_root: &Path, sub_dir: &str, out: &mut BTreeSet<String>) {
    let entries = crate::project::list_relative_files_with_sizes(project_root, sub_dir);
    for (rel, _) in entries {
        out.insert(rel);
    }
}

/// Packs an entire `Project` (`project.json` + `assets/` + `prompts/`, and optionally `outputs/`)
/// into a portable `.ligma-bundle` archive at `output_path`.
pub fn pack_project_bundle(
    project_root: &Path,
    project: &Project,
    output_path: &Path,
    include_outputs: bool,
) -> Result<BundleSummary, BundleError> {
    let mut rel_paths = BTreeSet::new();
    collect_relative_files_in_dir(project_root, &project.assets_dir, &mut rel_paths);
    collect_relative_files_in_dir(project_root, &project.prompts_dir, &mut rel_paths);
    // Always include `.provenance/` blobs referenced by live work items and queued snapshots so
    // exported projects stay 100% self-contained even when outputs are omitted or source assets
    // were removed from `assets/`.
    for blob_path in project.collect_active_item_provenance_blobs() {
        if validate_bundle_rel_path(&blob_path).is_ok() && project_root.join(&blob_path).is_file() {
            rel_paths.insert(blob_path);
        }
    }
    if include_outputs {
        collect_relative_files_in_dir(project_root, &project.output_dir, &mut rel_paths);
        // Include live content-addressed provenance blobs so restored outputs remain
        // 100% self-contained on any machine even if source assets were deleted before export.
        for rec in &project.output_history {
            for blob in &rec.provenance_blobs {
                if validate_bundle_rel_path(&blob.blob_path).is_ok()
                    && project_root.join(&blob.blob_path).is_file()
                {
                    rel_paths.insert(blob.blob_path.clone());
                }
            }
        }
    }

    let mut entries = Vec::with_capacity(rel_paths.len());
    let mut sources = Vec::with_capacity(rel_paths.len());
    for rel in rel_paths {
        let safe = validate_bundle_rel_path(&rel)?;
        let abs = project_root.join(&safe);
        if abs.is_file() {
            let (size_bytes, fnv1a_64) = hash_and_size_file(&abs)?;
            entries.push(BundleFileEntry {
                rel_path: rel,
                size_bytes,
                fnv1a_64,
            });
            sources.push(abs);
        }
    }

    let manifest = BundleManifest {
        version: BUNDLE_VERSION,
        kind: BundleKind::Project,
        project_name: project.name.clone(),
        project: Some(project.clone()),
        job: None,
        files: entries,
    };

    if let Some(parent) = output_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let file_name = output_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("export.ligma-bundle");
    static BUNDLE_TEMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = BUNDLE_TEMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp_path =
        output_path.with_file_name(format!(".{file_name}.tmp.{}.{seq}", std::process::id()));
    let summary = {
        let file = File::create(&tmp_path)?;
        match write_bundle(BufWriter::new(file), &manifest, &sources) {
            Ok(s) => s,
            Err(err) => {
                let _ = fs::remove_file(&tmp_path);
                return Err(err);
            }
        }
    };
    if let Err(err) = fs::rename(&tmp_path, output_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(BundleError::Io(err));
    }
    Ok(summary)
}

/// Unpacks a portable `.ligma-bundle` project archive into `dest_dir` and saves a validated
/// `project.json`, returning the loaded `ProjectHandle`.
pub fn unpack_project_bundle(
    bundle_path: &Path,
    dest_dir: &Path,
) -> Result<ProjectHandle, BundleError> {
    let mut reader = BufReader::new(File::open(bundle_path)?);
    let manifest = read_bundle_manifest(&mut reader, BundleKind::Project)?;
    let mut project = manifest
        .project
        .ok_or(BundleError::MissingPayload("project"))?;

    // Sanitize untrusted external binary overrides and item configs BEFORE writing any files.
    project.system.sanitize_untrusted_binaries();
    let sanitize_item = |item: &mut crate::project::WorkItem| {
        item.tuning.post_process.sanitize();
        if item.kind == crate::project::WorkItemKind::VideoConcat {
            item.tuning.concat.sanitize();
        }
        if item.kind == crate::project::WorkItemKind::LoraTrain {
            item.tuning.lora_train.sanitize();
        }
        if item.kind == crate::project::WorkItemKind::CharacterDataset {
            item.tuning.character_dataset.sanitize();
        }
        if item.kind == crate::project::WorkItemKind::Story {
            item.tuning.story.sanitize();
        }
    };
    for item in &mut project.work_items {
        sanitize_item(item);
    }
    for q in &mut project.queued_items {
        sanitize_item(&mut q.item);
        for snap in &mut q.upstream_snapshots {
            sanitize_item(snap);
        }
    }
    // Validate relative directories and paths BEFORE extracting any archive files to disk.
    project
        .validate()
        .map_err(|e| BundleError::Project(e.to_string()))?;

    extract_bundle_files(&mut reader, &manifest.files, dest_dir)?;

    fs::create_dir_all(dest_dir.join(&project.output_dir))?;
    fs::create_dir_all(dest_dir.join(&project.assets_dir))?;
    fs::create_dir_all(dest_dir.join(&project.prompts_dir))?;

    let handle = ProjectHandle {
        root: dest_dir.to_path_buf(),
        project,
    };
    handle
        .project
        .save(&handle.root)
        .map_err(|e| BundleError::Project(e.to_string()))?;
    Ok(handle)
}

/// Packs a minimal execution job bundle (`SystemConfig` + `PlannedStep`s + only the referenced
/// asset files, prompt files, and existing upstream outputs required by the planned steps).
pub fn pack_job_bundle_to_writer<W: Write>(
    project_root: &Path,
    spec: &JobBundleSpec,
    writer: W,
) -> Result<BundleSummary, BundleError> {
    let mut rel_paths = BTreeSet::new();
    let mut skip_backups: std::collections::BTreeMap<String, String> =
        std::collections::BTreeMap::new();
    let planned_ids: BTreeSet<&str> = spec.steps.iter().map(|s| s.item.id.as_str()).collect();

    for step in &spec.steps {
        if let Some(pf) = &step.item.prompt_file
            && !pf.trim().is_empty()
        {
            rel_paths.insert(pf.trim().to_owned());
        }
        if step.item.is_video_post_process() {
            let pp = &step.item.tuning.post_process;
            if let Some(lut) = &pp.polish.lut_path
                && !lut.trim().is_empty()
            {
                rel_paths.insert(lut.trim().to_owned());
            }
            if pp.upscale.enabled
                && pp.upscale.engine == crate::project::UpscaleEngine::CustomSpandrel
                && let Some(repo) = pp.upscale.custom_model_repo.as_deref()
                && crate::project::is_local_weight_file_path(repo)
            {
                rel_paths.insert(repo.trim().to_owned());
            }
        }
        // Include any project-relative local `.safetensors` LoRA files referenced in `tuning.loras`
        // (such as LoRAs trained by a prior `+LoRA` work item in this project).
        for lora in step.item.tuning.effective_loras() {
            let repo = lora.repo_id.trim();
            if crate::project::is_local_weight_file_path(repo)
                && validate_bundle_rel_path(repo).is_ok()
                && project_root.join(repo).is_file()
            {
                rel_paths.insert(repo.to_owned());
            }
        }
        if let Some(existing) = &step.skip_unchanged_output
            && !existing.trim().is_empty()
        {
            let existing_rel = existing.trim().to_owned();
            if let Some(backup) = &step.skip_unchanged_backup
                && !backup.trim().is_empty()
            {
                skip_backups.insert(existing_rel.clone(), backup.trim().to_owned());
            }
            rel_paths.insert(existing_rel);
        }
        for inp in step
            .resolved_inputs
            .iter()
            .chain(step.audio_resolved_inputs.iter())
        {
            // Include every static input file, plus any upstream output not produced or
            // already staged via `skip_unchanged_output` by an earlier step in this batch.
            let include = match &inp.from_work_item {
                None => true,
                Some(upstream_id) => !planned_ids.contains(upstream_id.as_str()),
            };
            if include && !inp.path.trim().is_empty() {
                rel_paths.insert(inp.path.trim().to_owned());
            }
        }
    }

    let mut entries = Vec::with_capacity(rel_paths.len());
    let mut sources = Vec::with_capacity(rel_paths.len());
    for rel in rel_paths {
        let safe = validate_bundle_rel_path(&rel)?;
        let primary_abs = project_root.join(&safe);
        let abs = if primary_abs.is_file() {
            primary_abs
        } else if let Some(backup_rel) = skip_backups.get(&rel)
            && let Ok(safe_backup) = validate_bundle_rel_path(backup_rel)
            && project_root.join(&safe_backup).is_file()
        {
            project_root.join(&safe_backup)
        } else {
            return Err(BundleError::Io(io::Error::new(
                io::ErrorKind::NotFound,
                format!("missing required job bundle input file `{rel}`"),
            )));
        };
        let (size_bytes, fnv1a_64) = hash_and_size_file(&abs)?;
        entries.push(BundleFileEntry {
            rel_path: rel,
            size_bytes,
            fnv1a_64,
        });
        sources.push(abs);
    }

    let manifest = BundleManifest {
        version: BUNDLE_VERSION,
        kind: BundleKind::Job,
        project_name: spec.project_name.clone(),
        project: None,
        job: Some(spec.clone()),
        files: entries,
    };

    write_bundle(writer, &manifest, &sources)
}

/// Convenience helper that packs a job bundle to a temporary file on disk (streaming-safe for
/// large multi-megabyte reference images or video clips without doubling memory).
pub fn pack_job_bundle_to_file(
    project_root: &Path,
    spec: &JobBundleSpec,
    out_file_path: &Path,
) -> Result<BundleSummary, BundleError> {
    if let Some(parent) = out_file_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let file = File::create(out_file_path)?;
    pack_job_bundle_to_writer(project_root, spec, BufWriter::new(file))
}

/// Unpacks a streamed job bundle into `dest_dir` and returns the validated `JobBundleSpec`.
pub fn unpack_job_bundle_from_reader<R: Read>(
    mut reader: R,
    dest_dir: &Path,
) -> Result<JobBundleSpec, BundleError> {
    let manifest = read_bundle_manifest(&mut reader, BundleKind::Job)?;
    let mut job = manifest.job.ok_or(BundleError::MissingPayload("job"))?;

    // Validate every path inside `job.steps` so untrusted LAN clients cannot read or write
    // files outside `dest_dir` via `Path::join` with absolute or `..` segments.
    for step in &mut job.steps {
        validate_bundle_rel_path(&step.item.output_path)?;
        if let Some(pf) = &step.item.prompt_file
            && !pf.trim().is_empty()
        {
            validate_bundle_rel_path(pf)?;
        }
        if let Some(existing) = &step.skip_unchanged_output
            && !existing.trim().is_empty()
        {
            validate_bundle_rel_path(existing)?;
        }
        if let Some(backup) = &step.skip_unchanged_backup
            && !backup.trim().is_empty()
        {
            validate_bundle_rel_path(backup)?;
        }
        if !step.item.model_id.trim().is_empty() {
            validate_untrusted_model_id(&step.item.model_id)?;
        }
        if !step.item.audio.model_id.trim().is_empty() {
            validate_untrusted_model_id(&step.item.audio.model_id)?;
        }
        if step.item.kind == crate::project::WorkItemKind::VideoConcat {
            step.item.tuning.concat.sanitize();
        }
        if step.item.kind == crate::project::WorkItemKind::LoraTrain {
            step.item.tuning.lora_train.sanitize();
        }
        if step.item.kind == crate::project::WorkItemKind::CharacterDataset {
            step.item.tuning.character_dataset.sanitize();
        }
        if step.item.kind == crate::project::WorkItemKind::Story {
            step.item.tuning.story.sanitize();
        }
        if step.item.is_video_post_process() {
            step.item.tuning.post_process.sanitize();
            if let Some(repo) = step
                .item
                .tuning
                .post_process
                .upscale
                .custom_model_repo
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                && !crate::project::is_local_weight_file_path(repo)
            {
                validate_untrusted_model_id(repo)?;
            }
        }
        crate::project::validate_work_item_paths(&step.item)
            .map_err(|e| BundleError::Project(e.to_string()))?;
        // Validate optional non-local HF repo IDs from untrusted LAN clients.
        for key in ["ip_adapter_repo", "ip_adapter_image_encoder"] {
            if let Some(val) = step
                .item
                .tuning
                .extra
                .get(key)
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                && !crate::project::is_local_weight_file_path(val)
            {
                validate_untrusted_model_id(val)?;
            }
        }
        for inp in step
            .resolved_inputs
            .iter()
            .chain(step.audio_resolved_inputs.iter())
        {
            validate_bundle_rel_path(&inp.path)?;
        }
        for lora in step.item.tuning.effective_loras() {
            let repo = lora.repo_id.trim();
            if !repo.is_empty() && !crate::project::is_local_weight_file_path(repo) {
                validate_untrusted_model_id(repo)?;
            }
        }
    }
    if !job.system.local_llm.model_id.trim().is_empty() {
        validate_untrusted_model_id(&job.system.local_llm.model_id)?;
    }
    if let Some(gf) = job.system.local_llm.gguf_file.as_deref()
        && !gf.trim().is_empty()
    {
        validate_bundle_rel_path(gf)?;
    }
    if !job.system.vision_llm.model_id.trim().is_empty() {
        validate_untrusted_model_id(&job.system.vision_llm.model_id)?;
    }
    if let Some(gf) = job.system.vision_llm.gguf_file.as_deref()
        && !gf.trim().is_empty()
    {
        validate_bundle_rel_path(gf)?;
    }
    if let Some(mf) = job.system.vision_llm.mmproj_file.as_deref()
        && !mf.trim().is_empty()
    {
        validate_bundle_rel_path(mf)?;
    }
    job.system.sanitize_untrusted_binaries();

    extract_bundle_files(&mut reader, &manifest.files, dest_dir)?;

    fs::create_dir_all(dest_dir.join("outputs"))?;
    Ok(job)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::project::{InputRole, ModelAdapter, WorkInput, WorkItem};
    use crate::queue::plan_execution;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "ligma-bundle-test-{label}-{}-{n}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn project_bundle_round_trip_preserves_assets_prompts_and_outputs() {
        let src = temp_dir("proj-src");
        let dst = temp_dir("proj-dst");
        let bundle_file = src.join("export.ligma-bundle");

        let mut handle = Project::create(&src.join("proj"), "Bundle Demo".to_owned()).unwrap();
        fs::write(handle.root.join("assets/ref.png"), b"PNGDATA-1234").unwrap();
        fs::write(handle.root.join("prompts/style.txt"), b"editorial lighting").unwrap();
        fs::write(handle.root.join("outputs/img-001.png"), b"OUTDATA-5678").unwrap();

        let mut wi = WorkItem::new_image("img-001", "Hero");
        wi.inputs.push(WorkInput::AssetFile {
            path: "assets/ref.png".to_owned(),
            role: InputRole::Reference,
        });
        handle.project.work_items = vec![wi];
        handle.project.save(&handle.root).unwrap();

        let summary =
            pack_project_bundle(&handle.root, &handle.project, &bundle_file, true).unwrap();
        assert_eq!(summary.file_count, 3);
        assert!(bundle_file.is_file());

        let imported = unpack_project_bundle(&bundle_file, &dst.join("imported")).unwrap();
        assert_eq!(imported.project.name, "Bundle Demo");
        assert_eq!(imported.project.work_items.len(), 1);
        assert_eq!(
            fs::read(imported.root.join("assets/ref.png")).unwrap(),
            b"PNGDATA-1234"
        );
        assert_eq!(
            fs::read(imported.root.join("prompts/style.txt")).unwrap(),
            b"editorial lighting"
        );
        assert_eq!(
            fs::read(imported.root.join("outputs/img-001.png")).unwrap(),
            b"OUTDATA-5678"
        );

        let _ = fs::remove_dir_all(&src);
        let _ = fs::remove_dir_all(&dst);
    }

    #[test]
    fn job_bundle_includes_only_referenced_inputs_and_unpacks_cleanly() {
        let src = temp_dir("job-src");
        let dst = temp_dir("job-dst");

        let mut handle = Project::create(&src.join("proj"), "LAN Job".to_owned()).unwrap();
        fs::write(handle.root.join("assets/used.png"), b"USED-ASSET").unwrap();
        fs::write(handle.root.join("assets/unused.png"), b"UNUSED-ASSET").unwrap();

        let mut wi = WorkItem::new_image("img-1", "Shot 1");
        wi.adapter = ModelAdapter::Mock;
        wi.inputs.push(WorkInput::AssetFile {
            path: "assets/used.png".to_owned(),
            role: InputRole::Reference,
        });
        handle.project.work_items = vec![wi];
        let steps =
            plan_execution(&handle.project.work_items, &["img-1".to_owned()], true).unwrap();

        let spec = JobBundleSpec {
            project_name: handle.project.name.clone(),
            client_name: "laptop".to_owned(),
            system: handle.project.system.clone(),
            steps,
        };

        let mut bytes = Vec::new();
        let summary = pack_job_bundle_to_writer(&handle.root, &spec, &mut bytes).unwrap();
        assert_eq!(summary.file_count, 1);

        let unpacked = unpack_job_bundle_from_reader(bytes.as_slice(), &dst).unwrap();
        assert_eq!(unpacked.project_name, "LAN Job");
        assert_eq!(unpacked.client_name, "laptop");
        assert_eq!(unpacked.steps.len(), 1);
        assert_eq!(
            fs::read(dst.join("assets/used.png")).unwrap(),
            b"USED-ASSET"
        );
        assert!(!dst.join("assets/unused.png").exists());

        let _ = fs::remove_dir_all(&src);
        let _ = fs::remove_dir_all(&dst);
    }

    #[test]
    fn rejects_path_traversal_and_corrupted_checksum() {
        assert!(matches!(
            validate_bundle_rel_path("../etc/passwd"),
            Err(BundleError::UnsafePath(_))
        ));
        assert!(matches!(
            validate_bundle_rel_path("/abs/path.png"),
            Err(BundleError::UnsafePath(_))
        ));
        assert!(matches!(
            validate_bundle_rel_path("assets\\bad.png"),
            Err(BundleError::UnsafePath(_))
        ));

        // Corrupt a single payload byte and verify FNV-1a checksum catches it.
        let src = temp_dir("corrupt-src");
        let dst = temp_dir("corrupt-dst");
        let handle = Project::create(&src.join("proj"), "Corrupt Test".to_owned()).unwrap();
        fs::write(handle.root.join("assets/a.bin"), b"ABCDEFGH").unwrap();
        let bundle_path = src.join("test.ligma-bundle");
        pack_project_bundle(&handle.root, &handle.project, &bundle_path, false).unwrap();

        let mut raw = fs::read(&bundle_path).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xff;
        fs::write(&bundle_path, &raw).unwrap();

        let err = unpack_project_bundle(&bundle_path, &dst).unwrap_err();
        assert!(matches!(err, BundleError::ChecksumMismatch { .. }));

        let _ = fs::remove_dir_all(&src);
        let _ = fs::remove_dir_all(&dst);
    }

    #[test]
    fn project_bundle_preserves_provenance_blobs_for_restore_after_asset_delete() {
        let src = temp_dir("prov-bundle-src");
        let dst = temp_dir("prov-bundle-dst");

        let mut handle = Project::create(&src.join("proj"), "Portable Restore".to_owned()).unwrap();
        fs::write(handle.root.join("assets/ref.png"), b"SAVED-REF-BYTES").unwrap();
        fs::write(handle.root.join("outputs/out.png"), b"OUT-BYTES").unwrap();

        let mut wi = crate::project::WorkItem::new_image("img-1", "Styled Shot");
        wi.output_path = "outputs/out.png".to_owned();
        wi.inputs.push(crate::project::WorkInput::AssetFile {
            path: "assets/ref.png".to_owned(),
            role: crate::project::InputRole::Reference,
        });
        let blobs = crate::project::archive_provenance_inputs(
            &handle.root,
            &[("assets/ref.png".to_owned(), None)],
        );
        let rec = handle.project.record_output_with_provenance(
            "outputs/out.png".to_owned(),
            9,
            wi,
            Vec::new(),
            blobs,
        );

        // Delete the asset & work item BEFORE exporting the bundle.
        fs::remove_file(handle.root.join("assets/ref.png")).unwrap();
        handle.project.work_items.clear();
        handle.project.save(&handle.root).unwrap();

        let bundle_path = src.join("portable.ligma-bundle");
        pack_project_bundle(&handle.root, &handle.project, &bundle_path, true).unwrap();

        let mut imported = unpack_project_bundle(&bundle_path, &dst).unwrap();
        assert!(!imported.root.join("assets/ref.png").exists());

        let outcome = imported
            .project
            .restore_single_work_item_from_record(&rec.id, Some(&imported.root))
            .unwrap();
        assert_eq!(outcome.restored_files, vec!["assets/ref.png".to_owned()]);
        assert_eq!(
            fs::read(imported.root.join("assets/ref.png")).unwrap(),
            b"SAVED-REF-BYTES"
        );

        let _ = fs::remove_dir_all(&src);
        let _ = fs::remove_dir_all(&dst);
    }

    #[test]
    fn project_bundle_without_outputs_still_packs_live_work_item_preserved_refs() {
        let src = temp_dir("prov-live-bundle-src");
        let dst = temp_dir("prov-live-bundle-dst");

        let mut handle =
            Project::create(&src.join("proj"), "Live Preserved Ref".to_owned()).unwrap();
        fs::write(handle.root.join("assets/cat.png"), b"CAT-REF-DATA").unwrap();
        let blob_rel =
            crate::project::archive_work_item_input_to_provenance(&handle.root, "assets/cat.png")
                .unwrap()
                .unwrap();
        fs::remove_file(handle.root.join("assets/cat.png")).unwrap();

        let mut wi = crate::project::WorkItem::new_image("img-1", "Cat");
        wi.inputs.push(crate::project::WorkInput::AssetFile {
            path: blob_rel.clone(),
            role: crate::project::InputRole::Reference,
        });
        handle.project.work_items.push(wi);
        handle.project.save(&handle.root).unwrap();

        let bundle_path = src.join("no-outputs.ligma-bundle");
        pack_project_bundle(&handle.root, &handle.project, &bundle_path, false).unwrap();

        let imported = unpack_project_bundle(&bundle_path, &dst).unwrap();
        assert_eq!(
            fs::read(imported.root.join(&blob_rel)).unwrap(),
            b"CAT-REF-DATA"
        );

        let _ = fs::remove_dir_all(&src);
        let _ = fs::remove_dir_all(&dst);
    }

    #[test]
    fn job_bundle_uses_skip_unchanged_backup_when_output_deleted_mid_bundle() {
        let src = temp_dir("skip-backup-src");
        let dst = temp_dir("skip-backup-dst");

        let mut handle = Project::create(&src.join("proj"), "Skip Backup").unwrap();
        handle.project.system.skip_existing_outputs = true;
        fs::write(handle.root.join("outputs/base_r2.png"), b"BASE-R2-BYTES").unwrap();

        let mut wi1 = crate::project::WorkItem::new_image("img-1", "Base");
        wi1.output_path = "outputs/base.png".to_owned();
        let mut wi2 = crate::project::WorkItem::new_video("vid-1", "Clip");
        wi2.inputs.push(crate::project::WorkInput::WorkItemOutput {
            work_item_id: "img-1".to_owned(),
            role: crate::project::InputRole::FirstFrame,
        });
        let mut produced_wi1 = wi1.clone();
        produced_wi1.output_path = "outputs/base_r2.png".to_owned();
        handle.project.record_output(
            "outputs/base_r2.png".to_owned(),
            13,
            produced_wi1,
            Vec::new(),
        );
        handle.project.work_items = vec![wi1, wi2];

        let mut steps = crate::queue::plan_execution_with_history(
            &handle.project.work_items,
            &handle.project.output_history,
            &["vid-1".to_owned()],
            true,
        )
        .unwrap();
        crate::queue::annotate_unchanged_steps(
            &handle.root,
            &handle.project.output_history,
            &handle.project.system,
            &mut steps,
        );
        crate::project::freeze_step_static_inputs_to_provenance(&handle.root, &mut steps);
        assert!(steps[0].skip_unchanged_backup.is_some());

        // Delete `outputs/base_r2.png` BEFORE packing the bundle -> must succeed via backup!
        fs::remove_file(handle.root.join("outputs/base_r2.png")).unwrap();

        let spec = JobBundleSpec {
            project_name: handle.project.name.clone(),
            client_name: "laptop".to_owned(),
            system: handle.project.system.clone(),
            steps,
        };
        let bundle_path = src.join("job.ligma-bundle");
        pack_job_bundle_to_file(&handle.root, &spec, &bundle_path).unwrap();

        let unpacked =
            unpack_job_bundle_from_reader(File::open(&bundle_path).unwrap(), &dst).unwrap();
        assert_eq!(unpacked.steps.len(), 2);
        assert_eq!(
            fs::read(dst.join("outputs/base_r2.png")).unwrap(),
            b"BASE-R2-BYTES"
        );

        let _ = fs::remove_dir_all(&src);
        let _ = fs::remove_dir_all(&dst);
    }

    #[test]
    fn job_bundle_packs_post_process_lut_and_local_spandrel_weight_and_ignores_stale_lut() {
        let src = temp_dir("pp-bundle-src");
        let dst = temp_dir("pp-bundle-dst");

        let mut handle = Project::create(&src.join("proj"), "PP Bundle".to_owned()).unwrap();
        fs::write(handle.root.join("assets/src.mp4"), b"MP4-BYTES").unwrap();
        fs::write(handle.root.join("assets/film.cube"), b"LUT_3D_SIZE 2\n").unwrap();
        fs::write(
            handle.root.join("assets/custom_sr.safetensors"),
            b"SR-WEIGHT",
        )
        .unwrap();

        let mut pp = crate::project::WorkItem::new_video_post_process("post-1", "Enhance");
        pp.inputs.push(crate::project::WorkInput::AssetFile {
            path: "assets/src.mp4".to_owned(),
            role: crate::project::InputRole::VideoClip,
        });
        pp.tuning.post_process.upscale.enabled = true;
        pp.tuning.post_process.upscale.engine = crate::project::UpscaleEngine::CustomSpandrel;
        pp.tuning.post_process.upscale.custom_model_repo =
            Some("assets/custom_sr.safetensors".to_owned());
        pp.tuning.post_process.polish.lut_path = Some("assets/film.cube".to_owned());

        // Non-VPP item with stale missing lut_path must NOT fail packing!
        let mut img = crate::project::WorkItem::new_image("img-1", "Shot");
        img.tuning.post_process.polish.lut_path = Some("assets/deleted_stale.cube".to_owned());

        handle.project.work_items = vec![pp, img];
        let steps = crate::queue::plan_execution(
            &handle.project.work_items,
            &["post-1".to_owned(), "img-1".to_owned()],
            true,
        )
        .unwrap();

        let spec = JobBundleSpec {
            project_name: handle.project.name.clone(),
            client_name: "laptop".to_owned(),
            system: handle.project.system.clone(),
            steps,
        };
        let mut buf = Vec::new();
        pack_job_bundle_to_writer(&handle.root, &spec, &mut buf).unwrap();
        let unpacked = unpack_job_bundle_from_reader(buf.as_slice(), &dst).unwrap();
        assert_eq!(unpacked.steps.len(), 2);
        assert_eq!(
            fs::read(dst.join("assets/film.cube")).unwrap(),
            b"LUT_3D_SIZE 2\n"
        );
        assert_eq!(
            fs::read(dst.join("assets/custom_sr.safetensors")).unwrap(),
            b"SR-WEIGHT"
        );

        let _ = fs::remove_dir_all(&src);
        let _ = fs::remove_dir_all(&dst);
    }

    #[cfg(unix)]
    #[test]
    fn extract_bundle_files_rejects_existing_symlink_prefix() {
        use std::os::unix::fs::symlink;

        let dir = temp_dir("symlink-reject");
        let outside = temp_dir("symlink-outside");
        fs::create_dir_all(&dir).unwrap();
        fs::create_dir_all(&outside).unwrap();
        let link_assets = dir.join("assets");
        symlink(&outside, &link_assets).unwrap();

        let payload = b"evil-overwrite";
        let files = vec![BundleFileEntry {
            rel_path: "assets/pwn.png".to_owned(),
            size_bytes: payload.len() as u64,
            fnv1a_64: crate::project::fnv1a_64_update(
                crate::project::FNV1A_64_OFFSET_BASIS,
                payload,
            ),
        }];
        let err = extract_bundle_files(&mut payload.as_slice(), &files, &dir).unwrap_err();
        assert!(matches!(err, BundleError::UnsafePath(_)), "got: {err:?}");
        assert!(!outside.join("pwn.png").exists());

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&outside);
    }
}
