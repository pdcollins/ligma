//! Content-addressed `.provenance/` vault for immutable input snapshots and output records.

use super::{
    PROVENANCE_EPOCH, PROVENANCE_LOCK, Project, QueuedWorkItem, SystemConfig, TEMP_COUNTER,
    WorkInput, WorkItem, bump_provenance_epoch, is_uuid_v4_str, new_uuid_v4,
    validate_relative_path,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io;
use std::path::Path;
use std::sync::atomic::Ordering;

fn copy_to_provenance_atomic(
    project_root: &Path,
    src_abs: &Path,
    blob_abs: &Path,
    hex_tag: &str,
) -> io::Result<()> {
    let prov_dir = project_root.join(PROVENANCE_DIR);
    fs::create_dir_all(&prov_dir)?;
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_abs = prov_dir.join(format!(".tmp-{}-{seq}-{hex_tag}", std::process::id()));
    if let Err(err) = fs::copy(src_abs, &tmp_abs) {
        let _ = fs::remove_file(&tmp_abs);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp_abs, blob_abs) {
        let _ = fs::remove_file(&tmp_abs);
        if !blob_abs.is_file() {
            return Err(err);
        }
    }
    Ok(())
}

pub const PROVENANCE_DIR: &str = ".provenance";

/// Content-addressed backup of an input file (reference asset, upstream output, or prompt file)
/// captured when an output was produced so restoring from that output always recovers all
/// inputs even if the original asset or upstream output was later deleted or replaced.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProvenanceBlob {
    pub original_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_record_id: Option<String>,
    pub blob_path: String,
    pub size_bytes: u64,
}

/// Summary returned when restoring work item(s) from an `OutputRecord`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RestoreOutcome {
    pub restored_work_item_ids: Vec<String>,
    pub restored_files: Vec<String>,
    pub missing_files: Vec<String>,
}

/// Immutable provenance bundle recorded alongside every generated output file.
/// Anchored by immutable UUIDs (`id`, `work_item_id`) so the user can freely rename
/// the output file (`path`) or modify/delete the original work item without losing
/// one-click restore of the entire producing work item chain.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OutputRecord {
    pub id: String,
    pub work_item_id: String,
    pub work_item_name: String,
    /// User-editable display label shown in the Outputs list, Work Item Output row,
    /// Preview header, References, and Export filename suggestions. Decoupled from the
    /// immutable provenance `work_item_name` and on-disk `path`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub display_name: String,
    pub path: String,
    pub created_unix_secs: u64,
    pub size_bytes: u64,
    pub work_item_snapshot: WorkItem,
    pub upstream_snapshots: Vec<WorkItem>,
    pub system_snapshot: Option<SystemConfig>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub provenance_blobs: Vec<ProvenanceBlob>,
}

impl OutputRecord {
    /// Returns `true` when this output relied on an upstream work-item chain (captured upstream
    /// snapshots or any `WorkInput::WorkItemOutput` input reference).
    pub fn has_work_item_chain(&self) -> bool {
        !self.upstream_snapshots.is_empty()
            || self
                .work_item_snapshot
                .inputs
                .iter()
                .chain(self.work_item_snapshot.audio.inputs.iter())
                .any(|inp| matches!(inp, WorkInput::WorkItemOutput { .. }))
    }

    /// Computes a clean fallback display name for legacy v5 `OutputRecord`s that have an empty
    /// `display_name`. Uses a custom (non-UUID) filename stem when the user previously renamed
    /// the file on disk; otherwise uses `work_item_name`.
    pub fn effective_display_name(&self) -> String {
        let trimmed = self.display_name.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
        let stem = Path::new(&self.path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        if !stem.is_empty() && !is_uuid_v4_str(stem) {
            return stem.to_owned();
        }
        let wi_name = self.work_item_name.trim();
        if !wi_name.is_empty() {
            return wi_name.to_owned();
        }
        Path::new(&self.path)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(&self.path)
            .to_owned()
    }
}

impl Default for OutputRecord {
    fn default() -> Self {
        Self {
            id: new_uuid_v4(),
            work_item_id: String::new(),
            work_item_name: String::new(),
            display_name: String::new(),
            path: String::new(),
            created_unix_secs: 0,
            size_bytes: 0,
            work_item_snapshot: WorkItem::default(),
            upstream_snapshots: Vec::new(),
            system_snapshot: None,
            provenance_blobs: Vec::new(),
        }
    }
}

/// Returns `true` when `rel_path` points to a content-addressed preserved file in `.provenance/`.
pub fn is_preserved_input_path(rel_path: &str) -> bool {
    rel_path.starts_with(".provenance/")
}

/// Extracts a human-readable filename for any work-item input path. For preserved blobs named
/// `.provenance/<hex16>__<filename>`, strips the content-hash prefix and returns `<filename>`.
pub fn display_name_for_input_path(rel_path: &str) -> &str {
    let fname = Path::new(rel_path)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(rel_path);
    if is_preserved_input_path(rel_path)
        && let Some((prefix, rest)) = fname.split_once("__")
        && prefix.len() >= 16
        && prefix.bytes().all(|b| b.is_ascii_hexdigit())
        && !rest.is_empty()
    {
        return rest;
    }
    fname
}

fn sanitize_preserved_filename(raw_name: &str) -> String {
    let path = Path::new(raw_name);
    let ext: String = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| {
            e.chars()
                .filter(|c| c.is_ascii_alphanumeric())
                .map(|c| c.to_ascii_lowercase())
                .take(12)
                .collect()
        })
        .unwrap_or_default();
    let stem_raw = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("reference");
    let mut stem: String = stem_raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect();
    while stem.contains("..") {
        stem = stem.replace("..", "_");
    }
    let stem = stem.trim_matches(|c| c == '.' || c == '_');
    let truncated: String = if stem.is_empty() {
        "reference".to_owned()
    } else {
        stem.chars().take(72).collect()
    };
    if ext.is_empty() {
        truncated
    } else {
        format!("{truncated}.{ext}")
    }
}

/// Snapshots a project-relative reference file into `<project_root>/.provenance/<sha256_16>__<name>`
/// so it stays immutably attached to a work item even if the original asset/output is deleted or
/// edited externally. Idempotent if `rel_path` is already inside `.provenance/`.
pub fn archive_work_item_input_to_provenance(
    project_root: &Path,
    rel_path: &str,
) -> io::Result<Option<String>> {
    if validate_relative_path("work_item_ref_source", rel_path).is_err() {
        return Ok(None);
    }
    let abs = project_root.join(rel_path);
    if !abs.is_file() {
        return Ok(None);
    }
    if is_preserved_input_path(rel_path) {
        return Ok(Some(rel_path.to_owned()));
    }
    let (hex, _) = crate::hf::auth::sha256_file_hex(&abs)?;
    let short_hex = &hex[..hex.len().min(16)];
    let safe_name = sanitize_preserved_filename(display_name_for_input_path(rel_path));
    let blob_rel = format!("{PROVENANCE_DIR}/{short_hex}__{safe_name}");
    let blob_abs = project_root.join(&blob_rel);
    let _guard = PROVENANCE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    PROVENANCE_EPOCH.fetch_add(1, Ordering::SeqCst);
    if !blob_abs.is_file() {
        copy_to_provenance_atomic(project_root, &abs, &blob_abs, short_hex)?;
    }
    Ok(Some(blob_rel))
}

/// Copies a single project-relative file into the content-addressed `<project_root>/.provenance/`
/// vault (keyed by SHA-256 + extension) if not already archived, returning its `ProvenanceBlob`.
pub fn archive_file_to_provenance(
    project_root: &Path,
    rel_path: &str,
    output_record_id: Option<String>,
) -> io::Result<Option<ProvenanceBlob>> {
    if validate_relative_path("provenance_source", rel_path).is_err() {
        return Ok(None);
    }
    let abs = project_root.join(rel_path);
    if !abs.is_file() {
        return Ok(None);
    }
    // If the input already resides in `.provenance/`, reuse it directly without duplicating bytes.
    if is_preserved_input_path(rel_path) {
        let size_bytes = fs::metadata(&abs)?.len();
        PROVENANCE_EPOCH.fetch_add(1, Ordering::SeqCst);
        return Ok(Some(ProvenanceBlob {
            original_path: rel_path.to_owned(),
            output_record_id,
            blob_path: rel_path.to_owned(),
            size_bytes,
        }));
    }
    let (hex, size_bytes) = crate::hf::auth::sha256_file_hex(&abs)?;
    let ext: String = Path::new(rel_path)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| {
            e.chars()
                .filter(|c| c.is_ascii_alphanumeric())
                .map(|c| c.to_ascii_lowercase())
                .collect()
        })
        .unwrap_or_default();
    let blob_rel = if ext.is_empty() {
        format!("{PROVENANCE_DIR}/{hex}")
    } else {
        format!("{PROVENANCE_DIR}/{hex}.{ext}")
    };
    let blob_abs = project_root.join(&blob_rel);
    let _guard = PROVENANCE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    PROVENANCE_EPOCH.fetch_add(1, Ordering::SeqCst);
    if !blob_abs.is_file() {
        copy_to_provenance_atomic(project_root, &abs, &blob_abs, &hex)?;
    }
    Ok(Some(ProvenanceBlob {
        original_path: rel_path.to_owned(),
        output_record_id,
        blob_path: blob_rel,
        size_bytes,
    }))
}

/// Archives all unique `(rel_path, optional_output_record_id)` input files into `.provenance/`.
/// Safe to call on a background worker thread; unreadable or missing files are skipped gracefully.
pub fn archive_provenance_inputs(
    project_root: &Path,
    sources: &[(String, Option<String>)],
) -> Vec<ProvenanceBlob> {
    let mut seen: HashSet<(String, Option<String>)> = HashSet::new();
    let mut blobs = Vec::new();
    for (rel, rec_id) in sources {
        if rel.trim().is_empty() || !seen.insert((rel.clone(), rec_id.clone())) {
            continue;
        }
        if let Ok(Some(blob)) = archive_file_to_provenance(project_root, rel, rec_id.clone()) {
            blobs.push(blob);
        }
    }
    blobs
}

/// Deletes any files in `<project_root>/.provenance/` that are not in `live_blobs`,
/// removing `.provenance/` itself when empty. Serialized against concurrent archive writes and
/// skips in-progress `.tmp-*` files. When `expected_epoch` is `Some(e)` and the provenance epoch
/// has advanced since the GC pass was scheduled, aborts cleanly without deleting anything.
pub fn prune_provenance_blobs_except_with_epoch(
    project_root: &Path,
    live_blobs: &HashSet<String>,
    expected_epoch: Option<u64>,
) -> usize {
    let _guard = PROVENANCE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(expected) = expected_epoch
        && PROVENANCE_EPOCH.load(Ordering::SeqCst) != expected
    {
        return 0;
    }
    let prov_dir = project_root.join(PROVENANCE_DIR);
    if !prov_dir.is_dir() {
        return 0;
    }
    let mut removed = 0usize;
    let Ok(entries) = fs::read_dir(&prov_dir) else {
        return 0;
    };
    let mut remaining = 0usize;
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if fname.starts_with(".tmp-") {
            remaining += 1;
            continue;
        }
        let rel = format!("{PROVENANCE_DIR}/{fname}");
        if path.is_file() && !live_blobs.contains(&rel) {
            if fs::remove_file(&path).is_ok() {
                removed += 1;
            } else {
                remaining += 1;
            }
        } else {
            remaining += 1;
        }
    }
    if remaining == 0 {
        let _ = fs::remove_dir(&prov_dir);
    }
    removed
}

/// Deletes any files in `<project_root>/.provenance/` that are not in `live_blobs`,
/// removing `.provenance/` itself when empty.
#[cfg(test)]
pub fn prune_provenance_blobs_except(project_root: &Path, live_blobs: &HashSet<String>) -> usize {
    prune_provenance_blobs_except_with_epoch(project_root, live_blobs, None)
}

/// Collects every `.provenance/...` relative blob path referenced by a slice of `PlannedStep`s
/// (including `item` inputs/prompt_file, `resolved_inputs`, and `skip_unchanged_backup`).
pub fn collect_provenance_blobs_from_steps(steps: &[crate::queue::PlannedStep]) -> HashSet<String> {
    let mut live = HashSet::new();
    for step in steps {
        if let Some(pf) = &step.item.prompt_file
            && is_preserved_input_path(pf)
        {
            live.insert(pf.clone());
        }
        if let Some(backup) = &step.skip_unchanged_backup
            && is_preserved_input_path(backup)
        {
            live.insert(backup.clone());
        }
        for inp in step.item.inputs.iter().chain(step.item.audio.inputs.iter()) {
            if let WorkInput::AssetFile { path, .. } = inp
                && is_preserved_input_path(path)
            {
                live.insert(path.clone());
            }
        }
        for res in step
            .resolved_inputs
            .iter()
            .chain(step.audio_resolved_inputs.iter())
        {
            if is_preserved_input_path(&res.path) {
                live.insert(res.path.clone());
            }
        }
    }
    live
}

/// Snapshots any non-`.provenance/` static input files referenced by `steps` (direct assets,
/// `OutputRef` files, external prompt files, `skip_unchanged_output` backups, or already-existing
/// upstream outputs not being regenerated in this batch) into `.provenance/` so deleting work
/// items, assets, or outputs immediately after queuing can never race with bundling or execution.
pub fn freeze_step_static_inputs_to_provenance(
    project_root: &Path,
    steps: &mut [crate::queue::PlannedStep],
) {
    let regenerated_ids: HashSet<String> = steps
        .iter()
        .filter(|s| s.skip_unchanged_output.is_none())
        .map(|s| s.item.id.clone())
        .collect();

    let mut archived_cache: BTreeMap<String, String> = BTreeMap::new();
    let mut archive_cached = |rel: &str| -> Option<String> {
        if rel.trim().is_empty() || is_preserved_input_path(rel) {
            return None;
        }
        if let Some(cached) = archived_cache.get(rel) {
            return Some(cached.clone());
        }
        if let Ok(Some(blob)) = archive_work_item_input_to_provenance(project_root, rel) {
            archived_cache.insert(rel.to_owned(), blob.clone());
            Some(blob)
        } else {
            None
        }
    };

    for step in steps.iter_mut() {
        if let Some(pf) = step.item.prompt_file.clone()
            && let Some(blob) = archive_cached(&pf)
        {
            step.item.prompt_file = Some(blob);
        }
        if let Some(existing) = step.skip_unchanged_output.clone()
            && let Some(blob) = archive_cached(&existing)
        {
            step.skip_unchanged_backup = Some(blob);
        }
        for (inp, res) in step
            .item
            .inputs
            .iter_mut()
            .zip(step.resolved_inputs.iter_mut())
            .chain(
                step.item
                    .audio
                    .inputs
                    .iter_mut()
                    .zip(step.audio_resolved_inputs.iter_mut()),
            )
        {
            let is_regenerated_upstream = res
                .from_work_item
                .as_ref()
                .is_some_and(|up| regenerated_ids.contains(up));
            if is_regenerated_upstream {
                continue;
            }
            if let Some(blob) = archive_cached(&res.path) {
                res.path = blob.clone();
                if let WorkInput::AssetFile { path, .. } = inp {
                    *path = blob;
                }
            }
        }
    }
    // Always advance the epoch so any older background GC thread scheduled before this batch
    // aborts cleanly instead of pruning reused `.provenance/` inputs.
    bump_provenance_epoch();
}

/// Snapshots static input files (`AssetFile`, `OutputRef`, `prompt_file`) on queued items
/// (including their `upstream_snapshots`) into `.provenance/` so queued entries stay self-contained
/// even if the parent work item, asset, or output is deleted before **Run Queue** is clicked.
pub fn freeze_queued_items_static_inputs_to_provenance(
    project_root: &Path,
    output_history: &[OutputRecord],
    items: &mut [QueuedWorkItem],
) {
    let mut archived_cache: BTreeMap<String, String> = BTreeMap::new();
    let mut archive_cached = |rel: &str| -> Option<String> {
        if rel.trim().is_empty() || is_preserved_input_path(rel) {
            return None;
        }
        if let Some(cached) = archived_cache.get(rel) {
            return Some(cached.clone());
        }
        if let Ok(Some(blob)) = archive_work_item_input_to_provenance(project_root, rel) {
            archived_cache.insert(rel.to_owned(), blob.clone());
            Some(blob)
        } else {
            None
        }
    };

    let mut freeze_wi = |wi: &mut WorkItem| {
        if let Some(pf) = wi.prompt_file.clone()
            && let Some(blob) = archive_cached(&pf)
        {
            wi.prompt_file = Some(blob);
        }
        for inp in wi.inputs.iter_mut().chain(wi.audio.inputs.iter_mut()) {
            match inp {
                WorkInput::AssetFile { path, .. } => {
                    if let Some(blob) = archive_cached(path) {
                        *path = blob;
                    }
                }
                WorkInput::OutputRef { output_id, role } => {
                    if let Some(rec) = output_history.iter().find(|r| r.id == *output_id)
                        && let Some(blob) = archive_cached(&rec.path)
                    {
                        *inp = WorkInput::AssetFile {
                            path: blob,
                            role: *role,
                        };
                    }
                }
                WorkInput::WorkItemOutput { .. } => {}
            }
        }
    };

    for q in items.iter_mut() {
        freeze_wi(&mut q.item);
        for up in q.upstream_snapshots.iter_mut() {
            freeze_wi(up);
        }
    }
    bump_provenance_epoch();
}

/// Deletes any files in `<project_root>/.provenance/` no longer referenced by any `OutputRecord`,
/// live `WorkItem`, immutable `QueuedWorkItem`, active in-flight job (`extra_live`), or persisted
/// `.ligma-remote-job.json` pending remote job.
pub fn prune_project_provenance_blobs_with_extra(
    project_root: &Path,
    project: &Project,
    extra_live: &HashSet<String>,
    expected_epoch: Option<u64>,
) -> usize {
    let mut live = project.collect_live_provenance_blobs();
    live.extend(extra_live.iter().cloned());
    for pending in crate::network::load_pending_remote_jobs(project_root) {
        live.extend(collect_provenance_blobs_from_steps(&pending.steps));
    }
    prune_provenance_blobs_except_with_epoch(project_root, &live, expected_epoch)
}

/// Deletes any files in `<project_root>/.provenance/` that are no longer referenced by any
/// `OutputRecord` in `output_history`, removing `.provenance/` itself when empty.
#[cfg(test)]
pub fn prune_unreferenced_provenance_blobs(
    project_root: &Path,
    output_history: &[OutputRecord],
) -> usize {
    let live: HashSet<String> = output_history
        .iter()
        .flat_map(|r| r.provenance_blobs.iter().map(|b| b.blob_path.clone()))
        .collect();
    prune_provenance_blobs_except(project_root, &live)
}

pub(super) fn recover_input_path_from_provenance(
    project_root: Option<&Path>,
    assets_dir: &str,
    blobs: &[ProvenanceBlob],
    original_path: &str,
    output_record_id: Option<&str>,
    place_in_assets: bool,
    outcome: &mut RestoreOutcome,
) -> String {
    let Some(root) = project_root else {
        return original_path.to_owned();
    };
    let matching_blob = output_record_id
        .and_then(|oid| {
            blobs
                .iter()
                .find(|b| b.output_record_id.as_deref() == Some(oid))
        })
        .or_else(|| blobs.iter().find(|b| b.original_path == original_path));

    let desired_rel = if place_in_assets {
        let fname = display_name_for_input_path(original_path);
        let clean = if fname.is_empty() {
            "restored_input"
        } else {
            fname
        };
        format!("{}/{clean}", assets_dir.trim_end_matches('/'))
    } else {
        original_path.to_owned()
    };

    let Some(blob) = matching_blob else {
        if !root.join(&desired_rel).is_file() && !root.join(original_path).is_file() {
            outcome.missing_files.push(original_path.to_owned());
        }
        return original_path.to_owned();
    };

    let blob_abs = root.join(&blob.blob_path);
    if !blob_abs.is_file() {
        if !root.join(&desired_rel).is_file() && !root.join(original_path).is_file() {
            outcome.missing_files.push(original_path.to_owned());
        }
        return original_path.to_owned();
    }

    let blob_hash = crate::hf::auth::sha256_file_hex(&blob_abs)
        .ok()
        .map(|(h, _)| h);

    let dest_abs = root.join(&desired_rel);
    if !dest_abs.exists() {
        if let Some(parent) = dest_abs.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if fs::copy(&blob_abs, &dest_abs).is_ok() {
            outcome.restored_files.push(desired_rel.clone());
            return desired_rel;
        }
        outcome.missing_files.push(original_path.to_owned());
        return desired_rel;
    }

    // Destination path already exists: reuse it when content matches, or allocate a
    // non-colliding `*_restored` sibling when the user replaced that filename with new content.
    if let Some(ref expected_hex) = blob_hash
        && crate::hf::auth::sha256_file_hex(&dest_abs)
            .ok()
            .is_some_and(|(h, _)| &h == expected_hex)
    {
        return desired_rel;
    }

    let rel_p = Path::new(&desired_rel);
    let parent = rel_p
        .parent()
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .unwrap_or_default();
    let stem = rel_p
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("restored");
    let ext = rel_p.extension().and_then(|e| e.to_str()).unwrap_or("");

    for n in 1..100_000 {
        let suffix = if n == 1 {
            "_restored".to_owned()
        } else {
            format!("_restored_{n}")
        };
        let fname = if ext.is_empty() {
            format!("{stem}{suffix}")
        } else {
            format!("{stem}{suffix}.{ext}")
        };
        let cand_rel = if parent.is_empty() {
            fname
        } else {
            format!("{parent}/{fname}")
        };
        let cand_abs = root.join(&cand_rel);
        if !cand_abs.exists() {
            if let Some(p) = cand_abs.parent() {
                let _ = fs::create_dir_all(p);
            }
            if fs::copy(&blob_abs, &cand_abs).is_ok() {
                outcome.restored_files.push(cand_rel.clone());
                return cand_rel;
            }
            break;
        }
        if let Some(ref expected_hex) = blob_hash
            && crate::hf::auth::sha256_file_hex(&cand_abs)
                .ok()
                .is_some_and(|(h, _)| &h == expected_hex)
        {
            return cand_rel;
        }
    }

    outcome.missing_files.push(original_path.to_owned());
    desired_rel
}
