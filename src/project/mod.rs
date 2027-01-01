//! Portable, self-contained `Project` schema (`project.json`) and atomic disk I/O.
//! Separates project-level hardware/offload `SystemConfig` from per-`WorkItem` creative
//! prompts, inputs (including output-to-input chaining), models, and tuning parameters.

mod character_dataset;
pub(crate) mod character_presets;
mod concat;
mod config;
mod lora_train;
mod paths;
mod post_process;
mod provenance;
mod section_tree;
mod story;
mod work_item;

#[cfg(test)]
mod tests;

pub use character_dataset::*;
pub use concat::*;
pub use config::*;
pub use lora_train::*;
pub(crate) use paths::{
    FNV1A_64_OFFSET_BASIS, fnv1a_64_mix_field, fnv1a_64_update, validate_work_item_paths,
};
pub use paths::{
    allocate_retained_output_path, clear_outputs_on_disk, directory_size_bytes, import_asset_file,
    is_uuid_v4_str, list_relative_files_with_sizes, sanitize_export_filename,
    strip_auto_name_suffixes, validate_relative_path, variation_output_path,
};
pub use post_process::*;
pub use provenance::*;
pub use section_tree::*;
pub use story::*;
pub use work_item::*;

use paths::sanitize_name_for_output;
use provenance::recover_input_path_from_provenance;
use serde::{Deserialize, Serialize};
use std::collections::hash_map::RandomState;
use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::fs;
use std::hash::{BuildHasher, Hasher};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

pub const PROJECT_FILE: &str = "project.json";
pub const PROJECT_SCHEMA_VERSION: u32 = 6;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);
static UUID_COUNTER: AtomicU64 = AtomicU64::new(1);
static PROVENANCE_LOCK: Mutex<()> = Mutex::new(());
static PROVENANCE_EPOCH: AtomicU64 = AtomicU64::new(0);
static PROJECT_DISK_LOCK: Mutex<()> = Mutex::new(());

/// Returns the monotonic `.provenance/` mutation epoch used to abort stale background GC passes.
pub fn current_provenance_epoch() -> u64 {
    PROVENANCE_EPOCH.load(Ordering::SeqCst)
}

/// Advances the `.provenance/` epoch so any older in-flight background GC pass aborts cleanly.
pub fn bump_provenance_epoch() {
    PROVENANCE_EPOCH.fetch_add(1, Ordering::SeqCst);
}

/// Generates an opaque, immutable RFC 4122 UUID v4 string (`xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx`)
/// without external crates or `unsafe` code.
pub fn new_uuid_v4() -> String {
    fn splitmix64(mut x: u64) -> u64 {
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }
    let seq = UUID_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let mut h1 = RandomState::new().build_hasher();
    h1.write_u64(nanos);
    h1.write_u64(seq);
    let mut h2 = RandomState::new().build_hasher();
    h2.write_u32(std::process::id());
    h2.write_u64(seq.wrapping_mul(0x517c_c1b7_2722_0a95));

    let hi = splitmix64(h1.finish() ^ nanos);
    let lo = splitmix64(h2.finish() ^ seq);
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&hi.to_be_bytes());
    bytes[8..].copy_from_slice(&lo.to_be_bytes());
    // Set RFC 4122 version 4 and variant 10xx bits.
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;

    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        bytes[0],
        bytes[1],
        bytes[2],
        bytes[3],
        bytes[4],
        bytes[5],
        bytes[6],
        bytes[7],
        bytes[8],
        bytes[9],
        bytes[10],
        bytes[11],
        bytes[12],
        bytes[13],
        bytes[14],
        bytes[15],
    )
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
    #[serde(default)]
    pub queued_items: Vec<QueuedWorkItem>,
    pub output_history: Vec<OutputRecord>,
    #[serde(default, skip_serializing_if = "SectionTree::is_empty")]
    pub assets_tree: SectionTree,
    #[serde(default, skip_serializing_if = "SectionTree::is_empty")]
    pub outputs_tree: SectionTree,
    /// Optional root-level folder ID in `outputs_tree` where newly generated outputs from
    /// the next queue run will be placed (`None` = Outputs root).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queue_output_folder_id: Option<String>,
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
            queued_items: Vec::new(),
            output_history: Vec::new(),
            assets_tree: SectionTree::default(),
            outputs_tree: SectionTree::default(),
            queue_output_folder_id: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ProjectHandle {
    pub root: PathBuf,
    pub project: Project,
}

impl ProjectHandle {
    /// Resolves a `WorkInput` reference into its current relative preview/file path, if available.
    pub fn resolve_work_input_preview_path(&self, inp: &WorkInput) -> Option<String> {
        match inp {
            WorkInput::AssetFile { path, .. } => Some(path.clone()),
            WorkInput::OutputRef { output_id, .. } => self
                .project
                .output_record_by_id(output_id)
                .map(|r| r.path.clone()),
            WorkInput::WorkItemOutput { work_item_id, .. } => self
                .project
                .latest_output_for_work_item(work_item_id)
                .map(|r| r.path.clone()),
        }
    }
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

/// One unlinked output candidate eligible for bulk cleanup.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnlinkedOutputEntry {
    pub rel_path: String,
    pub output_record_id: Option<String>,
    pub display_name: String,
    pub size_bytes: u64,
}

impl Project {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into().trim().to_owned(),
            ..Self::default()
        }
    }

    /// Returns a fresh immutable UUID v4 for a new work item.
    pub fn next_work_item_id(&self, _prefix: &str) -> String {
        loop {
            let candidate = new_uuid_v4();
            if !self.work_items.iter().any(|w| w.id == candidate) {
                return candidate;
            }
        }
    }

    /// Allocates a guaranteed-unused UUID-based project-relative output path
    /// (`<output_dir>/<uuid>.<ext>`), avoiding collisions with live work items,
    /// `output_history`, and existing files on disk.
    pub fn next_uuid_output_path(&self, project_root: Option<&Path>, ext: &str) -> String {
        let out_dir = self.output_dir.trim_end_matches('/');
        let mut existing_paths: HashSet<String> = self
            .work_items
            .iter()
            .map(|w| w.output_path.to_ascii_lowercase())
            .collect();
        for rec in &self.output_history {
            existing_paths.insert(rec.path.to_ascii_lowercase());
        }
        loop {
            let out_uuid = new_uuid_v4();
            let rel_path = if ext.is_empty() {
                format!("{out_dir}/{out_uuid}")
            } else {
                format!("{out_dir}/{out_uuid}.{ext}")
            };
            if existing_paths.contains(&rel_path.to_ascii_lowercase()) {
                continue;
            }
            if let Some(root) = project_root
                && root.join(&rel_path).exists()
            {
                continue;
            }
            return rel_path;
        }
    }

    /// Computes a consistent, case-insensitive unique copy name (`Base (copy)`, `Base (copy 2)`, …)
    /// after stripping any trailing `(copy)`, `(restored)`, or `(seed N)` suffixes.
    pub fn next_unique_copy_name(&self, source_name: &str) -> String {
        let base = strip_auto_name_suffixes(source_name);
        let base = if base.is_empty() { "Item" } else { base };
        let existing: HashSet<String> = self
            .work_items
            .iter()
            .map(|w| w.name.to_ascii_lowercase())
            .collect();
        let first = format!("{base} (copy)");
        if !existing.contains(&first.to_ascii_lowercase()) {
            return first;
        }
        for n in 2..100_000 {
            let cand = format!("{base} (copy {n})");
            if !existing.contains(&cand.to_ascii_lowercase()) {
                return cand;
            }
        }
        format!("{base} (copy {})", &new_uuid_v4()[..6])
    }

    /// Computes a consistent, case-insensitive unique restored work item name:
    /// reuses the clean base name if available, else `Base (restored)`, `Base (restored 2)`, …
    pub fn next_unique_restore_name(&self, source_name: &str) -> String {
        let base = strip_auto_name_suffixes(source_name);
        let base = if base.is_empty() { "Item" } else { base };
        let existing: HashSet<String> = self
            .work_items
            .iter()
            .map(|w| w.name.to_ascii_lowercase())
            .collect();
        if !existing.contains(&base.to_ascii_lowercase()) {
            return base.to_owned();
        }
        let first = format!("{base} (restored)");
        if !existing.contains(&first.to_ascii_lowercase()) {
            return first;
        }
        for n in 2..100_000 {
            let cand = format!("{base} (restored {n})");
            if !existing.contains(&cand.to_ascii_lowercase()) {
                return cand;
            }
        }
        format!("{base} (restored {})", &new_uuid_v4()[..6])
    }

    /// Computes a unique output display name across `output_history` (`Hero`, `Hero (2)`, `Hero (3)`).
    pub fn next_unique_output_display_name(&self, desired: &str) -> String {
        let trimmed = desired.trim();
        let base = if trimmed.is_empty() {
            "Output"
        } else {
            trimmed
        };
        let existing: HashSet<String> = self
            .output_history
            .iter()
            .map(|r| r.effective_display_name().to_ascii_lowercase())
            .collect();
        if !existing.contains(&base.to_ascii_lowercase()) {
            return base.to_owned();
        }
        for n in 2..100_000 {
            let cand = format!("{base} ({n})");
            if !existing.contains(&cand.to_ascii_lowercase()) {
                return cand;
            }
        }
        format!("{base} ({})", &new_uuid_v4()[..6])
    }

    pub fn section_tree(&self, section: TreeSectionKind) -> &SectionTree {
        match section {
            TreeSectionKind::Assets => &self.assets_tree,
            TreeSectionKind::Outputs => &self.outputs_tree,
        }
    }

    pub fn section_tree_mut(&mut self, section: TreeSectionKind) -> &mut SectionTree {
        match section {
            TreeSectionKind::Assets => &mut self.assets_tree,
            TreeSectionKind::Outputs => &mut self.outputs_tree,
        }
    }

    /// Returns the user-facing display name for a tracked `OutputRecord`.
    pub fn output_display_name(&self, rec: &OutputRecord) -> String {
        rec.effective_display_name()
    }

    /// Returns the user-facing display name for any output path (tracked or untracked).
    pub fn output_display_name_for_path(&self, rel_path: &str) -> String {
        if let Some(rec) = self.output_record_by_path(rel_path) {
            return rec.effective_display_name();
        }
        if let Some(custom) = self.outputs_tree.display_names.get(rel_path)
            && !custom.trim().is_empty()
        {
            return custom.trim().to_owned();
        }
        Path::new(rel_path)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(rel_path)
            .to_owned()
    }

    /// Returns the user-facing display name for an asset relative path.
    pub fn asset_display_name(&self, rel_path: &str) -> String {
        if let Some(custom) = self.assets_tree.display_names.get(rel_path)
            && !custom.trim().is_empty()
        {
            return custom.trim().to_owned();
        }
        Path::new(rel_path)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(rel_path)
            .to_owned()
    }

    /// Updates the editable display name for an output (by `OutputRecord::id` or `rel_path`)
    /// without touching the file on disk or breaking references.
    pub fn rename_output_display_name(
        &mut self,
        output_record_id: Option<&str>,
        rel_path: &str,
        new_name: &str,
    ) -> Result<String, String> {
        let trimmed = new_name.trim();
        if trimmed.is_empty() {
            return Err("Output name cannot be empty.".to_owned());
        }
        if trimmed.contains('\0') {
            return Err("Output name contains an invalid character.".to_owned());
        }
        if let Some(oid) = output_record_id
            && let Some(rec) = self.output_history.iter_mut().find(|r| r.id == oid)
        {
            rec.display_name = trimmed.to_owned();
            return Ok(trimmed.to_owned());
        }
        if let Some(rec) = self.output_history.iter_mut().find(|r| r.path == rel_path) {
            rec.display_name = trimmed.to_owned();
            return Ok(trimmed.to_owned());
        }
        self.outputs_tree
            .display_names
            .insert(rel_path.to_owned(), trimmed.to_owned());
        Ok(trimmed.to_owned())
    }

    /// Updates the editable display name for an asset without mutating its file on disk.
    pub fn rename_asset_display_name(
        &mut self,
        rel_path: &str,
        new_name: &str,
    ) -> Result<String, String> {
        let trimmed = new_name.trim();
        if trimmed.is_empty() {
            return Err("Asset name cannot be empty.".to_owned());
        }
        if trimmed.contains('\0') {
            return Err("Asset name contains an invalid character.".to_owned());
        }
        self.assets_tree
            .display_names
            .insert(rel_path.to_owned(), trimmed.to_owned());
        Ok(trimmed.to_owned())
    }

    /// Populates `display_name` on legacy v5 `OutputRecord`s that were saved before display
    /// names existed, keeping behavior transparent and backwards-compatible.
    pub fn migrate_legacy_display_names(&mut self) {
        for rec in &mut self.output_history {
            if rec.display_name.trim().is_empty() {
                rec.display_name = rec.effective_display_name();
            }
        }
    }

    /// Returns a guaranteed-unused `(display_name, output_path)` pair that does not collide
    /// with any active work item name/output, any historical `OutputRecord` path, or any file
    /// currently on disk under `project_root` (preventing new work items from previewing stale
    /// outputs after clearing the workspace).
    pub fn next_unique_work_item_name_and_path(
        &self,
        project_root: Option<&Path>,
        base: &str,
        ext: &str,
    ) -> (String, String) {
        let existing_names: HashSet<String> = self
            .work_items
            .iter()
            .map(|w| w.name.to_ascii_lowercase())
            .collect();
        for n in 1..100_000 {
            let candidate = format!("{base} {n}");
            if existing_names.contains(&candidate.to_ascii_lowercase()) {
                continue;
            }
            let rel_path = self.next_uuid_output_path(project_root, ext);
            return (candidate, rel_path);
        }
        let fallback_id = new_uuid_v4();
        let short = &fallback_id[..8];
        (
            format!("{base} {short}"),
            self.next_uuid_output_path(project_root, ext),
        )
    }

    /// Checks whether renaming `work_item_id` to `proposed_name` would conflict with any
    /// other work item's display name (case-insensitive). Returns `Some(reason)` on conflict.
    pub fn check_work_item_name_conflict(
        &self,
        work_item_id: &str,
        proposed_name: &str,
    ) -> Option<String> {
        let trimmed = proposed_name.trim();
        if trimmed.is_empty() {
            return Some("Work item name cannot be empty.".to_owned());
        }
        if let Some(other) = self
            .work_items
            .iter()
            .find(|w| w.id != work_item_id && w.name.eq_ignore_ascii_case(trimmed))
        {
            return Some(format!(
                "A work item named \"{}\" already exists. Please choose a unique name.",
                other.name
            ));
        }
        None
    }

    /// Returns the on-disk relative output path of `work_item_id` if it has already been
    /// generated (checking its latest `OutputRecord` first, then `wi.output_path`).
    pub fn generated_output_path_for_work_item(
        &self,
        project_root: &Path,
        work_item_id: &str,
    ) -> Option<String> {
        if let Some(rec) = self.latest_output_for_work_item(work_item_id)
            && project_root.join(&rec.path).is_file()
        {
            return Some(rec.path.clone());
        }
        let wi = self.work_items.iter().find(|w| w.id == work_item_id)?;
        if !wi.output_path.trim().is_empty() && project_root.join(&wi.output_path).is_file() {
            return Some(wi.output_path.clone());
        }
        None
    }

    /// Returns the transitive list of dependent work item IDs (in project order) that would break
    /// if `parent_id` were deleted and therefore require user cascade-delete confirmation.
    ///
    /// If `parent_id` has **already been generated** on disk, returns an empty list because
    /// downstream dependents can preserve its generated output snapshot cleanly instead of being
    /// deleted. If `parent_id` has **not yet been generated**, returns all downstream dependents
    /// chained through ungenerated work items (stopping any transitive branch whose intermediate
    /// work item already has a generated output on disk).
    pub fn dependent_work_items_requiring_cascade(
        &self,
        project_root: &Path,
        parent_id: &str,
    ) -> Vec<String> {
        if self
            .generated_output_path_for_work_item(project_root, parent_id)
            .is_some()
        {
            return Vec::new();
        }
        let mut ungenerated_deleted: HashSet<String> = HashSet::new();
        ungenerated_deleted.insert(parent_id.to_owned());
        let mut cascade_ids: HashSet<String> = HashSet::new();
        let mut changed = true;
        while changed {
            changed = false;
            for item in &self.work_items {
                if item.id == parent_id || cascade_ids.contains(&item.id) {
                    continue;
                }
                let depends_on_ungenerated = item
                    .inputs
                    .iter()
                    .chain(item.audio.inputs.iter())
                    .any(|inp| match inp {
                        WorkInput::WorkItemOutput { work_item_id, .. } => {
                            ungenerated_deleted.contains(work_item_id)
                        }
                        _ => false,
                    });
                if depends_on_ungenerated {
                    cascade_ids.insert(item.id.clone());
                    if self
                        .generated_output_path_for_work_item(project_root, &item.id)
                        .is_none()
                    {
                        ungenerated_deleted.insert(item.id.clone());
                    }
                    changed = true;
                }
            }
        }
        self.work_items
            .iter()
            .filter(|w| cascade_ids.contains(&w.id))
            .map(|w| w.id.clone())
            .collect()
    }

    /// Archives `upstream_output_rel` into `.provenance/` and rewrites any downstream
    /// `WorkInput::WorkItemOutput` referencing `upstream_id` (across live work items) to that
    /// immutable preserved `AssetFile`, keeping `input_descriptions` and hashes intact.
    /// Returns the number of downstream work items whose reference was preserved.
    pub fn preserve_upstream_output_for_dependents(
        &mut self,
        project_root: &Path,
        upstream_id: &str,
        upstream_output_rel: &str,
    ) -> usize {
        let Ok(Some(blob_rel)) =
            archive_work_item_input_to_provenance(project_root, upstream_output_rel)
        else {
            return 0;
        };
        let mut preserved_items = 0usize;
        for item in &mut self.work_items {
            if item.id == upstream_id {
                continue;
            }
            let mut item_updated = false;
            for inp in item.inputs.iter_mut().chain(item.audio.inputs.iter_mut()) {
                if let WorkInput::WorkItemOutput { work_item_id, role } = inp
                    && work_item_id == upstream_id
                {
                    *inp = WorkInput::AssetFile {
                        path: blob_rel.clone(),
                        role: *role,
                    };
                    item_updated = true;
                }
            }
            if item_updated {
                preserved_items += 1;
            }
        }
        preserved_items
    }

    /// Safety-net helper run before unlinking a project asset or output file: if any live work
    /// item or queued snapshot still directly references `match_rel_path` or `match_output_id`,
    /// archives that file into `.provenance/` and rewrites those inputs to the preserved blob so
    /// no reference is ever lost or broken.
    pub fn preserve_reference_on_work_items(
        &mut self,
        project_root: &Path,
        match_rel_path: Option<&str>,
        match_output_id: Option<&str>,
    ) -> bool {
        let resolve_path = |inp: &WorkInput| -> Option<String> {
            match inp {
                WorkInput::AssetFile { path, .. }
                    if match_rel_path.is_some_and(|p| p == path.as_str()) =>
                {
                    Some(path.clone())
                }
                WorkInput::OutputRef { output_id, .. }
                    if match_output_id.is_some_and(|oid| oid == output_id.as_str())
                        || match_rel_path.is_some_and(|p| {
                            self.output_record_by_id(output_id)
                                .is_some_and(|r| r.path == p)
                        }) =>
                {
                    self.output_record_by_id(output_id)
                        .map(|r| r.path.clone())
                        .or_else(|| match_rel_path.map(str::to_owned))
                }
                _ => None,
            }
        };

        fn item_all_inputs(wi: &WorkItem) -> Vec<&WorkInput> {
            let mut out = Vec::with_capacity(
                wi.inputs.len()
                    + wi.audio.inputs.len()
                    + wi.tuning.character_dataset.concept_tags.len(),
            );
            out.extend(wi.inputs.iter());
            out.extend(wi.audio.inputs.iter());
            for tag in &wi.tuning.character_dataset.concept_tags {
                if let Some(inp) = tag.reference_input.as_ref() {
                    out.push(inp);
                }
            }
            if let Some(profile) = wi.tuning.story.extracted_profile.as_ref() {
                for tag in &profile.signature_concepts {
                    if let Some(inp) = tag.reference_input.as_ref() {
                        out.push(inp);
                    }
                }
            }
            out
        }

        let mut source_path: Option<String> = None;
        for wi in &self.work_items {
            for inp in item_all_inputs(wi) {
                if let Some(p) = resolve_path(inp) {
                    source_path = Some(p);
                    break;
                }
            }
            if source_path.is_some() {
                break;
            }
        }
        if source_path.is_none() {
            for q in &self.queued_items {
                for wi in std::iter::once(&q.item).chain(q.upstream_snapshots.iter()) {
                    for inp in item_all_inputs(wi) {
                        if let Some(p) = resolve_path(inp) {
                            source_path = Some(p);
                            break;
                        }
                    }
                    if source_path.is_some() {
                        break;
                    }
                }
                if source_path.is_some() {
                    break;
                }
            }
        }
        let Some(src_rel) = source_path else {
            return false;
        };
        let Ok(Some(blob_rel)) = archive_work_item_input_to_provenance(project_root, &src_rel)
        else {
            return false;
        };

        let matching_output_ids: HashSet<String> = self
            .output_history
            .iter()
            .filter(|r| {
                match_output_id.is_some_and(|oid| r.id == oid)
                    || match_rel_path.is_some_and(|p| r.path == p)
            })
            .map(|r| r.id.clone())
            .collect();

        let rewrite_one_input = |inp: &mut WorkInput| -> bool {
            let role = match inp {
                WorkInput::AssetFile { path, role }
                    if match_rel_path.is_some_and(|p| p == path.as_str()) =>
                {
                    Some(*role)
                }
                WorkInput::OutputRef { output_id, role }
                    if match_output_id.is_some_and(|oid| oid == output_id.as_str())
                        || matching_output_ids.contains(output_id) =>
                {
                    Some(*role)
                }
                _ => None,
            };
            if let Some(role) = role {
                *inp = WorkInput::AssetFile {
                    path: blob_rel.clone(),
                    role,
                };
                true
            } else {
                false
            }
        };
        let rewrite_work_item = |wi: &mut WorkItem| -> bool {
            let mut changed = false;
            for inp in wi.inputs.iter_mut().chain(wi.audio.inputs.iter_mut()) {
                changed |= rewrite_one_input(inp);
            }
            for tag in &mut wi.tuning.character_dataset.concept_tags {
                if let Some(inp) = tag.reference_input.as_mut() {
                    changed |= rewrite_one_input(inp);
                }
            }
            if let Some(profile) = wi.tuning.story.extracted_profile.as_mut() {
                for tag in &mut profile.signature_concepts {
                    if let Some(inp) = tag.reference_input.as_mut() {
                        changed |= rewrite_one_input(inp);
                    }
                }
            }
            changed
        };

        let mut any_changed = false;
        for wi in &mut self.work_items {
            any_changed |= rewrite_work_item(wi);
        }
        for q in &mut self.queued_items {
            any_changed |= rewrite_work_item(&mut q.item);
            for up in &mut q.upstream_snapshots {
                any_changed |= rewrite_work_item(up);
            }
        }
        any_changed
    }

    /// Collects every `.provenance/...` relative blob path currently kept alive by
    /// `output_history`, live `work_items`, or immutable `queued_items`.
    pub fn collect_live_provenance_blobs(&self) -> HashSet<String> {
        let mut live = self.collect_active_item_provenance_blobs();
        for rec in &self.output_history {
            for blob in &rec.provenance_blobs {
                if is_preserved_input_path(&blob.blob_path) {
                    live.insert(blob.blob_path.clone());
                }
            }
        }
        live
    }

    /// Collects `.provenance/...` blob paths referenced by live `work_items` and `queued_items`
    /// (excluding historical `output_history` blobs).
    pub fn collect_active_item_provenance_blobs(&self) -> HashSet<String> {
        let mut live = HashSet::new();
        let mut collect_item = |wi: &WorkItem| {
            if let Some(pf) = &wi.prompt_file
                && is_preserved_input_path(pf)
            {
                live.insert(pf.clone());
            }
            if let Some(lut) = wi.tuning.post_process.polish.lut_path.as_deref()
                && is_preserved_input_path(lut)
            {
                live.insert(lut.to_owned());
            }
            for lora in wi.tuning.effective_loras() {
                if is_preserved_input_path(&lora.repo_id) {
                    live.insert(lora.repo_id.clone());
                }
            }
            let concept_refs = wi
                .tuning
                .character_dataset
                .concept_tags
                .iter()
                .filter_map(|t| t.reference_input.as_ref());
            let story_concept_refs = wi
                .tuning
                .story
                .extracted_profile
                .iter()
                .flat_map(|p| p.signature_concepts.iter())
                .filter_map(|t| t.reference_input.as_ref());
            for inp in wi
                .inputs
                .iter()
                .chain(wi.audio.inputs.iter())
                .chain(concept_refs)
                .chain(story_concept_refs)
            {
                if let WorkInput::AssetFile { path, .. } = inp
                    && is_preserved_input_path(path)
                {
                    live.insert(path.clone());
                }
            }
        };
        for wi in &self.work_items {
            collect_item(wi);
        }
        for q in &self.queued_items {
            collect_item(&q.item);
            for up in &q.upstream_snapshots {
                collect_item(up);
            }
        }
        live
    }

    /// Collects `(linked_output_ids, linked_rel_paths)` for every output currently tied to any
    /// live work item, pending queued item, or in-flight active snapshot:
    /// - Current latest output of every live non-`CharacterDataset` / non-`Story` work item
    ///   (falling back to `wi.output_path` only when no `OutputRecord` exists for that item).
    /// - Selected (`In LoRA`) and promoted (`Anchored`) candidates on live `CharacterDataset`
    ///   work items (unselected, unpromoted candidates remain unlinked for cleanup).
    /// - Direct inputs (`OutputRef`, `AssetFile`, `WorkItemOutput`) on primary & audio inputs,
    ///   plus local LoRA weights, LUT paths, and `prompt_file` across live, queued, and active items.
    /// - Outputs referenced by `completed_queue_outputs` during in-flight chained batches.
    pub fn collect_linked_output_refs(
        &self,
        active_snapshots: &BTreeMap<String, QueuedWorkItem>,
        completed_queue_outputs: &BTreeMap<String, String>,
    ) -> (HashSet<String>, HashSet<String>) {
        let mut linked_ids: HashSet<String> = HashSet::new();
        let mut linked_paths: HashSet<String> = HashSet::new();

        let record_by_id: BTreeMap<&str, &OutputRecord> = self
            .output_history
            .iter()
            .map(|r| (r.id.as_str(), r))
            .collect();

        let mark_id = |oid: &str, ids: &mut HashSet<String>, paths: &mut HashSet<String>| {
            let trimmed = oid.trim();
            if trimmed.is_empty() {
                return;
            }
            ids.insert(trimmed.to_owned());
            if let Some(rec) = record_by_id.get(trimmed) {
                paths.insert(rec.path.clone());
            }
        };

        let mark_path = |rel: &str, ids: &mut HashSet<String>, paths: &mut HashSet<String>| {
            let trimmed = rel.trim();
            if trimmed.is_empty() {
                return;
            }
            paths.insert(trimmed.to_owned());
            for rec in &self.output_history {
                if rec.path == trimmed {
                    ids.insert(rec.id.clone());
                }
            }
        };

        let collect_item_inputs =
            |wi: &WorkItem, ids: &mut HashSet<String>, paths: &mut HashSet<String>| {
                let concept_refs = wi
                    .tuning
                    .character_dataset
                    .concept_tags
                    .iter()
                    .filter_map(|t| t.reference_input.as_ref());
                let story_concept_refs = wi
                    .tuning
                    .story
                    .extracted_profile
                    .iter()
                    .flat_map(|p| p.signature_concepts.iter())
                    .filter_map(|t| t.reference_input.as_ref());
                for inp in wi
                    .inputs
                    .iter()
                    .chain(wi.audio.inputs.iter())
                    .chain(concept_refs)
                    .chain(story_concept_refs)
                {
                    match inp {
                        WorkInput::OutputRef { output_id, .. } => mark_id(output_id, ids, paths),
                        WorkInput::AssetFile { path, .. } => mark_path(path, ids, paths),
                        WorkInput::WorkItemOutput { work_item_id, .. } => {
                            if let Some(latest) = self.latest_output_for_work_item(work_item_id) {
                                ids.insert(latest.id.clone());
                                paths.insert(latest.path.clone());
                            } else if let Some(up) =
                                self.work_items.iter().find(|w| w.id == *work_item_id)
                            {
                                mark_path(&up.output_path, ids, paths);
                            }
                        }
                    }
                }
                for lora in wi.tuning.effective_loras() {
                    mark_path(&lora.repo_id, ids, paths);
                }
                if let Some(lut) = wi.tuning.post_process.polish.lut_path.as_deref() {
                    mark_path(lut, ids, paths);
                }
                if let Some(pf) = wi.prompt_file.as_deref() {
                    mark_path(pf, ids, paths);
                }
            };

        for wi in &self.work_items {
            collect_item_inputs(wi, &mut linked_ids, &mut linked_paths);
            match wi.kind {
                WorkItemKind::CharacterDataset => {
                    for cands in wi.tuning.character_dataset.candidates.values() {
                        for cand in cands {
                            if cand.selected || cand.promoted_anchor {
                                mark_id(&cand.output_id, &mut linked_ids, &mut linked_paths);
                                mark_path(&cand.rel_path, &mut linked_ids, &mut linked_paths);
                            }
                        }
                    }
                }
                WorkItemKind::Story => {}
                _ => {
                    if let Some(latest) = self.latest_output_for_work_item(&wi.id) {
                        linked_ids.insert(latest.id.clone());
                        linked_paths.insert(latest.path.clone());
                    } else {
                        mark_path(&wi.output_path, &mut linked_ids, &mut linked_paths);
                    }
                }
            }
        }

        for q in self.queued_items.iter().chain(active_snapshots.values()) {
            collect_item_inputs(&q.item, &mut linked_ids, &mut linked_paths);
            mark_path(&q.item.output_path, &mut linked_ids, &mut linked_paths);
            for up in &q.upstream_snapshots {
                collect_item_inputs(up, &mut linked_ids, &mut linked_paths);
                mark_path(&up.output_path, &mut linked_ids, &mut linked_paths);
            }
        }

        for rec_id in completed_queue_outputs.values() {
            mark_id(rec_id, &mut linked_ids, &mut linked_paths);
        }

        (linked_ids, linked_paths)
    }

    /// Scans either all Outputs (`folder_id == None`) or a specific Outputs virtual folder and
    /// its nested subfolders (`folder_id == Some(fid)`) and returns
    /// `(unlinked_entries, linked_kept_count)`.
    pub fn find_unlinked_outputs(
        &self,
        folder_id: Option<&str>,
        disk_outputs: &[String],
        active_snapshots: &BTreeMap<String, QueuedWorkItem>,
        completed_queue_outputs: &BTreeMap<String, String>,
    ) -> (Vec<UnlinkedOutputEntry>, usize) {
        let (linked_ids, linked_paths) =
            self.collect_linked_output_refs(active_snapshots, completed_queue_outputs);

        let mut candidates: Vec<UnlinkedOutputEntry> = Vec::new();
        let mut seen_paths: HashSet<String> = HashSet::new();
        let mut seen_ids: HashSet<String> = HashSet::new();

        if let Some(fid) = folder_id {
            let keys = self.outputs_tree.collect_descendant_items(fid);
            for key in keys {
                if let Some(rec) = self.output_record_by_id(&key) {
                    if seen_ids.insert(rec.id.clone()) {
                        seen_paths.insert(rec.path.clone());
                        candidates.push(UnlinkedOutputEntry {
                            rel_path: rec.path.clone(),
                            output_record_id: Some(rec.id.clone()),
                            display_name: self.output_display_name(rec),
                            size_bytes: rec.size_bytes,
                        });
                    }
                } else if seen_paths.insert(key.clone()) {
                    let display_name = self.output_display_name_for_path(&key);
                    candidates.push(UnlinkedOutputEntry {
                        rel_path: key,
                        output_record_id: None,
                        display_name,
                        size_bytes: 0,
                    });
                }
            }
        } else {
            // Newest-first OutputRecords first, then any untracked files currently in `outputs/`.
            for rec in self.output_history.iter().rev() {
                if seen_ids.insert(rec.id.clone()) {
                    seen_paths.insert(rec.path.clone());
                    candidates.push(UnlinkedOutputEntry {
                        rel_path: rec.path.clone(),
                        output_record_id: Some(rec.id.clone()),
                        display_name: self.output_display_name(rec),
                        size_bytes: rec.size_bytes,
                    });
                }
            }
            for rel in disk_outputs {
                if seen_paths.insert(rel.clone()) {
                    let display_name = self.output_display_name_for_path(rel);
                    candidates.push(UnlinkedOutputEntry {
                        rel_path: rel.clone(),
                        output_record_id: None,
                        display_name,
                        size_bytes: 0,
                    });
                }
            }
        }

        let mut unlinked = Vec::new();
        let mut linked_kept = 0usize;
        for entry in candidates {
            let is_linked = entry
                .output_record_id
                .as_deref()
                .is_some_and(|oid| linked_ids.contains(oid))
                || linked_paths.contains(&entry.rel_path);
            if is_linked {
                linked_kept += 1;
            } else {
                unlinked.push(entry);
            }
        }
        (unlinked, linked_kept)
    }

    /// Returns the transitive list of work item IDs (in project order) that depend on
    /// `parent_id` via `WorkInput::WorkItemOutput`.
    #[cfg(test)]
    pub fn dependent_work_items(&self, parent_id: &str) -> Vec<String> {
        let mut affected: HashSet<String> = HashSet::new();
        affected.insert(parent_id.to_owned());
        let mut changed = true;
        while changed {
            changed = false;
            for item in &self.work_items {
                if affected.contains(&item.id) {
                    continue;
                }
                let depends =
                    item.inputs
                        .iter()
                        .chain(item.audio.inputs.iter())
                        .any(|inp| match inp {
                            WorkInput::WorkItemOutput { work_item_id, .. } => {
                                affected.contains(work_item_id)
                            }
                            _ => false,
                        });
                if depends {
                    affected.insert(item.id.clone());
                    changed = true;
                }
            }
        }
        affected.remove(parent_id);
        self.work_items
            .iter()
            .filter(|w| affected.contains(&w.id))
            .map(|w| w.id.clone())
            .collect()
    }

    /// Restores ONLY the target work item from `record_id` (without recreating upstream work
    /// items). Any `WorkInput::WorkItemOutput` or `WorkInput::OutputRef` references whose files
    /// are still retained stay linked as `OutputRef`; any deleted/replaced assets, upstream
    /// outputs, or prompt files are recovered from `record.provenance_blobs` into the project.
    pub fn restore_single_work_item_from_record(
        &mut self,
        record_id: &str,
        project_root: Option<&Path>,
    ) -> Result<RestoreOutcome, String> {
        let record = self
            .output_history
            .iter()
            .find(|r| r.id == record_id)
            .cloned()
            .ok_or_else(|| format!("Output record `{record_id}` not found"))?;

        let orig_snapshot = record.work_item_snapshot.clone();
        let mut item = orig_snapshot.clone();
        let final_id = self.next_work_item_id("wi");
        let ext = Path::new(&item.output_path)
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_else(|| item.kind.default_output_ext())
            .to_owned();
        let unique_name = self.next_unique_restore_name(&item.name);
        let unique_path = self.next_uuid_output_path(project_root, &ext);

        item.id = final_id.clone();
        item.name = unique_name;
        item.output_path = unique_path;

        let mut outcome = RestoreOutcome {
            restored_work_item_ids: vec![final_id],
            restored_files: Vec::new(),
            missing_files: Vec::new(),
        };

        let resolve_inputs_for_single = |inputs: Vec<WorkInput>,
                                         output_history: &[OutputRecord],
                                         work_items: &[WorkItem],
                                         assets_dir: &str,
                                         outcome: &mut RestoreOutcome|
         -> Vec<WorkInput> {
            let mut out = Vec::with_capacity(inputs.len());
            for inp in inputs {
                match inp {
                    WorkInput::WorkItemOutput { work_item_id, role } => {
                        let existing_rec = output_history
                            .iter()
                            .find(|r| {
                                r.work_item_id == work_item_id
                                    && project_root.is_none_or(|root| root.join(&r.path).is_file())
                            })
                            .or_else(|| {
                                record
                                    .upstream_snapshots
                                    .iter()
                                    .find(|u| u.id == work_item_id)
                                    .and_then(|up_snap| {
                                        output_history.iter().find(|r| {
                                            r.path == up_snap.output_path
                                                && project_root
                                                    .is_none_or(|root| root.join(&r.path).is_file())
                                        })
                                    })
                            });
                        if let Some(up_rec) = existing_rec {
                            out.push(WorkInput::OutputRef {
                                output_id: up_rec.id.clone(),
                                role,
                            });
                        } else if let Some(up_snap) = record
                            .upstream_snapshots
                            .iter()
                            .find(|u| u.id == work_item_id)
                        {
                            let restored_path = recover_input_path_from_provenance(
                                project_root,
                                assets_dir,
                                &record.provenance_blobs,
                                &up_snap.output_path,
                                None,
                                true,
                                outcome,
                            );
                            out.push(WorkInput::AssetFile {
                                path: restored_path,
                                role,
                            });
                        } else if work_items.iter().any(|w| w.id == work_item_id) {
                            out.push(WorkInput::WorkItemOutput { work_item_id, role });
                        } else {
                            outcome
                                .missing_files
                                .push(format!("upstream work item ({work_item_id})"));
                            out.push(WorkInput::WorkItemOutput { work_item_id, role });
                        }
                    }
                    WorkInput::OutputRef { output_id, role } => {
                        let still_present = output_history
                            .iter()
                            .find(|r| r.id == output_id)
                            .is_some_and(|r| {
                                project_root.is_none_or(|root| root.join(&r.path).is_file())
                            });
                        if still_present {
                            out.push(WorkInput::OutputRef { output_id, role });
                        } else if let Some(blob) = record
                            .provenance_blobs
                            .iter()
                            .find(|b| b.output_record_id.as_deref() == Some(output_id.as_str()))
                        {
                            let restored_path = recover_input_path_from_provenance(
                                project_root,
                                assets_dir,
                                &record.provenance_blobs,
                                &blob.original_path,
                                Some(output_id.as_str()),
                                true,
                                outcome,
                            );
                            out.push(WorkInput::AssetFile {
                                path: restored_path,
                                role,
                            });
                        } else {
                            outcome.missing_files.push(format!("output ({output_id})"));
                            out.push(WorkInput::OutputRef { output_id, role });
                        }
                    }
                    WorkInput::AssetFile { path, role } => {
                        let restored_path = recover_input_path_from_provenance(
                            project_root,
                            assets_dir,
                            &record.provenance_blobs,
                            &path,
                            None,
                            false,
                            outcome,
                        );
                        out.push(WorkInput::AssetFile {
                            path: restored_path,
                            role,
                        });
                    }
                }
            }
            out
        };

        item.inputs = resolve_inputs_for_single(
            item.inputs,
            &self.output_history,
            &self.work_items,
            &self.assets_dir,
            &mut outcome,
        );
        item.audio.inputs = resolve_inputs_for_single(
            item.audio.inputs,
            &self.output_history,
            &self.work_items,
            &self.assets_dir,
            &mut outcome,
        );
        if let Some(pf) = item.prompt_file.clone() {
            let restored_pf = recover_input_path_from_provenance(
                project_root,
                &self.assets_dir,
                &record.provenance_blobs,
                &pf,
                None,
                false,
                &mut outcome,
            );
            item.prompt_file = Some(restored_pf);
        }
        let llm_model = record
            .system_snapshot
            .as_ref()
            .map(|s| s.local_llm.model_id.as_str())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(self.system.local_llm.model_id.as_str());
        refresh_restored_expansion_hashes(&orig_snapshot, &mut item, llm_model);

        self.work_items.push(item);
        Ok(outcome)
    }

    pub fn next_output_record_id(&self) -> String {
        loop {
            let candidate = new_uuid_v4();
            if !self.output_history.iter().any(|o| o.id == candidate) {
                return candidate;
            }
        }
    }

    /// Appends an immutable `OutputRecord` provenance bundle capturing the full work item
    /// snapshot, transitive upstream snapshots, and current `SystemConfig`.
    #[cfg(test)]
    pub fn record_output(
        &mut self,
        output_path: String,
        size_bytes: u64,
        produced_item: WorkItem,
        upstream_items: Vec<WorkItem>,
    ) -> OutputRecord {
        self.record_output_with_provenance(
            output_path,
            size_bytes,
            produced_item,
            upstream_items,
            Vec::new(),
        )
    }

    /// Appends an immutable `OutputRecord` provenance bundle alongside content-addressed
    /// `ProvenanceBlob` backups of every input file used to generate the output.
    #[cfg(test)]
    pub fn record_output_with_provenance(
        &mut self,
        output_path: String,
        size_bytes: u64,
        produced_item: WorkItem,
        upstream_items: Vec<WorkItem>,
        provenance_blobs: Vec<ProvenanceBlob>,
    ) -> OutputRecord {
        self.record_output_with_display_name(
            output_path,
            size_bytes,
            produced_item,
            upstream_items,
            provenance_blobs,
            None,
        )
    }

    /// Appends an immutable `OutputRecord` with an optional explicit `display_name_override`
    /// (for variations or multi-image batches) and registers the new output at the top of
    /// `outputs_tree` when custom folder/order state exists.
    pub fn record_output_with_display_name(
        &mut self,
        output_path: String,
        size_bytes: u64,
        produced_item: WorkItem,
        upstream_items: Vec<WorkItem>,
        provenance_blobs: Vec<ProvenanceBlob>,
        display_name_override: Option<String>,
    ) -> OutputRecord {
        self.record_output_into_folder(
            output_path,
            size_bytes,
            produced_item,
            upstream_items,
            provenance_blobs,
            display_name_override,
            None,
        )
    }

    /// Appends an immutable `OutputRecord` and places it directly inside `target_folder_id`
    /// (if that folder still exists in `outputs_tree`, otherwise falling back to Outputs root).
    #[allow(clippy::too_many_arguments)]
    pub fn record_output_into_folder(
        &mut self,
        output_path: String,
        size_bytes: u64,
        mut produced_item: WorkItem,
        upstream_items: Vec<WorkItem>,
        provenance_blobs: Vec<ProvenanceBlob>,
        display_name_override: Option<String>,
        target_folder_id: Option<&str>,
    ) -> OutputRecord {
        let created_unix_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let clean_wi_name = strip_auto_name_suffixes(&produced_item.name).to_owned();
        if !clean_wi_name.is_empty() && clean_wi_name != produced_item.name {
            // Preserve clean base work item name in snapshot provenance so restoring never stacks suffixes.
            produced_item.name = clean_wi_name;
        }
        let desired_display = display_name_override
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| {
                if !produced_item.name.trim().is_empty() {
                    produced_item.name.clone()
                } else {
                    Path::new(&output_path)
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("Output")
                        .to_owned()
                }
            });
        let display_name = self.next_unique_output_display_name(&desired_display);
        let record = OutputRecord {
            id: self.next_output_record_id(),
            work_item_id: produced_item.id.clone(),
            work_item_name: produced_item.name.clone(),
            display_name,
            path: output_path,
            created_unix_secs,
            size_bytes,
            work_item_snapshot: produced_item,
            upstream_snapshots: upstream_items,
            system_snapshot: Some(self.system.clone()),
            provenance_blobs,
        };
        // Keep newest first in `output_history` so the Outputs list shows latest creations at top.
        self.output_history.insert(0, record.clone());
        let valid_target = target_folder_id.filter(|fid| self.outputs_tree.folder(fid).is_some());
        if valid_target.is_some()
            || !self.outputs_tree.children.is_empty()
            || !self.outputs_tree.folders.is_empty()
        {
            self.outputs_tree
                .insert_item_in_folder_quiet(record.id.clone(), valid_target, true);
        }
        record
    }

    pub fn latest_output_for_work_item(&self, work_item_id: &str) -> Option<&OutputRecord> {
        self.output_history
            .iter()
            .find(|r| r.work_item_id == work_item_id)
    }

    pub fn output_record_by_id(&self, record_id: &str) -> Option<&OutputRecord> {
        self.output_history.iter().find(|r| r.id == record_id)
    }

    pub fn output_record_by_path(&self, rel_path: &str) -> Option<&OutputRecord> {
        self.output_history.iter().find(|r| r.path == rel_path)
    }

    /// Captures a deep-cloned, immutable `QueuedWorkItem` snapshot of `work_item_id` (plus
    /// frozen snapshots of any transitive upstream `WorkItemOutput` dependencies) and appends
    /// it to `self.queued_items`. Editing or deleting the live work item afterwards never
    /// alters this queued entry.
    pub fn enqueue_work_item(&mut self, work_item_id: &str) -> Option<QueuedWorkItem> {
        self.enqueue_work_item_with_active(work_item_id, &BTreeMap::new())
    }

    /// Same as `enqueue_work_item`, but also checks `active_snapshots` (items currently
    /// executing in an active local or LAN run) so a downstream work item added mid-run links
    /// directly to the in-flight upstream snapshot instead of regenerating it redundantly.
    fn collect_upstream_snapshots_for_enqueue(
        &self,
        source: &WorkItem,
        active_snapshots: &BTreeMap<String, QueuedWorkItem>,
    ) -> (Vec<WorkItem>, BTreeMap<String, String>) {
        let mut upstream_snapshots: Vec<WorkItem> = Vec::new();
        let mut linked_queue_deps: BTreeMap<String, String> = BTreeMap::new();
        let mut seen: HashSet<String> = HashSet::new();
        seen.insert(source.id.clone());

        let mut stack: Vec<String> = Vec::new();
        let collect_refs = |w: &WorkItem, out: &mut Vec<String>| {
            let audio_slice: &[WorkInput] = if w.audio.enabled {
                &w.audio.inputs
            } else {
                &[]
            };
            for inp in w.inputs.iter().chain(audio_slice.iter()) {
                if let WorkInput::WorkItemOutput { work_item_id, .. } = inp {
                    out.push(work_item_id.clone());
                }
            }
        };
        collect_refs(source, &mut stack);

        while let Some(up_id) = stack.pop() {
            if !seen.insert(up_id.clone()) {
                continue;
            }
            if let Some(latest_queued) = self
                .queued_items
                .iter()
                .rev()
                .find(|q| q.source_work_item_id == up_id)
            {
                linked_queue_deps.insert(up_id.clone(), latest_queued.id.clone());
                let mut frozen = latest_queued.item.clone();
                frozen.id = up_id.clone();
                collect_refs(&frozen, &mut stack);
                upstream_snapshots.push(frozen);
                for gp in &latest_queued.upstream_snapshots {
                    if seen.insert(gp.id.clone()) {
                        upstream_snapshots.push(gp.clone());
                    }
                }
            } else if let Some(active_q) = active_snapshots
                .values()
                .rev()
                .find(|q| q.source_work_item_id == up_id)
            {
                linked_queue_deps.insert(up_id.clone(), active_q.id.clone());
                let mut frozen = active_q.item.clone();
                frozen.id = up_id.clone();
                collect_refs(&frozen, &mut stack);
                upstream_snapshots.push(frozen);
                for gp in &active_q.upstream_snapshots {
                    if seen.insert(gp.id.clone()) {
                        upstream_snapshots.push(gp.clone());
                    }
                }
            } else if let Some(live_up) = self.work_items.iter().find(|w| w.id == up_id) {
                collect_refs(live_up, &mut stack);
                upstream_snapshots.push(live_up.clone());
            }
        }
        (upstream_snapshots, linked_queue_deps)
    }

    pub fn enqueue_work_item_with_active(
        &mut self,
        work_item_id: &str,
        active_snapshots: &BTreeMap<String, QueuedWorkItem>,
    ) -> Option<QueuedWorkItem> {
        let source = self
            .work_items
            .iter()
            .find(|w| w.id == work_item_id)?
            .clone();
        if matches!(
            source.kind,
            WorkItemKind::CharacterDataset | WorkItemKind::Story
        ) {
            return None;
        }
        let (upstream_snapshots, linked_queue_deps) =
            self.collect_upstream_snapshots_for_enqueue(&source, active_snapshots);

        let entry = QueuedWorkItem {
            id: new_uuid_v4(),
            source_work_item_id: source.id.clone(),
            item: source,
            upstream_snapshots,
            linked_queue_deps,
            variation_of: None,
            variation_batch_id: None,
            variation_index: None,
            character_shot_id: None,
        };
        self.queued_items.push(entry.clone());
        Some(entry)
    }

    /// Appends `seeds.len()` immutable seed-variation `QueuedWorkItem` snapshots of
    /// `base_work_item_id` into `self.queued_items` without modifying `self.work_items`.
    /// All variations share a `variation_batch_id` so upstream dependencies are planned once
    /// when run together, while each entry remains self-contained if others are removed with `-`.
    pub fn enqueue_variations_with_active(
        &mut self,
        base_work_item_id: &str,
        seeds: &[u64],
        audio_seeds: Option<&[u64]>,
        active_snapshots: &BTreeMap<String, QueuedWorkItem>,
    ) -> Option<Vec<QueuedWorkItem>> {
        if seeds.is_empty() {
            return None;
        }
        let source = self
            .work_items
            .iter()
            .find(|w| w.id == base_work_item_id)?
            .clone();
        if matches!(
            source.kind,
            WorkItemKind::VideoConcat
                | WorkItemKind::LoraTrain
                | WorkItemKind::CharacterDataset
                | WorkItemKind::Story
        ) {
            return None;
        }
        let (upstream_snapshots, linked_queue_deps) =
            self.collect_upstream_snapshots_for_enqueue(&source, active_snapshots);

        let batch_id = new_uuid_v4();
        let clean_base_name = strip_auto_name_suffixes(&source.name).to_owned();
        let mut used_paths: HashSet<String> = HashSet::with_capacity(seeds.len());
        let mut added = Vec::with_capacity(seeds.len());
        let total = seeds.len();

        for (idx, &seed) in seeds.iter().enumerate() {
            let mut item = source.clone();
            // Keep `item.name` clean (never append `(seed XXXX)` to work item name so restoring
            // or re-running variations never stacks `(seed XXXX) (seed YYYY)`).
            item.name = clean_base_name.clone();
            item.tuning.seed = seed;
            if item.kind == WorkItemKind::VideoGenerate
                && item.audio.enabled
                && let Some(a_seed) = audio_seeds.and_then(|s| s.get(idx).copied())
            {
                item.audio.tuning.seed = a_seed;
            }
            let base_out = variation_output_path(&source.output_path, seed);
            let mut out_path = base_out.clone();
            let mut collision_n = 2usize;
            while !used_paths.insert(out_path.to_ascii_lowercase()) {
                out_path = match base_out.rsplit_once('.') {
                    Some((stem, ext)) => format!("{stem}-v{collision_n}.{ext}"),
                    None => format!("{base_out}-v{collision_n}"),
                };
                collision_n += 1;
            }
            item.output_path = out_path;

            let entry = QueuedWorkItem {
                id: new_uuid_v4(),
                source_work_item_id: source.id.clone(),
                item,
                upstream_snapshots: upstream_snapshots.clone(),
                linked_queue_deps: linked_queue_deps.clone(),
                variation_of: Some(source.id.clone()),
                variation_batch_id: Some(batch_id.clone()),
                variation_index: Some((idx + 1, total)),
                character_shot_id: None,
            };
            self.queued_items.push(entry.clone());
            added.push(entry);
        }
        Some(added)
    }

    /// Expands a `WorkItemKind::CharacterDataset` work item's requested stage/shot subset into
    /// standard immutable `ImageGenerate` `QueuedWorkItem` snapshots so every shot runs through
    /// existing image adapters (CUDA/ROCm/MPS/MLX + LAN offload + PipelineManager reuse).
    pub fn enqueue_character_shots_with_active(
        &mut self,
        char_work_item_id: &str,
        mode: &CharacterRunMode,
        active_snapshots: &BTreeMap<String, QueuedWorkItem>,
    ) -> Result<Vec<QueuedWorkItem>, String> {
        let Some(source) = self
            .work_items
            .iter()
            .find(|w| w.id == char_work_item_id)
            .cloned()
        else {
            return Err("Selected character work item no longer exists.".to_owned());
        };
        if source.kind != WorkItemKind::CharacterDataset {
            return Err("Work item is not a Character Dataset item.".to_owned());
        }
        if source.model_id.trim().is_empty() {
            return Err("Select a reference-capable image model before running shots.".to_owned());
        }
        let hero_inputs: Vec<WorkInput> = source
            .inputs
            .iter()
            .filter(|inp| matches!(inp.role(), InputRole::Reference | InputRole::Anchor))
            .cloned()
            .collect();
        if hero_inputs.is_empty() {
            return Err(
                "Attach a Hero character reference image before generating shots.".to_owned(),
            );
        }

        let cfg = &source.tuning.character_dataset;
        let promoted_anchors = cfg.promoted_anchor_outputs();
        let ref_support =
            crate::models::character_reference_support(source.adapter, &source.model_id);
        let (upstream_snapshots, linked_queue_deps) =
            self.collect_upstream_snapshots_for_enqueue(&source, active_snapshots);
        let batch_id = new_uuid_v4();
        let clean_char_name = if cfg.character_name.trim().is_empty() {
            strip_auto_name_suffixes(&source.name).to_owned()
        } else {
            cfg.character_name.trim().to_owned()
        };

        let model_profile =
            CharacterModelProfile::resolve(source.adapter, &source.model_id, cfg.domain);
        let max_total_refs = model_profile.max_references.max(1);
        let effective_neg = cfg.effective_negative_prompt(source.adapter, &source.model_id);

        // Special path: Stage 1 2x2 turnaround grid auto-split mode (for Stage1Anchors and AllEnabled).
        let use_grid_stage1 = cfg.use_turnaround_grid_stage1
            && matches!(
                mode,
                CharacterRunMode::Stage1Anchors | CharacterRunMode::AllEnabled
            );
        let mut pre_grid_entry: Option<QueuedWorkItem> = None;
        if use_grid_stage1 {
            let mut grid_item = source.clone();
            grid_item.kind = WorkItemKind::ImageGenerate;
            grid_item.name = format!("{clean_char_name} — Turnaround 2x2");
            grid_item.prompt = cfg.compose_turnaround_grid_prompt(source.adapter, &source.model_id);
            grid_item.negative_prompt = effective_neg.clone();
            grid_item.prompt_file = None;
            grid_item.expanded_prompt = None;
            grid_item.expanded_negative_prompt = None;
            grid_item.expanded_source_hash = None;
            grid_item.expand_prompt = false;
            grid_item.input_descriptions.clear();
            grid_item.input_description_hashes.clear();
            grid_item.tuning.character_dataset = CharacterDatasetConfig::default();
            grid_item.tuning.width = crate::models::snap_dimension_to_grid(source.adapter, 1536);
            grid_item.tuning.height = crate::models::snap_dimension_to_grid(source.adapter, 1536);
            grid_item.tuning.num_images_per_prompt = 1;
            if grid_item.tuning.max_reference_dim.is_none() {
                grid_item.tuning.max_reference_dim = Some(model_profile.default_max_ref_dim);
            }
            let mut grid_inputs: Vec<WorkInput> = hero_inputs
                .iter()
                .take(1)
                .map(|inp| inp.with_role(InputRole::Reference))
                .collect();
            if ref_support == crate::models::ReferenceSupport::MultiRef {
                for tag in &cfg.concept_tags {
                    if tag.anchor_in_stage1
                        && let Some(ref_inp) = &tag.reference_input
                        && grid_inputs.len() < max_total_refs
                    {
                        let norm = ref_inp.with_role(InputRole::Reference);
                        if !grid_inputs.contains(&norm) {
                            grid_inputs.push(norm);
                        }
                    }
                }
            }
            for inp in &source.inputs {
                if inp.role() == InputRole::Lora {
                    grid_inputs.push(inp.clone());
                }
            }
            let grid_has_ref = grid_inputs.iter().any(|i| i.role() == InputRole::Reference);
            grid_item.inputs = grid_inputs;
            let supports_ip_adapter = matches!(source.adapter, ModelAdapter::Sdxl)
                || (source.adapter == ModelAdapter::Flux1
                    && !source.model_id.to_ascii_lowercase().contains("kontext"));
            if cfg.use_ip_adapter && supports_ip_adapter && grid_has_ref {
                grid_item.tuning.extra.insert(
                    "ip_adapter_enabled".to_owned(),
                    serde_json::Value::Bool(true),
                );
                grid_item.tuning.extra.insert(
                    "ip_adapter_scale".to_owned(),
                    serde_json::json!(cfg.ip_adapter_scale.clamp(0.0, 2.0)),
                );
            }
            grid_item.output_path = format!(
                "{}/{}.png",
                self.output_dir.trim_end_matches('/'),
                new_uuid_v4()
            );
            let entry = QueuedWorkItem {
                id: new_uuid_v4(),
                source_work_item_id: source.id.clone(),
                item: grid_item,
                upstream_snapshots: upstream_snapshots.clone(),
                linked_queue_deps: linked_queue_deps.clone(),
                variation_of: Some(source.id.clone()),
                variation_batch_id: Some(batch_id.clone()),
                variation_index: Some((1, 1)),
                character_shot_id: Some("__turnaround_grid__".to_owned()),
            };
            if *mode == CharacterRunMode::Stage1Anchors {
                self.queued_items.push(entry.clone());
                return Ok(vec![entry]);
            }
            pre_grid_entry = Some(entry);
        }

        // Collect target shots.
        let mut target_shots: Vec<CharacterShotSpec> = match mode {
            CharacterRunMode::Stage1Anchors => cfg
                .shots
                .iter()
                .filter(|s| s.stage == CharacterStage::Stage1Anchor && s.enabled)
                .cloned()
                .collect(),
            CharacterRunMode::Stage2Dataset => cfg
                .shots
                .iter()
                .filter(|s| s.stage == CharacterStage::Stage2Dataset && s.enabled)
                .cloned()
                .collect(),
            CharacterRunMode::AllEnabled => cfg
                .shots
                .iter()
                .filter(|s| {
                    s.enabled && !(use_grid_stage1 && s.stage == CharacterStage::Stage1Anchor)
                })
                .cloned()
                .collect(),
            CharacterRunMode::SingleShot { shot_id, .. } => cfg
                .shots
                .iter()
                .filter(|s| &s.id == shot_id)
                .cloned()
                .collect(),
        };
        if target_shots.is_empty() && pre_grid_entry.is_none() {
            return Err("No enabled shots match the selected stage.".to_owned());
        }

        let stage2_k = match mode {
            CharacterRunMode::SingleShot { .. } | CharacterRunMode::Stage1Anchors => 1usize,
            _ => cfg
                .candidates_per_shot
                .clamp(1, character_presets::MAX_CANDIDATES_PER_SHOT) as usize,
        };
        let reroll = matches!(
            mode,
            CharacterRunMode::SingleShot {
                reroll_seed: true,
                ..
            }
        );

        let k_for_shot = |shot: &CharacterShotSpec| -> usize {
            if shot.stage == CharacterStage::Stage1Anchor {
                1
            } else {
                stage2_k
            }
        };
        let total_jobs: usize = usize::from(pre_grid_entry.is_some())
            + target_shots.iter().map(k_for_shot).sum::<usize>();
        let mut added = Vec::with_capacity(total_jobs);
        let mut job_idx = 0usize;
        if let Some(mut grid_entry) = pre_grid_entry {
            job_idx += 1;
            grid_entry.variation_index = Some((job_idx, total_jobs));
            self.queued_items.push(grid_entry.clone());
            added.push(grid_entry);
        }

        for shot in &mut target_shots {
            let shot_k = k_for_shot(shot);
            // Collect optional dedicated reference photos for secondary concept tags active on this shot.
            // Keep `(tag_id, WorkInput)` pairs so we can assign exact 1-based reference slots AFTER
            // character references (`[Hero(s), Promoted Anchors..., Tag Refs...]`).
            let mut tag_ref_entries: Vec<(String, WorkInput)> = Vec::new();
            if ref_support == crate::models::ReferenceSupport::MultiRef {
                for tag in cfg.active_tags_for_shot(shot) {
                    if let Some(ref_inp) = &tag.reference_input {
                        let normalized = ref_inp.with_role(InputRole::Reference);
                        tag_ref_entries.push((tag.id.clone(), normalized));
                    }
                }
            }
            // Count distinct dedicated tag reference inputs not already in `hero_inputs` so we reserve
            // their slots before filling remaining slots with promoted Stage 1 anchors.
            let max_hero_refs = if ref_support == crate::models::ReferenceSupport::MultiRef {
                2.min(max_total_refs)
            } else {
                1
            };
            let hero_slice: Vec<WorkInput> = hero_inputs
                .iter()
                .take(max_hero_refs)
                .map(|inp| inp.with_role(InputRole::Reference))
                .collect();
            let mut unique_tag_refs: Vec<WorkInput> = Vec::new();
            for (_, inp) in &tag_ref_entries {
                if !hero_slice.contains(inp) && !unique_tag_refs.contains(inp) {
                    unique_tag_refs.push(inp.clone());
                }
            }
            let reserved_tag_slots = unique_tag_refs
                .len()
                .min(max_total_refs.saturating_sub(hero_slice.len().max(1)));
            let max_char_refs = max_total_refs.saturating_sub(reserved_tag_slots).max(1);

            // Determine reference inputs for this shot:
            // - Character references ALWAYS occupy slots `1..=char_ref_count` (`Hero(s)` + closest
            //   promoted Stage 1 anchors).
            // - Dedicated concept tag reference photos occupy slots `(char_ref_count + 1)..=total_refs`,
            //   so identity leads (`Picture 1/2/3`, `<image1>`, `image 1..N`) only cite character
            //   references and each tag clause cites its exact accessory reference image slot!
            let mut shot_inputs: Vec<WorkInput> = Vec::new();
            if shot.stage == CharacterStage::Stage2Dataset && !promoted_anchors.is_empty() {
                if ref_support == crate::models::ReferenceSupport::MultiRef {
                    for inp in hero_slice.iter().take(max_char_refs) {
                        shot_inputs.push(inp.clone());
                    }
                    // Prioritize closest-angle & matching-scale promoted anchors (full-body L/R/Front
                    // anchors prioritized for FullBody shots; face anchors prioritized for portraits).
                    let shot_is_fb = shot.category == CharacterShotCategory::FullBody;
                    let mut ranked_anchors: Vec<(u8, usize, &str)> = promoted_anchors
                        .iter()
                        .enumerate()
                        .filter(|(_, (oid, _, _, _))| self.output_record_by_id(oid).is_some())
                        .map(|(idx, (oid, _, yaw, cat))| {
                            let anchor_is_fb = *cat == CharacterShotCategory::FullBody;
                            let same_side = (shot.expected_yaw.ends_with("_right")
                                && yaw.ends_with("_right"))
                                || (shot.expected_yaw.ends_with("_left") && yaw.ends_with("_left"));
                            let exact_yaw = yaw == &shot.expected_yaw;
                            let prio = if shot_is_fb {
                                if anchor_is_fb && (exact_yaw || same_side) {
                                    0
                                } else if anchor_is_fb || (!anchor_is_fb && exact_yaw) {
                                    1
                                } else if same_side {
                                    2
                                } else {
                                    3
                                }
                            } else if !anchor_is_fb && exact_yaw {
                                0
                            } else if !anchor_is_fb && same_side {
                                1
                            } else if !anchor_is_fb
                                && shot.expected_yaw.starts_with("profile")
                                && yaw.starts_with("profile")
                            {
                                2
                            } else if !anchor_is_fb {
                                3
                            } else {
                                4
                            };
                            (prio, idx, oid.as_str())
                        })
                        .collect();
                    ranked_anchors.sort_by_key(|&(prio, idx, _)| (prio, idx));
                    for (_, _, anchor_out_id) in ranked_anchors {
                        if shot_inputs.len() >= max_char_refs {
                            break;
                        }
                        shot_inputs.push(WorkInput::OutputRef {
                            output_id: anchor_out_id.to_owned(),
                            role: InputRole::Reference,
                        });
                    }
                } else {
                    // Single-ref model (e.g. FLUX.1-Kontext): prefer matching scale+yaw first, then
                    // exact yaw or broad profile/full-body match, then primary Hero.
                    let shot_is_fb = shot.category == CharacterShotCategory::FullBody;
                    let matched_anchor = promoted_anchors
                        .iter()
                        .find(|(oid, _, yaw, cat)| {
                            self.output_record_by_id(oid).is_some()
                                && (*cat == CharacterShotCategory::FullBody) == shot_is_fb
                                && yaw == &shot.expected_yaw
                        })
                        .or_else(|| {
                            promoted_anchors.iter().find(|(oid, _, yaw, _)| {
                                self.output_record_by_id(oid).is_some() && yaw == &shot.expected_yaw
                            })
                        })
                        .or_else(|| {
                            promoted_anchors.iter().find(|(oid, _, yaw, cat)| {
                                self.output_record_by_id(oid).is_some()
                                    && ((shot.expected_yaw.starts_with("profile")
                                        && yaw.starts_with("profile"))
                                        || (shot_is_fb && *cat == CharacterShotCategory::FullBody))
                            })
                        });
                    if let Some((oid, _, _, _)) = matched_anchor {
                        shot_inputs.push(WorkInput::OutputRef {
                            output_id: oid.clone(),
                            role: InputRole::Reference,
                        });
                    } else if let Some(first_hero) = hero_inputs.first() {
                        shot_inputs.push(first_hero.with_role(InputRole::Reference));
                    }
                }
            } else {
                for inp in hero_slice.iter().take(max_char_refs) {
                    shot_inputs.push(inp.clone());
                }
            }

            let char_ref_count = shot_inputs.len().max(1);

            // Append dedicated concept tag reference photos AFTER character references and record
            // their exact 1-based image slot indices.
            let mut tag_ref_slots: Vec<(String, usize)> = Vec::new();
            for (tag_id, tag_inp) in &tag_ref_entries {
                if let Some(pos) = shot_inputs.iter().position(|x| x == tag_inp) {
                    tag_ref_slots.push((tag_id.clone(), pos + 1));
                } else if shot_inputs.len() < max_total_refs {
                    shot_inputs.push(tag_inp.clone());
                    tag_ref_slots.push((tag_id.clone(), shot_inputs.len()));
                }
            }

            // Preserve any chained LoRA inputs attached to the Character item (supports Round-2 Bootstrap LoRA!).
            for inp in &source.inputs {
                if inp.role() == InputRole::Lora {
                    shot_inputs.push(inp.clone());
                }
            }

            let ref_count = shot_inputs
                .iter()
                .filter(|i| i.role() == InputRole::Reference)
                .count();
            let composed_prompt = cfg.compose_shot_prompt_with_refs(
                source.adapter,
                &source.model_id,
                shot,
                char_ref_count,
                &tag_ref_slots,
            );
            let snapped_w = crate::models::snap_dimension_to_grid(source.adapter, shot.width);
            let snapped_h = crate::models::snap_dimension_to_grid(source.adapter, shot.height);

            // Derive fresh non-colliding seeds for rerolls or K > 1 candidates.
            let existing_seeds: HashSet<u64> = cfg
                .candidates
                .get(&shot.id)
                .map(|v| v.iter().map(|c| c.seed).collect())
                .unwrap_or_default();
            let base_seed = if reroll || existing_seeds.contains(&shot.seed) {
                let fresh = crate::workspace::random_unique_seeds(1, shot.seed);
                fresh
                    .into_iter()
                    .next()
                    .unwrap_or(shot.seed.wrapping_add(137))
            } else {
                shot.seed
            };
            let seeds: Vec<u64> = if shot_k == 1 {
                vec![base_seed]
            } else {
                let mut v = vec![base_seed];
                let extras = crate::workspace::random_unique_seeds(shot_k - 1, base_seed);
                v.extend(extras);
                v
            };

            for seed in seeds {
                job_idx += 1;
                let mut step_item = source.clone();
                step_item.kind = WorkItemKind::ImageGenerate;
                step_item.name = format!("{clean_char_name} — {}", shot.label);
                step_item.prompt = composed_prompt.clone();
                step_item.negative_prompt = effective_neg.clone();
                step_item.prompt_file = None;
                step_item.expanded_prompt = None;
                step_item.expanded_negative_prompt = None;
                step_item.expanded_source_hash = None;
                step_item.expand_prompt = false;
                step_item.inputs = shot_inputs.clone();
                step_item.input_descriptions.clear();
                step_item.input_description_hashes.clear();
                step_item.tuning.character_dataset = CharacterDatasetConfig::default();
                step_item.tuning.seed = seed;
                step_item.tuning.width = snapped_w;
                step_item.tuning.height = snapped_h;
                step_item.tuning.num_images_per_prompt = 1;
                if step_item.tuning.max_reference_dim.is_none() {
                    step_item.tuning.max_reference_dim = Some(model_profile.default_max_ref_dim);
                }
                let supports_ip_adapter = matches!(source.adapter, ModelAdapter::Sdxl)
                    || (source.adapter == ModelAdapter::Flux1
                        && !source.model_id.to_ascii_lowercase().contains("kontext"));
                if cfg.use_ip_adapter && supports_ip_adapter && ref_count > 0 {
                    step_item.tuning.extra.insert(
                        "ip_adapter_enabled".to_owned(),
                        serde_json::Value::Bool(true),
                    );
                    step_item.tuning.extra.insert(
                        "ip_adapter_scale".to_owned(),
                        serde_json::json!(cfg.ip_adapter_scale.clamp(0.0, 2.0)),
                    );
                }
                step_item.output_path = format!(
                    "{}/{}.png",
                    self.output_dir.trim_end_matches('/'),
                    new_uuid_v4()
                );

                let entry = QueuedWorkItem {
                    id: new_uuid_v4(),
                    source_work_item_id: source.id.clone(),
                    item: step_item,
                    upstream_snapshots: upstream_snapshots.clone(),
                    linked_queue_deps: linked_queue_deps.clone(),
                    variation_of: Some(source.id.clone()),
                    variation_batch_id: Some(batch_id.clone()),
                    variation_index: Some((job_idx, total_jobs)),
                    character_shot_id: Some(shot.id.clone()),
                };
                self.queued_items.push(entry.clone());
                added.push(entry);
            }
        }

        Ok(added)
    }

    /// Removes a specific queued entry by its unique `QueuedWorkItem::id`.
    pub fn remove_queued_item(&mut self, queue_entry_id: &str) -> Option<QueuedWorkItem> {
        let pos = self
            .queued_items
            .iter()
            .position(|q| q.id == queue_entry_id)?;
        Some(self.queued_items.remove(pos))
    }

    /// Counts how many pending immutable snapshots in `self.queued_items` originated from
    /// `work_item_id`.
    pub fn queued_count_for_work_item(&self, work_item_id: &str) -> usize {
        self.queued_items
            .iter()
            .filter(|q| q.source_work_item_id == work_item_id)
            .count()
    }

    /// Restores the work item (and any upstream work items in its immutable provenance bundle)
    /// as brand-new work items with fresh UUIDs, remapping internal `WorkItemOutput` links and
    /// recovering any deleted/replaced assets, external `OutputRef` inputs, or prompt files
    /// from `record.provenance_blobs`.
    pub fn restore_from_output_record(
        &mut self,
        record_id: &str,
        project_root: Option<&Path>,
    ) -> Result<RestoreOutcome, String> {
        let record = self
            .output_history
            .iter()
            .find(|r| r.id == record_id)
            .cloned()
            .ok_or_else(|| format!("Output record `{record_id}` not found"))?;

        let mut snapshots = record.upstream_snapshots.clone();
        snapshots.push(record.work_item_snapshot.clone());

        let mut id_remap: BTreeMap<String, String> = BTreeMap::new();
        let mut outcome = RestoreOutcome {
            restored_work_item_ids: Vec::with_capacity(snapshots.len()),
            restored_files: Vec::new(),
            missing_files: Vec::new(),
        };

        let llm_model = record
            .system_snapshot
            .as_ref()
            .map(|s| s.local_llm.model_id.as_str())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(self.system.local_llm.model_id.as_str());

        for mut item in snapshots {
            let orig_snapshot = item.clone();
            let old_id = item.id.clone();
            let final_id = self.next_work_item_id("wi");
            let ext = Path::new(&item.output_path)
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or_else(|| item.kind.default_output_ext())
                .to_owned();
            let unique_name = self.next_unique_restore_name(&item.name);
            let unique_path = self.next_uuid_output_path(project_root, &ext);

            id_remap.insert(old_id, final_id.clone());
            item.id = final_id.clone();
            item.name = unique_name;
            item.output_path = unique_path;

            // Remap upstream WorkItemOutput links and restore any deleted assets / OutputRef files.
            let remap_inputs = |inputs: Vec<WorkInput>,
                                id_remap: &BTreeMap<String, String>,
                                output_history: &[OutputRecord],
                                assets_dir: &str,
                                outcome: &mut RestoreOutcome|
             -> Vec<WorkInput> {
                let mut out = Vec::with_capacity(inputs.len());
                for inp in inputs {
                    match inp {
                        WorkInput::WorkItemOutput { work_item_id, role } => {
                            let mapped = id_remap
                                .get(work_item_id.as_str())
                                .cloned()
                                .unwrap_or(work_item_id);
                            out.push(WorkInput::WorkItemOutput {
                                work_item_id: mapped,
                                role,
                            });
                        }
                        WorkInput::AssetFile { path, role } => {
                            let restored_path = recover_input_path_from_provenance(
                                project_root,
                                assets_dir,
                                &record.provenance_blobs,
                                &path,
                                None,
                                false,
                                outcome,
                            );
                            out.push(WorkInput::AssetFile {
                                path: restored_path,
                                role,
                            });
                        }
                        WorkInput::OutputRef { output_id, role } => {
                            let still_present = output_history
                                .iter()
                                .find(|r| r.id == output_id)
                                .is_some_and(|r| {
                                    project_root.is_none_or(|root| root.join(&r.path).is_file())
                                });
                            if still_present {
                                out.push(WorkInput::OutputRef { output_id, role });
                            } else if let Some(blob) = record
                                .provenance_blobs
                                .iter()
                                .find(|b| b.output_record_id.as_deref() == Some(output_id.as_str()))
                            {
                                let restored_path = recover_input_path_from_provenance(
                                    project_root,
                                    assets_dir,
                                    &record.provenance_blobs,
                                    &blob.original_path,
                                    Some(output_id.as_str()),
                                    true,
                                    outcome,
                                );
                                out.push(WorkInput::AssetFile {
                                    path: restored_path,
                                    role,
                                });
                            } else {
                                outcome.missing_files.push(format!("output ({output_id})"));
                                out.push(WorkInput::OutputRef { output_id, role });
                            }
                        }
                    }
                }
                out
            };

            item.inputs = remap_inputs(
                item.inputs,
                &id_remap,
                &self.output_history,
                &self.assets_dir,
                &mut outcome,
            );
            item.audio.inputs = remap_inputs(
                item.audio.inputs,
                &id_remap,
                &self.output_history,
                &self.assets_dir,
                &mut outcome,
            );
            if let Some(pf) = item.prompt_file.clone() {
                let restored_pf = recover_input_path_from_provenance(
                    project_root,
                    &self.assets_dir,
                    &record.provenance_blobs,
                    &pf,
                    None,
                    false,
                    &mut outcome,
                );
                item.prompt_file = Some(restored_pf);
            }
            refresh_restored_expansion_hashes(&orig_snapshot, &mut item, llm_model);

            self.work_items.push(item);
            outcome.restored_work_item_ids.push(final_id);
        }

        Ok(outcome)
    }

    /// Renames an output file on disk (keeping it in the same directory and preserving its
    /// extension if omitted) and updates `output_history` + any path-based references while
    /// keeping all UUID anchors (`OutputRecord.id`, `WorkInput::OutputRef`) intact.
    /// Returns `(old_rel_path, new_rel_path)`.
    #[cfg(test)]
    pub fn rename_output_file(
        &mut self,
        project_root: &Path,
        old_rel_path: &str,
        requested_name: &str,
    ) -> Result<(String, String), String> {
        let trimmed = requested_name.trim();
        if trimmed.is_empty() {
            return Err("Output filename cannot be empty".to_owned());
        }
        if trimmed.contains('/')
            || trimmed.contains('\\')
            || trimmed.contains("..")
            || trimmed.contains('\0')
        {
            return Err("Output filename cannot contain path separators or '..'".to_owned());
        }

        let old_path = Path::new(old_rel_path);
        let old_ext = old_path.extension().and_then(|e| e.to_str()).unwrap_or("");
        let new_file_name = if !old_ext.is_empty() && Path::new(trimmed).extension().is_none() {
            format!("{trimmed}.{old_ext}")
        } else {
            trimmed.to_owned()
        };

        let parent = old_path
            .parent()
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or_default();
        let new_rel = if parent.is_empty() {
            new_file_name
        } else {
            format!("{parent}/{new_file_name}")
        };
        validate_relative_path("output_path", &new_rel).map_err(|e| e.to_string())?;

        if new_rel == old_rel_path {
            return Ok((old_rel_path.to_owned(), new_rel));
        }

        let old_abs = project_root.join(old_rel_path);
        let new_abs = project_root.join(&new_rel);
        if new_abs.exists()
            || self
                .output_history
                .iter()
                .any(|r| r.path.eq_ignore_ascii_case(&new_rel) && r.path != old_rel_path)
            || self.work_items.iter().any(|w| {
                w.output_path.eq_ignore_ascii_case(&new_rel) && w.output_path != old_rel_path
            })
        {
            return Err(format!(
                "An output named `{new_rel}` already exists. Please choose a unique name."
            ));
        }
        if old_abs.is_file() {
            fs::rename(&old_abs, &new_abs)
                .map_err(|e| format!("Failed renaming output file on disk: {e}"))?;
        }

        for rec in &mut self.output_history {
            if rec.path == old_rel_path {
                rec.path = new_rel.clone();
            }
        }
        for wi in &mut self.work_items {
            if wi.output_path == old_rel_path {
                wi.output_path = new_rel.clone();
            }
            for inp in wi.inputs.iter_mut().chain(wi.audio.inputs.iter_mut()) {
                if let WorkInput::AssetFile { path, .. } = inp
                    && path == old_rel_path
                {
                    *path = new_rel.clone();
                }
            }
        }

        Ok((old_rel_path.to_owned(), new_rel))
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
        for rec in &self.output_history {
            validate_relative_path("output_history.path", &rec.path)?;
            for blob in &rec.provenance_blobs {
                validate_relative_path(
                    "output_history.provenance_blobs.original_path",
                    &blob.original_path,
                )?;
                validate_relative_path(
                    "output_history.provenance_blobs.blob_path",
                    &blob.blob_path,
                )?;
            }
            validate_work_item_paths(&rec.work_item_snapshot)?;
            for snap in &rec.upstream_snapshots {
                validate_work_item_paths(snap)?;
            }
        }
        let mut seen_ids = HashSet::new();
        for item in &self.work_items {
            if item.id.trim().is_empty() {
                return Err(ProjectError::EmptyWorkItemId);
            }
            if !seen_ids.insert(item.id.as_str()) {
                return Err(ProjectError::DuplicateWorkItemId(item.id.clone()));
            }
            validate_work_item_paths(item)?;
        }
        for q in &self.queued_items {
            validate_work_item_paths(&q.item)?;
            for snap in &q.upstream_snapshots {
                validate_work_item_paths(snap)?;
            }
        }
        if let Some(gf) = self.system.local_llm.gguf_file.as_deref()
            && !gf.trim().is_empty()
        {
            validate_relative_path("system.local_llm.gguf_file", gf)?;
        }
        if let Some(gf) = self.system.vision_llm.gguf_file.as_deref()
            && !gf.trim().is_empty()
        {
            validate_relative_path("system.vision_llm.gguf_file", gf)?;
        }
        if let Some(mf) = self.system.vision_llm.mmproj_file.as_deref()
            && !mf.trim().is_empty()
        {
            validate_relative_path("system.vision_llm.mmproj_file", mf)?;
        }
        self.assets_tree.validate("assets_tree")?;
        self.outputs_tree.validate("outputs_tree")?;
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
    fn load_unlocked(path: &Path) -> Result<ProjectHandle, ProjectError> {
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
        project.migrate_legacy_display_names();
        for item in &mut project.work_items {
            item.tuning.post_process.sanitize();
            if item.kind == WorkItemKind::CharacterDataset {
                item.tuning.character_dataset.sanitize();
            } else if item.kind == WorkItemKind::Story {
                item.tuning.story.sanitize();
            }
        }
        for q in &mut project.queued_items {
            q.item.tuning.post_process.sanitize();
            if q.item.kind == WorkItemKind::CharacterDataset {
                q.item.tuning.character_dataset.sanitize();
            }
            for snap in &mut q.upstream_snapshots {
                snap.tuning.post_process.sanitize();
                if snap.kind == WorkItemKind::CharacterDataset {
                    snap.tuning.character_dataset.sanitize();
                }
            }
        }
        project.validate()?;
        Ok(ProjectHandle { root, project })
    }

    pub fn load(path: &Path) -> Result<ProjectHandle, ProjectError> {
        let _guard = PROJECT_DISK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        Self::load_unlocked(path)
    }

    fn save_unlocked(&self, root: &Path) -> Result<(), ProjectError> {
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

    /// Validates and atomically writes `project.json` inside `root`.
    pub fn save(&self, root: &Path) -> Result<(), ProjectError> {
        let _guard = PROJECT_DISK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        self.save_unlocked(root)
    }

    /// Validates and atomically writes `project.json` inside `root` only if `generation` is
    /// strictly newer than the last saved generation for `root`, preventing out-of-order
    /// background save threads from clobbering newer edits with stale snapshots.
    pub fn save_with_generation(&self, root: &Path, generation: u64) -> Result<(), ProjectError> {
        static LAST_SAVED_GEN: std::sync::LazyLock<Mutex<std::collections::HashMap<PathBuf, u64>>> =
            std::sync::LazyLock::new(|| Mutex::new(std::collections::HashMap::new()));
        let _guard = PROJECT_DISK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut gens = LAST_SAVED_GEN.lock().unwrap_or_else(|e| e.into_inner());
        if gens
            .get(root)
            .is_some_and(|&prev| generation != 0 && generation < prev)
        {
            return Ok(());
        }
        self.save_unlocked(root)?;
        if generation != 0 {
            gens.insert(root.to_path_buf(), generation);
        }
        Ok(())
    }

    /// Atomically loads `project.json` for a non-active background project, records a completed
    /// `OutputRecord` (with full provenance, display name, optional output folder, and optional
    /// Character Studio candidate attachment), and writes the updated manifest back under
    /// `PROJECT_DISK_LOCK` so concurrent completions or project switches never race.
    #[allow(clippy::too_many_arguments)]
    pub fn record_background_output_with_character_on_disk(
        root: &Path,
        output_path: String,
        size_bytes: u64,
        produced_item: WorkItem,
        upstream_items: Vec<WorkItem>,
        provenance_blobs: Vec<ProvenanceBlob>,
        display_name_override: Option<String>,
        target_folder_id: Option<&str>,
        character_shot: Option<(&str, &str, u64)>,
    ) -> Result<(OutputRecord, Option<String>), ProjectError> {
        let _guard = PROJECT_DISK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut handle = Self::load_unlocked(root)?;
        let char_folder_id = character_shot.and_then(|(cid, _, _)| {
            handle
                .project
                .work_items
                .iter()
                .find(|w| w.id == cid)
                .and_then(|w| w.tuning.character_dataset.output_folder_id.clone())
                .filter(|fid| handle.project.outputs_tree.folder(fid).is_some())
        });
        let effective_folder = char_folder_id
            .as_deref()
            .or(target_folder_id)
            .map(str::to_owned);
        let rec = handle.project.record_output_into_folder(
            output_path.clone(),
            size_bytes,
            produced_item,
            upstream_items,
            provenance_blobs,
            display_name_override,
            effective_folder.as_deref(),
        );
        if let Some((char_id, shot_id, seed)) = character_shot
            && shot_id != "__turnaround_grid__"
            && let Some(char_wi) = handle
                .project
                .work_items
                .iter_mut()
                .find(|w| w.id == char_id)
        {
            char_wi.tuning.character_dataset.record_candidate(
                shot_id,
                rec.id.clone(),
                output_path,
                seed,
            );
        }
        handle.project.save_unlocked(root)?;
        Ok((rec, effective_folder))
    }

    /// Serializes a validated portable JSON manifest suitable for export.
    pub fn to_export_json(&self) -> Result<String, ProjectError> {
        self.validate()?;
        Ok(serde_json::to_string_pretty(self)?)
    }
}

/// Preserves prompt-expansion cache freshness across output restoration when input links are
/// remapped (e.g. `WorkItemOutput` -> `OutputRef` or remapped upstream IDs) without altering the
/// prompt, model, or visual reference content.
fn refresh_restored_expansion_hashes(orig: &WorkItem, restored: &mut WorkItem, llm_model_id: &str) {
    if restored.expanded_prompt.is_some()
        && orig.expanded_source_hash.as_deref()
            == Some(orig.expansion_fingerprint(llm_model_id).as_str())
    {
        restored.expanded_source_hash = Some(restored.expansion_fingerprint(llm_model_id));
    }
    if restored.audio.expanded_prompt.is_some() {
        let orig_ctx = orig.composite_prompt();
        if orig.audio.expanded_source_hash.as_deref()
            == Some(
                orig.audio
                    .expansion_fingerprint(&orig_ctx, llm_model_id)
                    .as_str(),
            )
        {
            let new_ctx = restored.composite_prompt();
            restored.audio.expanded_source_hash =
                Some(restored.audio.expansion_fingerprint(&new_ctx, llm_model_id));
        }
    }
}
