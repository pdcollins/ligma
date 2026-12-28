//! Portable path validation, filename sanitization, output allocation, and FNV-1a hashing.

use super::{ProjectError, WorkInput, WorkItem, new_uuid_v4};
use std::fs;
use std::io;
use std::path::{Component, Path};

pub(crate) const FNV1A_64_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;

/// Updates a running 64-bit FNV-1a hash with raw bytes.
pub(crate) fn fnv1a_64_update(mut hash: u64, bytes: &[u8]) -> u64 {
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Mixes a length-free field into a running 64-bit FNV-1a hash with a `0xff` separator byte.
pub(crate) fn fnv1a_64_mix_field(hash: &mut u64, bytes: &[u8]) {
    *hash = fnv1a_64_update(*hash, bytes);
    *hash = fnv1a_64_update(*hash, &[0xff]);
}

pub fn sanitize_name_for_output(name: &str, fallback_id: &str) -> String {
    let mut out = String::new();
    let mut prev_sep = false;
    for ch in name.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if (ch == '-' || ch == '_' || ch.is_whitespace()) && !out.is_empty() && !prev_sep {
            out.push('-');
            prev_sep = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    if out.is_empty() {
        sanitize_id_for_path(fallback_id)
    } else {
        out
    }
}

pub(super) fn sanitize_id_for_path(id: &str) -> String {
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

/// Returns `true` when `s` matches standard 36-character UUID syntax (`8-4-4-4-12` hex digits).
pub fn is_uuid_v4_str(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() != 36 {
        return false;
    }
    for (i, &b) in bytes.iter().enumerate() {
        if matches!(i, 8 | 13 | 18 | 23) {
            if b != b'-' {
                return false;
            }
        } else if !b.is_ascii_hexdigit() {
            return false;
        }
    }
    true
}

/// Strips trailing auto-generated naming suffixes (`(copy)`, `(copy N)`, `(restored)`,
/// `(restored N)`, `(seed N)`, `· seed N`) so duplicating, restoring, or running variations
/// never stacks suffixes like `Image 1 (seed 123) (seed 456)` or `Image 1 (copy) (copy)`.
pub fn strip_auto_name_suffixes(name: &str) -> &str {
    let original = name.trim();
    let mut cur = original;
    loop {
        let trimmed = cur.trim_end();
        let next = if let Some(head) = trimmed.strip_suffix(" (copy)") {
            Some(head)
        } else if let Some(head) = trimmed.strip_suffix(" (restored)") {
            Some(head)
        } else if let Some(inner) = trimmed.strip_suffix(')') {
            if let Some((head, num)) = inner.rsplit_once(" (copy ")
                && !num.is_empty()
                && num.bytes().all(|b| b.is_ascii_digit())
            {
                Some(head)
            } else if let Some((head, num)) = inner.rsplit_once(" (restored ")
                && !num.is_empty()
                && num.bytes().all(|b| b.is_ascii_digit())
            {
                Some(head)
            } else if let Some((head, num)) = inner.rsplit_once(" (seed ")
                && !num.is_empty()
                && num.bytes().all(|b| b.is_ascii_digit())
            {
                Some(head)
            } else {
                None
            }
        } else if let Some((head, num)) = trimmed.rsplit_once(" · seed ")
            && !num.is_empty()
            && num.bytes().all(|b| b.is_ascii_digit())
        {
            Some(head)
        } else {
            None
        };
        match next.map(str::trim_end) {
            Some(stripped) if !stripped.is_empty() && stripped.len() < cur.len() => {
                cur = stripped;
            }
            _ => break,
        }
    }
    cur
}

/// Derives a safe default export filename from a user-facing `display_name` while preserving
/// the extension from `fallback_rel_path` (unless already present on `display_name`).
pub fn sanitize_export_filename(display_name: &str, fallback_rel_path: &str) -> String {
    let fallback_leaf = Path::new(fallback_rel_path)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("export.png");
    let orig_ext = Path::new(fallback_leaf)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("");

    let mut clean = String::new();
    let mut prev_space = false;
    for ch in display_name.trim().chars() {
        if matches!(
            ch,
            '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|' | '\0'
        ) || ch.is_control()
        {
            if !clean.is_empty() && !prev_space {
                clean.push('-');
                prev_space = true;
            }
        } else if ch.is_whitespace() {
            if !clean.is_empty() && !prev_space {
                clean.push(' ');
                prev_space = true;
            }
        } else {
            clean.push(ch);
            prev_space = false;
        }
    }
    let clean = clean.trim_matches(|c: char| c == '.' || c == '-' || c.is_whitespace());
    if clean.is_empty() {
        return fallback_leaf.to_owned();
    }
    if orig_ext.is_empty() {
        return clean.to_owned();
    }
    let lower_suffix = format!(".{}", orig_ext.to_ascii_lowercase());
    if clean.to_ascii_lowercase().ends_with(&lower_suffix) {
        clean.to_owned()
    } else {
        format!("{clean}.{orig_ext}")
    }
}

/// Computes the project-relative output path for a seed variation of `base_output_path`.
/// - When the base output filename stem is already a UUID (default auto-generated path),
///   allocates a fresh UUID filename so the variation keeps UUID naming.
/// - Otherwise (user-named / sanitized work item output name), appends `-{seed}` before the extension.
pub fn variation_output_path(base_output_path: &str, seed: u64) -> String {
    let rel_path = Path::new(base_output_path);
    let parent = rel_path
        .parent()
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .unwrap_or_default();
    let stem = rel_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let ext = rel_path.extension().and_then(|e| e.to_str()).unwrap_or("");

    let filename = if is_uuid_v4_str(stem) {
        let next_uuid = new_uuid_v4();
        if ext.is_empty() {
            next_uuid
        } else {
            format!("{next_uuid}.{ext}")
        }
    } else if ext.is_empty() {
        format!("{stem}-{seed}")
    } else {
        format!("{stem}-{seed}.{ext}")
    };

    if parent.is_empty() {
        filename
    } else {
        format!("{parent}/{filename}")
    }
}

/// Ensures `rel` is a non-empty, portable relative path with no parent traversal (`..`),
/// root prefixes, or Windows drive letters.
pub fn validate_relative_path(field: &'static str, rel: &str) -> Result<(), ProjectError> {
    let trimmed = rel.trim();
    if trimmed.is_empty()
        || trimmed.contains('\0')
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

pub(crate) fn validate_work_item_paths(item: &WorkItem) -> Result<(), ProjectError> {
    validate_relative_path("work_item.output_path", &item.output_path)?;
    if let Some(pf) = &item.prompt_file {
        validate_relative_path("work_item.prompt_file", pf)?;
    }
    for input in &item.inputs {
        if let WorkInput::AssetFile { path, .. } = input {
            validate_relative_path("work_item.inputs.path", path)?;
        }
    }
    for input in &item.audio.inputs {
        if let WorkInput::AssetFile { path, .. } = input {
            validate_relative_path("work_item.audio.inputs.path", path)?;
        }
    }
    if let Some(gf) = item.tuning.gguf_file.as_deref()
        && !gf.trim().is_empty()
    {
        validate_relative_path("work_item.tuning.gguf_file", gf)?;
    }
    if let Some(legacy_lora) = item.tuning.lora_weights.as_deref()
        && !legacy_lora.trim().is_empty()
        && super::is_local_weight_file_path(legacy_lora.trim())
    {
        validate_relative_path("work_item.tuning.lora_weights", legacy_lora.trim())?;
    }
    for lora in &item.tuning.loras {
        let repo = lora.repo_id.trim();
        if !repo.is_empty() && super::is_local_weight_file_path(repo) {
            validate_relative_path("work_item.tuning.loras.repo_id", repo)?;
        }
        if let Some(wn) = lora.weight_name.as_deref()
            && !wn.trim().is_empty()
        {
            validate_relative_path("work_item.tuning.loras.weight_name", wn)?;
        }
    }
    for key in [
        "ip_adapter_repo",
        "ip_adapter_image_encoder",
        "ip_adapter_subfolder",
        "ip_adapter_weight_name",
    ] {
        if let Some(val) = item
            .tuning
            .extra
            .get(key)
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            && (matches!(key, "ip_adapter_subfolder" | "ip_adapter_weight_name")
                || super::is_local_weight_file_path(val))
        {
            validate_relative_path(key, val)?;
        }
    }
    if item.is_video_post_process() {
        if let Some(lut) = item.tuning.post_process.polish.lut_path.as_deref()
            && !lut.trim().is_empty()
        {
            validate_relative_path("work_item.tuning.post_process.polish.lut_path", lut)?;
        }
        if let Some(repo) = item
            .tuning
            .post_process
            .upscale
            .custom_model_repo
            .as_deref()
            && super::is_local_weight_file_path(repo)
        {
            validate_relative_path(
                "work_item.tuning.post_process.upscale.custom_model_repo",
                repo,
            )?;
        }
    }
    for list in item.tuning.character_dataset.candidates.values() {
        for cand in list {
            if !cand.rel_path.trim().is_empty() {
                validate_relative_path(
                    "work_item.tuning.character_dataset.candidates.rel_path",
                    &cand.rel_path,
                )?;
            }
        }
    }
    for tag in &item.tuning.character_dataset.concept_tags {
        if let Some(super::WorkInput::AssetFile { path, .. }) = &tag.reference_input
            && !path.trim().is_empty()
        {
            validate_relative_path(
                "work_item.tuning.character_dataset.concept_tags.reference_input.path",
                path,
            )?;
        }
    }
    if let Some(profile) = &item.tuning.story.extracted_profile {
        for tag in &profile.signature_concepts {
            if let Some(super::WorkInput::AssetFile { path, .. }) = &tag.reference_input
                && !path.trim().is_empty()
            {
                validate_relative_path(
                    "work_item.tuning.story.extracted_profile.signature_concepts.reference_input.path",
                    path,
                )?;
            }
        }
    }
    Ok(())
}

/// Lists `(relative_path, size_bytes)` pairs inside a project subdirectory.
pub fn list_relative_files_with_sizes(project_root: &Path, sub_dir: &str) -> Vec<(String, u64)> {
    let base = project_root.join(sub_dir);
    let mut results = Vec::new();
    let mut stack = vec![base];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.file_type().is_dir() {
                stack.push(path);
            } else if meta.file_type().is_file()
                && let Ok(rel) = path.strip_prefix(project_root)
            {
                let rel_str = rel.to_string_lossy().replace('\\', "/");
                results.push((rel_str, meta.len()));
            }
        }
    }
    results.sort_by(|a, b| a.0.cmp(&b.0));
    results
}

/// Sums the disk size in bytes of all regular files recursively under `dir`.
pub fn directory_size_bytes(dir: &Path) -> u64 {
    let mut total = 0u64;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(entries) = fs::read_dir(cur) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.is_dir() {
                stack.push(path);
            } else if meta.is_file() {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}

/// Returns a non-colliding project-relative output path so generating a modified work item
/// never overwrites or deletes prior outputs.
/// - When `desired_rel` uses a UUID filename stem, allocates a fresh UUID filename instead of
///   mutating it into `<uuid>_r2.<ext>`.
/// - When `desired_rel` uses a custom non-UUID filename, appends `_r2`, `_r3`, …
pub fn allocate_retained_output_path(project_root: &Path, desired_rel: &str) -> String {
    let candidate = project_root.join(desired_rel);
    if !candidate.exists() {
        return desired_rel.to_owned();
    }
    let rel_path = Path::new(desired_rel);
    let parent = rel_path
        .parent()
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .unwrap_or_default();
    let stem = rel_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let ext = rel_path.extension().and_then(|e| e.to_str()).unwrap_or("");

    if is_uuid_v4_str(stem) {
        for _ in 0..10_000 {
            let next_uuid = new_uuid_v4();
            let name = if ext.is_empty() {
                next_uuid
            } else {
                format!("{next_uuid}.{ext}")
            };
            let next_rel = if parent.is_empty() {
                name
            } else {
                format!("{parent}/{name}")
            };
            if !project_root.join(&next_rel).exists() {
                return next_rel;
            }
        }
    }

    for rev in 2..100_000 {
        let name = if ext.is_empty() {
            format!("{stem}_r{rev}")
        } else {
            format!("{stem}_r{rev}.{ext}")
        };
        let next_rel = if parent.is_empty() {
            name
        } else {
            format!("{parent}/{name}")
        };
        if !project_root.join(&next_rel).exists() {
            return next_rel;
        }
    }
    desired_rel.to_owned()
}

/// Copies an external image/video file into `<project_root>/<assets_dir>/` so the project
/// remains portable and self-contained. If `src_path` is already inside `<project_root>/<assets_dir>/`,
/// reuses its relative path directly without duplicating it.
pub fn import_asset_file(
    project_root: &Path,
    assets_dir: &str,
    src_path: &Path,
) -> Result<String, io::Error> {
    let assets_root = project_root.join(assets_dir);
    fs::create_dir_all(&assets_root)?;

    if let (Ok(assets_canon), Ok(src_canon)) =
        (fs::canonicalize(&assets_root), fs::canonicalize(src_path))
        && src_canon.starts_with(&assets_canon)
        && let Ok(project_canon) = fs::canonicalize(project_root)
        && let Ok(rel) = src_canon.strip_prefix(&project_canon)
    {
        return Ok(rel.to_string_lossy().replace('\\', "/"));
    }

    let raw_name = src_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("reference.png");
    let stem = Path::new(raw_name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("reference");
    let ext: String = Path::new(raw_name)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| {
            e.chars()
                .filter(|c| c.is_ascii_alphanumeric())
                .map(|c| c.to_ascii_lowercase())
                .collect()
        })
        .unwrap_or_default();
    let clean_stem: String = stem
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let clean_stem = if clean_stem.is_empty() {
        "reference".to_owned()
    } else {
        clean_stem
    };

    let mut dest_name = if ext.is_empty() {
        clean_stem.clone()
    } else {
        format!("{clean_stem}.{ext}")
    };
    let mut dest_abs = assets_root.join(&dest_name);
    if dest_abs.exists() {
        for n in 2..100_000 {
            dest_name = if ext.is_empty() {
                format!("{clean_stem}_{n}")
            } else {
                format!("{clean_stem}_{n}.{ext}")
            };
            dest_abs = assets_root.join(&dest_name);
            if !dest_abs.exists() {
                break;
            }
        }
    }

    fs::copy(src_path, &dest_abs)?;
    let clean_assets = assets_dir.trim_end_matches('/');
    Ok(format!("{clean_assets}/{dest_name}"))
}

/// Removes all files and subdirectories inside `<project_root>/<output_dir>/` while keeping
/// the `output_dir` folder itself intact. Callers should run `prune_project_provenance_blobs`
/// afterwards so `.provenance/` blobs still needed by live or queued work items are preserved.
pub fn clear_outputs_on_disk(project_root: &Path, output_dir: &str) -> Result<usize, io::Error> {
    let base = project_root.join(output_dir);
    let mut removed = 0usize;
    if base.exists() {
        for entry in fs::read_dir(&base)? {
            let entry = entry?;
            let p = entry.path();
            let Ok(meta) = fs::symlink_metadata(&p) else {
                continue;
            };
            if meta.file_type().is_dir() {
                removed += count_files_recursive(&p);
                fs::remove_dir_all(&p)?;
            } else if meta.file_type().is_file() || meta.file_type().is_symlink() {
                fs::remove_file(&p)?;
                removed += 1;
            }
        }
    }
    Ok(removed)
}

fn count_files_recursive(dir: &Path) -> usize {
    let mut count = 0usize;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(entries) = fs::read_dir(cur) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            let Ok(meta) = fs::symlink_metadata(&p) else {
                continue;
            };
            if meta.file_type().is_dir() {
                stack.push(p);
            } else {
                count += 1;
            }
        }
    }
    count
}
