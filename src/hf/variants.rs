//! Hugging Face repository file-tree inspection, variant grouping (GGUF quants,
//! multi-shard GGUFs, companion Vision `mmproj` projectors, Diffusers precision/format
//! profiles), and hardware compatibility estimation.

use std::collections::{BTreeMap, BTreeSet};

use crate::hardware::{GpuBackend, HardwareProfile};
use crate::hf::cache;

const METADATA_MAX_BYTES: u64 = 2 * 1024 * 1024;
const REDUNDANT_SAVINGS_THRESHOLD: u64 = 50 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepoFileEntry {
    pub path: String,
    pub size_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum QuantBucket {
    Bit1,
    Bit2,
    Bit3,
    Bit4,
    Bit5,
    Bit6,
    Bit8,
    Bit16,
    Other,
}

impl QuantBucket {
    pub fn label(self) -> &'static str {
        match self {
            QuantBucket::Bit1 => "1-bit",
            QuantBucket::Bit2 => "2-bit",
            QuantBucket::Bit3 => "3-bit",
            QuantBucket::Bit4 => "4-bit",
            QuantBucket::Bit5 => "5-bit",
            QuantBucket::Bit6 => "6-bit",
            QuantBucket::Bit8 => "8-bit",
            QuantBucket::Bit16 => "16-bit",
            QuantBucket::Other => "Other",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            QuantBucket::Bit1 => "1b",
            QuantBucket::Bit2 => "2b",
            QuantBucket::Bit3 => "3b",
            QuantBucket::Bit4 => "4b",
            QuantBucket::Bit5 => "5b",
            QuantBucket::Bit6 => "6b",
            QuantBucket::Bit8 => "8b",
            QuantBucket::Bit16 => "16b",
            QuantBucket::Other => "Other",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HardwareFit {
    FitsVram,
    HybridGpuRam,
    TooLarge,
    Unknown,
}

impl HardwareFit {
    pub fn badge(self) -> &'static str {
        match self {
            HardwareFit::FitsVram => "VRAM",
            HardwareFit::HybridGpuRam => "GPU+RAM",
            HardwareFit::TooLarge => "Too large",
            HardwareFit::Unknown => "",
        }
    }

    pub fn explain(self, weight_bytes: u64, hw: Option<&HardwareProfile>) -> String {
        let sz = cache::format_bytes(weight_bytes);
        let Some(hw) = hw else {
            return format!("{sz} download (hardware not detected yet)");
        };
        match self {
            HardwareFit::FitsVram => {
                if hw.unified_memory {
                    format!(
                        "{sz} fits comfortably in {:.0} GB unified GPU memory ({})",
                        hw.vram_gb(),
                        hw.gpu_name.as_deref().unwrap_or("Apple Silicon")
                    )
                } else {
                    format!(
                        "{sz} fits in {:.0} GB VRAM ({}) with runtime headroom — full GPU speed",
                        hw.vram_gb(),
                        hw.gpu_name.as_deref().unwrap_or("GPU")
                    )
                }
            }
            HardwareFit::HybridGpuRam => {
                if hw.backend == GpuBackend::CpuOnly {
                    format!(
                        "{sz} fits in {:.0} GB system RAM (CPU-only execution)",
                        hw.system_ram_gb()
                    )
                } else if hw.unified_memory {
                    format!(
                        "{sz} is a tight fit in {:.0} GB unified memory — close heavy apps before running",
                        hw.system_ram_gb()
                    )
                } else {
                    format!(
                        "{sz} exceeds {:.0} GB VRAM but fits across VRAM + {:.0} GB system RAM via layer/CPU offload",
                        hw.vram_gb(),
                        hw.system_ram_gb()
                    )
                }
            }
            HardwareFit::TooLarge => {
                if hw.unified_memory {
                    format!(
                        "{sz} exceeds {:.0} GB unified memory and will likely fail or thrash swap",
                        hw.system_ram_gb()
                    )
                } else {
                    format!(
                        "{sz} exceeds {:.0} GB VRAM + {:.0} GB RAM budget — pick a smaller quantization",
                        hw.vram_gb(),
                        hw.system_ram_gb()
                    )
                }
            }
            HardwareFit::Unknown => format!("{sz} download"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MmprojOption {
    pub path: String,
    pub label: String,
    pub size_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RepoVariantKind {
    Gguf,
    LoraFile,
    DiffusersProfile,
    FullRepo,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepoVariant {
    pub id: String,
    pub label: String,
    pub detail: Option<String>,
    pub kind: RepoVariantKind,
    pub quant_bucket: Option<QuantBucket>,
    /// Primary `.gguf` relative path (shard 1 for multi-shard GGUFs).
    pub primary_gguf_path: Option<String>,
    /// Exact relative file paths belonging to this variant (all shards for GGUF, or full file list).
    pub files: Vec<String>,
    /// Optional `--exclude` patterns used when invoking `hf download` on large Diffusers profiles.
    pub exclude_globs: Vec<String>,
    pub shard_count: usize,
    pub size_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepoManifest {
    pub repo_id: String,
    pub is_gguf_repo: bool,
    pub is_lora_repo: bool,
    pub total_repo_bytes: u64,
    pub total_file_count: usize,
    pub metadata_files: Vec<RepoFileEntry>,
    pub variants: Vec<RepoVariant>,
    pub mmproj_options: Vec<MmprojOption>,
}

impl RepoManifest {
    /// Returns the distinct quantization buckets present in this manifest, sorted smallest-to-largest.
    pub fn available_buckets(&self) -> Vec<QuantBucket> {
        let mut set = BTreeSet::new();
        for v in &self.variants {
            if let Some(b) = v.quant_bucket {
                set.insert(b);
            }
        }
        set.into_iter().collect()
    }

    pub fn metadata_bytes(&self) -> u64 {
        self.metadata_files.iter().map(|f| f.size_bytes).sum()
    }
}

/// Parses `GET /api/models/{repo_id}/tree/main?recursive=true` JSON into validated `RepoFileEntry`s.
pub fn parse_tree_response(body: &str) -> Result<Vec<RepoFileEntry>, String> {
    let items: Vec<serde_json::Value> =
        serde_json::from_str(body).map_err(|e| format!("invalid HF tree JSON: {e}"))?;

    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let entry_type = item.get("type").and_then(|v| v.as_str()).unwrap_or("file");
        if entry_type != "file" {
            continue;
        }
        let Some(path) = item
            .get("path")
            .or_else(|| item.get("rfilename"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        if crate::bundle::validate_bundle_rel_path(path).is_err() {
            continue;
        }
        let size_bytes = item
            .get("lfs")
            .and_then(|lfs| lfs.get("size"))
            .and_then(|v| v.as_u64())
            .or_else(|| item.get("size").and_then(|v| v.as_u64()))
            .unwrap_or(0);
        out.push(RepoFileEntry {
            path: path.to_owned(),
            size_bytes,
        });
    }
    Ok(out)
}

/// Parses a GGUF filename for a multi-shard suffix (`-00001-of-00003.gguf`).
/// Returns `Some((stem_before_shard, shard_index, shard_total))` if sharded.
/// UTF-8 safe: only slices at ASCII boundaries.
pub fn parse_gguf_shard(file_name: &str) -> Option<(&str, usize, usize)> {
    let bytes = file_name.as_bytes();
    let len = bytes.len();
    if len < 5 || !bytes[len - 5..].eq_ignore_ascii_case(b".gguf") {
        return None;
    }
    let stem = &file_name[..len - 5];
    let lower = stem.to_ascii_lowercase();
    let of_pos = lower.rfind("-of-")?;
    let total_str = &stem[of_pos + 4..];
    if total_str.is_empty() || total_str.len() > 6 || !total_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let before_of = &stem[..of_pos];
    let dash_pos = before_of.rfind('-')?;
    let idx_str = &before_of[dash_pos + 1..];
    if idx_str.is_empty() || idx_str.len() > 6 || !idx_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let shard_idx: usize = idx_str.parse().ok()?;
    let shard_total: usize = total_str.parse().ok()?;
    if shard_idx == 0 || shard_total == 0 || shard_idx > shard_total {
        return None;
    }
    Some((&stem[..dash_pos], shard_idx, shard_total))
}

/// Given one shard relative path (e.g. `UD-Q4_K_M/model-UD-Q4_K_M-00002-of-00002.gguf`),
/// reconstructs all shard relative paths (`00001-of-00002` .. `00002-of-00002`) preserving
/// the parent folder, zero-padding width, and exact extension casing.
pub fn reconstruct_gguf_shard_paths(sample_rel_path: &str) -> Option<Vec<String>> {
    let (parent_dir, file_name) = split_rel_path(sample_rel_path);
    let (base_stem, _shard_idx, total) = parse_gguf_shard(file_name)?;
    if total <= 1 || total > 256 {
        return None;
    }
    let ext = &file_name[file_name.len() - 5..];
    let stem = &file_name[..file_name.len() - 5];
    let rest = &stem[base_stem.len() + 1..];
    let of_pos = rest.to_ascii_lowercase().rfind("-of-")?;
    let of_sep = &rest[of_pos..of_pos + 4];
    let idx_str = &rest[..of_pos];
    let total_str = &rest[of_pos + 4..];
    let width = idx_str.len().max(total_str.len());
    let mut out = Vec::with_capacity(total);
    for idx in 1..=total {
        let name = format!("{base_stem}-{idx:0width$}{of_sep}{total:0width$}{ext}");
        if parent_dir.is_empty() {
            out.push(name);
        } else {
            out.push(format!("{parent_dir}/{name}"));
        }
    }
    Some(out)
}

/// Splits a relative repo path into `(parent_dir, file_name)`.
fn split_rel_path(rel_path: &str) -> (&str, &str) {
    match rel_path.rsplit_once('/') {
        Some((dir, name)) => (dir, name),
        None => ("", rel_path),
    }
}

/// Extracts a friendly quantization label and `QuantBucket` from a GGUF file stem and optional folder.
pub fn extract_gguf_quant(stem: &str, parent_dir: &str) -> (String, QuantBucket) {
    if let Some(found) = find_quant_in_text(stem) {
        return found;
    }
    if !parent_dir.is_empty() {
        for seg in parent_dir.rsplit('/') {
            if let Some(found) = find_quant_in_text(seg) {
                return found;
            }
        }
    }
    (stem.to_owned(), QuantBucket::Other)
}

fn find_quant_in_text(text: &str) -> Option<(String, QuantBucket)> {
    // Check known quant tokens from longest/most-specific to shortest so `UD-Q4_K_XL` matches
    // before `Q4_K` and `IQ2_XXS` matches before `IQ2_S`.
    const PATTERNS: &[(&str, QuantBucket)] = &[
        // 1-bit
        ("IQ1_S", QuantBucket::Bit1),
        ("IQ1_M", QuantBucket::Bit1),
        // 2-bit
        ("IQ2_XXS", QuantBucket::Bit2),
        ("IQ2_XS", QuantBucket::Bit2),
        ("IQ2_S", QuantBucket::Bit2),
        ("IQ2_M", QuantBucket::Bit2),
        ("Q2_K_XL", QuantBucket::Bit2),
        ("Q2_K_L", QuantBucket::Bit2),
        ("Q2_K_M", QuantBucket::Bit2),
        ("Q2_K_S", QuantBucket::Bit2),
        ("Q2_K", QuantBucket::Bit2),
        ("TQ2_0", QuantBucket::Bit2),
        ("TQ1_0", QuantBucket::Bit1),
        // 3-bit
        ("IQ3_XXS", QuantBucket::Bit3),
        ("IQ3_XS", QuantBucket::Bit3),
        ("IQ3_S", QuantBucket::Bit3),
        ("IQ3_M", QuantBucket::Bit3),
        ("Q3_K_XL", QuantBucket::Bit3),
        ("Q3_K_L", QuantBucket::Bit3),
        ("Q3_K_M", QuantBucket::Bit3),
        ("Q3_K_S", QuantBucket::Bit3),
        ("Q3_K", QuantBucket::Bit3),
        // 4-bit
        ("IQ4_XS", QuantBucket::Bit4),
        ("IQ4_NL", QuantBucket::Bit4),
        ("Q4_K_XXS", QuantBucket::Bit4),
        ("Q4_K_XL", QuantBucket::Bit4),
        ("Q4_K_L", QuantBucket::Bit4),
        ("Q4_K_M", QuantBucket::Bit4),
        ("Q4_K_S", QuantBucket::Bit4),
        ("Q4_K", QuantBucket::Bit4),
        ("Q4_1", QuantBucket::Bit4),
        ("Q4_0", QuantBucket::Bit4),
        ("MXFP4_MOE", QuantBucket::Bit4),
        ("MXFP4", QuantBucket::Bit4),
        ("FP4", QuantBucket::Bit4),
        // 5-bit
        ("Q5_K_XL", QuantBucket::Bit5),
        ("Q5_K_L", QuantBucket::Bit5),
        ("Q5_K_M", QuantBucket::Bit5),
        ("Q5_K_S", QuantBucket::Bit5),
        ("Q5_K", QuantBucket::Bit5),
        ("Q5_1", QuantBucket::Bit5),
        ("Q5_0", QuantBucket::Bit5),
        // 6-bit
        ("Q6_K_XL", QuantBucket::Bit6),
        ("Q6_K_L", QuantBucket::Bit6),
        ("Q6_K", QuantBucket::Bit6),
        // 8-bit
        ("Q8_K_XL", QuantBucket::Bit8),
        ("Q8_K", QuantBucket::Bit8),
        ("Q8_0", QuantBucket::Bit8),
        ("FP8_E4M3", QuantBucket::Bit8),
        ("FP8", QuantBucket::Bit8),
        // 16-bit
        ("BF16", QuantBucket::Bit16),
        ("FP16", QuantBucket::Bit16),
        ("F16", QuantBucket::Bit16),
        // 32-bit
        ("FP32", QuantBucket::Other),
        ("F32", QuantBucket::Other),
    ];

    let upper = text.to_ascii_uppercase();
    let bytes = upper.as_bytes();

    // First look for `UD-<PAT>` (Unsloth Dynamic quantizations) so they win over plain `<PAT>`.
    for &(pat, bucket) in PATTERNS {
        let ud_pat = format!("UD-{pat}");
        if has_token_match(&upper, bytes, &ud_pat) {
            return Some((ud_pat, bucket));
        }
        let ud_under = format!("UD_{pat}");
        if has_token_match(&upper, bytes, &ud_under) {
            return Some((format!("UD-{pat}"), bucket));
        }
    }
    for &(pat, bucket) in PATTERNS {
        if has_token_match(&upper, bytes, pat) {
            return Some((pat.to_owned(), bucket));
        }
    }
    None
}

fn has_token_match(haystack: &str, bytes: &[u8], needle: &str) -> bool {
    let mut start = 0;
    while let Some(rel) = haystack[start..].find(needle) {
        let idx = start + rel;
        let end = idx + needle.len();
        let left_ok = idx == 0 || !bytes[idx - 1].is_ascii_alphanumeric();
        let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

/// Formats a compact, human-readable label for a cached `.gguf` relative path
/// (e.g. `UD-Q4_K_M/model-UD-Q4_K_M-00001-of-00002.gguf` -> `UD-Q4_K_M`).
pub fn friendly_gguf_label(rel_path: &str) -> String {
    let (dir, name) = split_rel_path(rel_path);
    let stem = parse_gguf_shard(name)
        .map(|(s, _, _)| s)
        .unwrap_or_else(|| name.strip_suffix(".gguf").unwrap_or(name));
    let (quant, bucket) = extract_gguf_quant(stem, dir);
    if bucket != QuantBucket::Other {
        quant
    } else {
        name.to_owned()
    }
}

fn mmproj_label_and_rank(path: &str) -> (String, u8) {
    let (_, name) = split_rel_path(path);
    let upper = name.to_ascii_uppercase();
    if upper.contains("BF16") {
        ("BF16".to_owned(), 0)
    } else if upper.contains("FP16") || upper.contains("F16") {
        ("F16".to_owned(), 1)
    } else if upper.contains("Q8_0") || upper.contains("Q8") {
        ("Q8_0".to_owned(), 2)
    } else if upper.contains("F32") || upper.contains("FP32") {
        ("F32".to_owned(), 3)
    } else if upper.contains("Q4") {
        ("Q4".to_owned(), 4)
    } else {
        (name.to_owned(), 5)
    }
}

fn is_small_metadata_file(entry: &RepoFileEntry) -> bool {
    if entry.size_bytes > METADATA_MAX_BYTES {
        return false;
    }
    let lower = entry.path.to_ascii_lowercase();
    if lower.ends_with(".gguf")
        || lower.ends_with(".safetensors")
        || lower.ends_with(".bin")
        || lower.ends_with(".ckpt")
        || lower.ends_with(".pt")
        || lower.ends_with(".pth")
        || lower.ends_with(".msgpack")
        || lower.ends_with(".onnx")
        || lower.ends_with(".onnx_data")
    {
        return false;
    }
    // Keep lightweight root config / tokenizer / license / readme files.
    !entry.path.contains('/')
        && (lower.ends_with(".json")
            || lower.ends_with(".jinja")
            || lower.ends_with(".txt")
            || lower.ends_with(".md")
            || lower == "license")
}

/// Builds a structured `RepoManifest` from a repository's recursive file listing.
pub fn build_repo_manifest(repo_id: &str, files: &[RepoFileEntry]) -> RepoManifest {
    let total_repo_bytes: u64 = files.iter().map(|f| f.size_bytes).sum();
    let total_file_count = files.len();

    let mut gguf_weights: Vec<&RepoFileEntry> = Vec::new();
    let mut mmproj_entries: Vec<&RepoFileEntry> = Vec::new();
    let mut metadata_files: Vec<RepoFileEntry> = Vec::new();

    for entry in files {
        let lower = entry.path.to_ascii_lowercase();
        let (_, name) = split_rel_path(&lower);
        if lower.ends_with(".gguf") {
            if name.contains("mmproj") {
                mmproj_entries.push(entry);
            } else {
                gguf_weights.push(entry);
            }
        } else if is_small_metadata_file(entry) {
            metadata_files.push(entry.clone());
        }
    }

    let mut mmproj_options: Vec<MmprojOption> = mmproj_entries
        .iter()
        .map(|e| {
            let (label, _) = mmproj_label_and_rank(&e.path);
            MmprojOption {
                path: e.path.clone(),
                label,
                size_bytes: e.size_bytes,
            }
        })
        .collect();
    mmproj_options.sort_by(|a, b| {
        let (_, ra) = mmproj_label_and_rank(&a.path);
        let (_, rb) = mmproj_label_and_rank(&b.path);
        ra.cmp(&rb)
            .then(a.size_bytes.cmp(&b.size_bytes))
            .then(a.path.cmp(&b.path))
    });

    if !gguf_weights.is_empty() {
        let variants = build_gguf_variants(&gguf_weights);
        return RepoManifest {
            repo_id: repo_id.to_owned(),
            is_gguf_repo: true,
            is_lora_repo: false,
            total_repo_bytes,
            total_file_count,
            metadata_files,
            variants,
            mmproj_options,
        };
    }

    let has_diffusers_index = files.iter().any(|f| {
        f.path.eq_ignore_ascii_case("model_index.json")
            || f.path.eq_ignore_ascii_case("modular_model_index.json")
    });
    let has_full_model_config = files
        .iter()
        .any(|f| f.path.eq_ignore_ascii_case("config.json"));
    let lora_candidates: Vec<&RepoFileEntry> = if !has_diffusers_index && !has_full_model_config {
        files
            .iter()
            .filter(|f| {
                let l = f.path.to_ascii_lowercase();
                l.ends_with(".safetensors")
            })
            .collect()
    } else {
        Vec::new()
    };

    if !lora_candidates.is_empty() {
        let variants = build_lora_file_variants(&lora_candidates, files, total_repo_bytes);
        return RepoManifest {
            repo_id: repo_id.to_owned(),
            is_gguf_repo: false,
            is_lora_repo: true,
            total_repo_bytes,
            total_file_count,
            metadata_files,
            variants,
            mmproj_options,
        };
    }

    let variants = build_diffusers_variants(files, total_repo_bytes);
    RepoManifest {
        repo_id: repo_id.to_owned(),
        is_gguf_repo: false,
        is_lora_repo: false,
        total_repo_bytes,
        total_file_count,
        metadata_files: Vec::new(),
        variants,
        mmproj_options,
    }
}

fn build_lora_file_variants(
    lora_files: &[&RepoFileEntry],
    all_files: &[RepoFileEntry],
    total_repo_bytes: u64,
) -> Vec<RepoVariant> {
    let mut variants: Vec<RepoVariant> = Vec::with_capacity(lora_files.len() + 1);
    for entry in lora_files {
        let (dir, name) = split_rel_path(&entry.path);
        let stem = name
            .strip_suffix(".safetensors")
            .or_else(|| name.strip_suffix(".SAFETENSORS"))
            .unwrap_or(name);
        let detail = if !dir.is_empty() {
            Some(dir.to_owned())
        } else {
            None
        };
        variants.push(RepoVariant {
            id: entry.path.clone(),
            label: stem.to_owned(),
            detail,
            kind: RepoVariantKind::LoraFile,
            quant_bucket: None,
            primary_gguf_path: None,
            files: vec![entry.path.clone()],
            exclude_globs: Vec::new(),
            shard_count: 1,
            size_bytes: entry.size_bytes,
        });
    }
    variants.sort_by(|a, b| a.label.cmp(&b.label).then(a.id.cmp(&b.id)));
    if lora_files.len() > 1 {
        variants.push(RepoVariant {
            id: "full-repo".to_owned(),
            label: format!("All Files ({} files)", all_files.len()),
            detail: Some("Downloads every weight file in this repo".to_owned()),
            kind: RepoVariantKind::FullRepo,
            quant_bucket: None,
            primary_gguf_path: None,
            files: all_files.iter().map(|f| f.path.clone()).collect(),
            exclude_globs: Vec::new(),
            shard_count: all_files.len(),
            size_bytes: total_repo_bytes,
        });
    }
    variants
}

fn build_gguf_variants(entries: &[&RepoFileEntry]) -> Vec<RepoVariant> {
    // Group by `(parent_dir, stem_without_shard)` so multi-shard GGUFs merge cleanly while
    // distinct files/subfolders with the same quant name remain separate selectable variants.
    struct Group {
        parent_dir: String,
        stem: String,
        shards: Vec<(usize, String, u64)>,
    }

    let mut groups: BTreeMap<(String, String), Group> = BTreeMap::new();
    for entry in entries {
        let (dir, name) = split_rel_path(&entry.path);
        let (stem, shard_idx) = match parse_gguf_shard(name) {
            Some((s, idx, _)) => (s.to_owned(), idx),
            None => {
                let s = if name.len() >= 5
                    && name.as_bytes()[name.len() - 5..].eq_ignore_ascii_case(b".gguf")
                {
                    &name[..name.len() - 5]
                } else {
                    name
                };
                (s.to_owned(), 1)
            }
        };
        let key = (dir.to_owned(), stem.clone());
        groups
            .entry(key)
            .or_insert_with(|| Group {
                parent_dir: dir.to_owned(),
                stem,
                shards: Vec::new(),
            })
            .shards
            .push((shard_idx, entry.path.clone(), entry.size_bytes));
    }

    let mut raw: Vec<(RepoVariant, String, String)> = Vec::with_capacity(groups.len());
    for (_, mut grp) in groups {
        grp.shards.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        let total_bytes: u64 = grp.shards.iter().map(|s| s.2).sum();
        let shard_count = grp.shards.len();
        let files: Vec<String> = grp.shards.iter().map(|s| s.1.clone()).collect();
        let primary = files.first().cloned();
        let (quant_label, bucket) = extract_gguf_quant(&grp.stem, &grp.parent_dir);
        let id = primary
            .clone()
            .unwrap_or_else(|| format!("{}/{}", grp.parent_dir, grp.stem));
        let detail = if shard_count > 1 {
            Some(format!("{shard_count} shards"))
        } else {
            None
        };
        raw.push((
            RepoVariant {
                id,
                label: quant_label,
                detail,
                kind: RepoVariantKind::Gguf,
                quant_bucket: Some(bucket),
                primary_gguf_path: primary,
                files,
                exclude_globs: Vec::new(),
                shard_count,
                size_bytes: total_bytes,
            },
            grp.parent_dir,
            grp.stem,
        ));
    }

    // Pair dual-expert HighNoise + LowNoise GGUF variants (e.g. Wan2.2-I2V-A14B-GGUF) that
    // share the same quantization and normalized stem into a single downloadable variant so
    // users never accidentally download only one expert of a 2-expert MoE model.
    let mut raw = pair_dual_noise_gguf_variants(raw);

    // Disambiguate any duplicate quant labels (e.g. two `IQ2_S` variants in different subfolders
    // or with different stems like `imatrix` vs standard).
    let mut label_counts: BTreeMap<String, usize> = BTreeMap::new();
    for (v, _, _) in &raw {
        *label_counts.entry(v.label.clone()).or_insert(0) += 1;
    }
    for (v, parent_dir, stem) in &mut raw {
        if label_counts.get(&v.label).copied().unwrap_or(0) > 1 {
            let disambig = if !parent_dir.is_empty() {
                parent_dir.clone()
            } else {
                stem.clone()
            };
            v.detail = match v.detail.take() {
                Some(existing) => Some(format!("{disambig} · {existing}")),
                None => Some(disambig),
            };
        }
    }

    let mut variants: Vec<RepoVariant> = raw.into_iter().map(|(v, _, _)| v).collect();
    variants.sort_by(|a, b| {
        a.quant_bucket
            .cmp(&b.quant_bucket)
            .then(a.size_bytes.cmp(&b.size_bytes))
            .then(a.label.cmp(&b.label))
            .then(a.id.cmp(&b.id))
    });
    variants
}

/// Classifies whether a GGUF variant path belongs to a High-Noise or Low-Noise MoE expert
/// (e.g. `HighNoise/Wan2.2-I2V-A14B-HighNoise-Q4_K_M` or `wan2.2_i2v_low_noise_14B_Q4_K_M`)
/// and returns `(role, normalized_key_without_role)`.
fn dual_noise_expert_key(parent_dir: &str, stem: &str) -> Option<(&'static str, String)> {
    let dir_lower = parent_dir.to_ascii_lowercase();
    let stem_lower = stem.to_ascii_lowercase();
    let split_tokens = |s: &str| -> Vec<String> {
        s.split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|t| !t.is_empty())
            .map(str::to_owned)
            .collect()
    };

    let strip_role = |tokens: Vec<String>| -> (Option<&'static str>, Vec<String>) {
        let mut role: Option<&'static str> = None;
        let mut out = Vec::with_capacity(tokens.len());
        let mut i = 0;
        while i < tokens.len() {
            let t = tokens[i].as_str();
            if t == "highnoise" {
                role = Some("high");
                i += 1;
                continue;
            }
            if t == "lownoise" {
                role = Some("low");
                i += 1;
                continue;
            }
            if t == "high" && tokens.get(i + 1).map(String::as_str) == Some("noise") {
                role = Some("high");
                i += 2;
                continue;
            }
            if t == "low" && tokens.get(i + 1).map(String::as_str) == Some("noise") {
                role = Some("low");
                i += 2;
                continue;
            }
            if t == "high" {
                role = Some("high");
                i += 1;
                continue;
            }
            if t == "low" {
                role = Some("low");
                i += 1;
                continue;
            }
            out.push(tokens[i].clone());
            i += 1;
        }
        (role, out)
    };

    let (dir_role, dir_rest) = strip_role(split_tokens(&dir_lower));
    let (stem_role, stem_rest) = strip_role(split_tokens(&stem_lower));
    let role = stem_role.or(dir_role)?;
    let mut combined = dir_rest;
    combined.extend(stem_rest);
    Some((role, combined.join("-")))
}

fn pair_dual_noise_gguf_variants(
    raw: Vec<(RepoVariant, String, String)>,
) -> Vec<(RepoVariant, String, String)> {
    let mut high_by_key: BTreeMap<(String, String), Vec<usize>> = BTreeMap::new();
    let mut low_by_key: BTreeMap<(String, String), Vec<usize>> = BTreeMap::new();

    for (idx, (v, parent_dir, stem)) in raw.iter().enumerate() {
        if let Some((role, norm_key)) = dual_noise_expert_key(parent_dir, stem) {
            let map_key = (v.label.clone(), norm_key);
            if role == "high" {
                high_by_key.entry(map_key).or_default().push(idx);
            } else {
                low_by_key.entry(map_key).or_default().push(idx);
            }
        }
    }

    let mut paired_high_to_low: BTreeMap<usize, usize> = BTreeMap::new();
    let mut consumed_low: BTreeSet<usize> = BTreeSet::new();
    for (key, high_idxs) in &high_by_key {
        if let Some(low_idxs) = low_by_key.get(key)
            && high_idxs.len() == 1
            && low_idxs.len() == 1
        {
            paired_high_to_low.insert(high_idxs[0], low_idxs[0]);
            consumed_low.insert(low_idxs[0]);
        }
    }
    if paired_high_to_low.is_empty() {
        return raw;
    }

    let mut slots: Vec<Option<(RepoVariant, String, String)>> = raw.into_iter().map(Some).collect();
    let mut out = Vec::with_capacity(slots.len() - consumed_low.len());
    for idx in 0..slots.len() {
        if consumed_low.contains(&idx) {
            continue;
        }
        let Some((mut v, parent_dir, stem)) = slots[idx].take() else {
            continue;
        };
        if let Some(&low_idx) = paired_high_to_low.get(&idx)
            && let Some((low_v, _, _)) = slots[low_idx].take()
        {
            v.files.extend(low_v.files);
            v.shard_count += low_v.shard_count;
            v.size_bytes = v.size_bytes.saturating_add(low_v.size_bytes);
            v.detail = Some(if v.shard_count > 2 {
                format!("High + Low Noise ({} files)", v.shard_count)
            } else {
                "High + Low Noise (2 experts)".to_owned()
            });
            out.push((v, String::new(), stem));
        } else {
            out.push((v, parent_dir, stem));
        }
    }
    out
}

fn build_diffusers_variants(files: &[RepoFileEntry], total_repo_bytes: u64) -> Vec<RepoVariant> {
    let all_paths: Vec<String> = files.iter().map(|f| f.path.clone()).collect();
    let full_variant = RepoVariant {
        id: "full-repo".to_owned(),
        label: if files.len() == 1 {
            "Full Model".to_owned()
        } else {
            format!("Full Repository ({} files)", files.len())
        },
        detail: None,
        kind: RepoVariantKind::FullRepo,
        quant_bucket: None,
        primary_gguf_path: None,
        files: all_paths.clone(),
        exclude_globs: Vec::new(),
        shard_count: files.len(),
        size_bytes: total_repo_bytes,
    };

    let has_diffusers_index = files.iter().any(|f| {
        f.path.eq_ignore_ascii_case("model_index.json")
            || f.path.eq_ignore_ascii_case("modular_model_index.json")
    });
    if !has_diffusers_index {
        return vec![full_variant];
    }

    // Check which component folders have `.safetensors` so legacy `.bin` duplicates can be skipped.
    let mut dirs_with_safetensors: BTreeSet<String> = BTreeSet::new();
    let mut has_component_safetensors = false;
    let mut has_root_index = false;
    let mut fp16_stems: BTreeSet<(String, String)> = BTreeSet::new();
    let mut full_stems: BTreeSet<(String, String)> = BTreeSet::new();

    for entry in files {
        let lower = entry.path.to_ascii_lowercase();
        let (dir, name) = split_rel_path(&lower);
        if dir.is_empty() && name.ends_with(".safetensors.index.json") {
            has_root_index = true;
        }
        if name.ends_with(".safetensors") {
            dirs_with_safetensors.insert(dir.to_owned());
            if matches!(
                dir,
                "transformer" | "transformer_2" | "unet" | "vae" | "text_encoder"
            ) {
                has_component_safetensors = true;
            }
            if let Some(base) = name.strip_suffix(".fp16.safetensors") {
                fp16_stems.insert((dir.to_owned(), base.to_owned()));
            } else if let Some(base) = name.strip_suffix(".safetensors") {
                full_stems.insert((dir.to_owned(), base.to_owned()));
            }
        }
    }

    // Legacy / alternate-framework filter predicate.
    let is_legacy_or_duplicate = |entry: &RepoFileEntry| -> bool {
        let lower = entry.path.to_ascii_lowercase();
        let (dir, name) = split_rel_path(&lower);
        if name.ends_with(".ckpt")
            || name.ends_with(".msgpack")
            || name.ends_with(".onnx")
            || name.ends_with(".onnx_data")
            || name.ends_with(".pb")
            || name.ends_with(".xml")
            || dir.starts_with("onnx")
            || dir.starts_with("openvino")
            || dir.starts_with("flax")
        {
            return true;
        }
        if name.ends_with(".bin") && dirs_with_safetensors.contains(dir) {
            return true;
        }
        // Root standalone single-file `.safetensors` duplicating Diffusers component subfolders
        // (e.g. `flux1-schnell.safetensors` alongside `transformer/`).
        if dir.is_empty()
            && !has_root_index
            && has_component_safetensors
            && name.ends_with(".safetensors")
        {
            return true;
        }
        false
    };

    let has_fp16_pairs = fp16_stems.iter().any(|k| full_stems.contains(k));

    let mut profiles: Vec<RepoVariant> = Vec::new();

    if has_fp16_pairs {
        // Profile 1: FP16 safetensors (excludes full-precision counterparts + legacy formats).
        let mut fp16_files = Vec::new();
        let mut fp16_bytes = 0u64;
        for entry in files {
            if is_legacy_or_duplicate(entry) {
                continue;
            }
            let lower = entry.path.to_ascii_lowercase();
            let (dir, name) = split_rel_path(&lower);
            if let Some(base) = name.strip_suffix(".safetensors")
                && !base.ends_with(".fp16")
                && fp16_stems.contains(&(dir.to_owned(), base.to_owned()))
            {
                continue;
            }
            fp16_bytes = fp16_bytes.saturating_add(entry.size_bytes);
            fp16_files.push(entry.path.clone());
        }
        if !fp16_files.is_empty() && fp16_bytes < total_repo_bytes {
            profiles.push(RepoVariant {
                id: "diffusers-fp16".to_owned(),
                label: "Diffusers FP16 (safetensors)".to_owned(),
                detail: Some(format!("{} files · skips legacy/FP32", fp16_files.len())),
                kind: RepoVariantKind::DiffusersProfile,
                quant_bucket: None,
                primary_gguf_path: None,
                files: fp16_files,
                exclude_globs: Vec::new(),
                shard_count: 1,
                size_bytes: fp16_bytes,
            });
        }
    }

    // Standard Diffusers safetensors profile (excludes `.fp16` duplicates when pairs exist, plus legacy).
    let mut std_files = Vec::new();
    let mut std_bytes = 0u64;
    let mut exclude_globs: Vec<String> = Vec::new();
    let mut saw_ckpt = false;
    let mut saw_msgpack = false;
    let mut saw_onnx = false;
    let mut saw_dup_bin = false;
    let mut saw_fp16_skip = false;
    let mut saw_root_dup = false;

    for entry in files {
        let lower = entry.path.to_ascii_lowercase();
        let (dir, name) = split_rel_path(&lower);
        if is_legacy_or_duplicate(entry) {
            if name.ends_with(".ckpt") {
                saw_ckpt = true;
            } else if name.ends_with(".msgpack") {
                saw_msgpack = true;
            } else if name.ends_with(".onnx")
                || name.ends_with(".onnx_data")
                || dir.starts_with("onnx")
            {
                saw_onnx = true;
            } else if name.ends_with(".bin") {
                saw_dup_bin = true;
            } else if dir.is_empty() && name.ends_with(".safetensors") {
                saw_root_dup = true;
            }
            continue;
        }
        if has_fp16_pairs
            && let Some(base) = name.strip_suffix(".fp16.safetensors")
            && full_stems.contains(&(dir.to_owned(), base.to_owned()))
        {
            saw_fp16_skip = true;
            continue;
        }
        std_bytes = std_bytes.saturating_add(entry.size_bytes);
        std_files.push(entry.path.clone());
    }

    if saw_ckpt {
        exclude_globs.push("*.ckpt".to_owned());
    }
    if saw_msgpack {
        exclude_globs.push("*.msgpack".to_owned());
    }
    if saw_onnx {
        exclude_globs.push("*.onnx".to_owned());
        exclude_globs.push("*.onnx_data".to_owned());
        exclude_globs.push("onnx/*".to_owned());
    }
    if saw_dup_bin
        && !files.iter().any(|f| {
            let l = f.path.to_ascii_lowercase();
            let (d, n) = split_rel_path(&l);
            n.ends_with(".bin") && !dirs_with_safetensors.contains(d)
        })
    {
        exclude_globs.push("*.bin".to_owned());
    }
    if saw_fp16_skip {
        exclude_globs.push("*.fp16.safetensors".to_owned());
    }
    if saw_root_dup {
        for entry in files {
            let lower = entry.path.to_ascii_lowercase();
            let (dir, name) = split_rel_path(&lower);
            if dir.is_empty() && name.ends_with(".safetensors") {
                exclude_globs.push(entry.path.clone());
            }
        }
    }

    let std_saves = total_repo_bytes.saturating_sub(std_bytes);
    if !std_files.is_empty() && std_saves >= REDUNDANT_SAVINGS_THRESHOLD {
        let label = if has_fp16_pairs {
            "Diffusers Full Precision (safetensors)".to_owned()
        } else {
            "Diffusers (Recommended)".to_owned()
        };
        let detail = Some(format!(
            "{} files · saves {}",
            std_files.len(),
            cache::format_bytes(std_saves)
        ));
        profiles.push(RepoVariant {
            id: "diffusers-standard".to_owned(),
            label,
            detail,
            kind: RepoVariantKind::DiffusersProfile,
            quant_bucket: None,
            primary_gguf_path: None,
            files: std_files,
            exclude_globs,
            shard_count: 1,
            size_bytes: std_bytes,
        });
    }

    if profiles.is_empty() {
        vec![full_variant]
    } else {
        profiles.push(full_variant);
        profiles
    }
}

/// Evaluates whether a download of `weight_bytes` will fit in the machine's VRAM or VRAM+RAM.
pub fn estimate_hardware_fit(weight_bytes: u64, hw: Option<&HardwareProfile>) -> HardwareFit {
    let Some(hw) = hw else {
        return HardwareFit::Unknown;
    };
    if hw.vram_mb == 0 && hw.system_ram_mb == 0 {
        return HardwareFit::Unknown;
    }
    const GIB: u64 = 1024 * 1024 * 1024;
    let vram_bytes = hw.vram_mb.saturating_mul(1024 * 1024);
    let ram_bytes = hw.system_ram_mb.saturating_mul(1024 * 1024);
    // KV cache / runtime activation overhead: ~12.5% of weights, clamped to 1..=4 GiB.
    let headroom = (weight_bytes / 8).clamp(GIB, 4 * GIB);
    let required = weight_bytes.saturating_add(headroom);

    if hw.backend != GpuBackend::CpuOnly && vram_bytes > 0 && required <= vram_bytes {
        return HardwareFit::FitsVram;
    }

    let hybrid_budget = if hw.unified_memory {
        (ram_bytes.saturating_mul(85)) / 100
    } else if hw.backend == GpuBackend::CpuOnly {
        (ram_bytes.saturating_mul(75)) / 100
    } else {
        vram_bytes.saturating_add((ram_bytes.saturating_mul(75)) / 100)
    };

    if hybrid_budget > 0 && required <= hybrid_budget {
        HardwareFit::HybridGpuRam
    } else {
        HardwareFit::TooLarge
    }
}

fn gguf_quality_score(label: &str, bucket: Option<QuantBucket>) -> i32 {
    let u = label.to_ascii_uppercase();
    // Prefer standard balanced quantizations in each bit tier.
    if u.contains("Q8_0") || u.contains("Q8_K") {
        80
    } else if u.contains("Q6_K") {
        72
    } else if u.contains("Q5_K_XL") || u.contains("Q5_K_M") {
        66
    } else if u.contains("Q5_K_S") || u.contains("Q5_0") || u.contains("Q5_1") {
        62
    } else if u.contains("Q4_K_XL") || u.contains("Q4_K_M") {
        58
    } else if u.contains("IQ4_NL") || u.contains("Q4_K_S") || u.contains("IQ4_XS") {
        52
    } else if u.contains("Q4_") || u.contains("MXFP4") {
        48
    } else if u.contains("Q3_K_XL") || u.contains("Q3_K_M") || u.contains("IQ3_M") {
        38
    } else if u.contains("IQ3_S") || u.contains("Q3_K_S") || u.contains("IQ3_XXS") {
        34
    } else if u.contains("Q2_K_XL") || u.contains("IQ2_M") || u.contains("IQ2_S") {
        24
    } else if u.contains("IQ2_XS") || u.contains("IQ2_XXS") || u.contains("Q2_") {
        20
    } else if u.contains("IQ1_M") || u.contains("IQ1_S") {
        10
    } else if u.contains("BF16") || u.contains("F16") || u.contains("FP16") {
        // Full 16-bit is high quality but usually overkill compared to Q8_0 unless it fits easily.
        76
    } else {
        match bucket {
            Some(QuantBucket::Bit8) => 78,
            Some(QuantBucket::Bit6) => 70,
            Some(QuantBucket::Bit5) => 60,
            Some(QuantBucket::Bit4) => 50,
            Some(QuantBucket::Bit3) => 35,
            Some(QuantBucket::Bit2) => 22,
            Some(QuantBucket::Bit1) => 10,
            Some(QuantBucket::Bit16) => 74,
            _ => 30,
        }
    }
}

/// Picks the best recommended variant index in `manifest` for the user's hardware.
pub fn recommend_variant(
    manifest: &RepoManifest,
    hw: Option<&HardwareProfile>,
    extra_bytes: u64,
    preferred_quant: Option<&str>,
) -> Option<usize> {
    if manifest.variants.is_empty() {
        return None;
    }
    if !manifest.is_gguf_repo {
        return Some(0);
    }

    // Honor an explicit preferred quant (e.g. from Suggested Models) when it fits.
    if let Some(pref) = preferred_quant
        && let Some((idx, _)) = manifest.variants.iter().enumerate().find(|(_, v)| {
            v.label.eq_ignore_ascii_case(pref)
                && estimate_hardware_fit(v.size_bytes.saturating_add(extra_bytes), hw)
                    != HardwareFit::TooLarge
        })
    {
        return Some(idx);
    }

    let Some(hw_ref) = hw else {
        // Without hardware info, pick a safe balanced 4-bit default (Q4_K_M / UD-Q4_K_M / IQ4_XS).
        return manifest
            .variants
            .iter()
            .enumerate()
            .max_by_key(|(_, v)| {
                let is_q4_sweet = v.quant_bucket == Some(QuantBucket::Bit4);
                (
                    is_q4_sweet,
                    gguf_quality_score(&v.label, v.quant_bucket),
                    std::cmp::Reverse(v.size_bytes),
                )
            })
            .map(|(i, _)| i);
    };

    // 1. Best high-utility variant (>= 3-bit) that fits cleanly inside GPU VRAM
    //    (avoiding recommending severely degraded 1-bit/2-bit quants when a 4-bit quant fits in GPU+RAM).
    let vram_pick = manifest
        .variants
        .iter()
        .enumerate()
        .filter(|(_, v)| {
            !matches!(v.quant_bucket, Some(QuantBucket::Bit1 | QuantBucket::Bit2))
                && estimate_hardware_fit(v.size_bytes.saturating_add(extra_bytes), Some(hw_ref))
                    == HardwareFit::FitsVram
        })
        .max_by_key(|(_, v)| {
            let ud_bonus = i32::from(v.label.starts_with("UD-"));
            (
                gguf_quality_score(&v.label, v.quant_bucket),
                ud_bonus,
                v.size_bytes,
            )
        })
        .map(|(i, _)| i);
    if vram_pick.is_some() {
        return vram_pick;
    }

    // 2. Otherwise pick the best practical 4-bit (or 3-bit) quant in Hybrid GPU+RAM,
    //    or fall back to a 1-bit/2-bit VRAM quant if nothing >= 3-bit fits in memory.
    let hybrid_pick = manifest
        .variants
        .iter()
        .enumerate()
        .filter(|(_, v)| {
            !matches!(v.quant_bucket, Some(QuantBucket::Bit1 | QuantBucket::Bit2))
                && estimate_hardware_fit(v.size_bytes.saturating_add(extra_bytes), Some(hw_ref))
                    == HardwareFit::HybridGpuRam
        })
        .max_by_key(|(_, v)| {
            let tier_pref = match v.quant_bucket {
                Some(QuantBucket::Bit4) => 40,
                Some(QuantBucket::Bit3) => 30,
                Some(QuantBucket::Bit5) => 25,
                Some(QuantBucket::Bit6) => 15,
                Some(QuantBucket::Bit8) => 10,
                _ => 0,
            };
            let ud_bonus = i32::from(v.label.starts_with("UD-"));
            (
                tier_pref,
                gguf_quality_score(&v.label, v.quant_bucket),
                ud_bonus,
                std::cmp::Reverse(v.size_bytes),
            )
        })
        .map(|(i, _)| i);
    if hybrid_pick.is_some() {
        return hybrid_pick;
    }

    // 3. Final fallback: allow 1-bit/2-bit variants that fit in VRAM or GPU+RAM.
    manifest
        .variants
        .iter()
        .enumerate()
        .filter(|(_, v)| {
            estimate_hardware_fit(v.size_bytes.saturating_add(extra_bytes), Some(hw_ref))
                != HardwareFit::TooLarge
        })
        .max_by_key(|(_, v)| (gguf_quality_score(&v.label, v.quant_bucket), v.size_bytes))
        .map(|(i, _)| i)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::parse_nvidia_smi_csv;

    const GIB: u64 = 1024 * 1024 * 1024;

    #[test]
    fn parse_gguf_shard_handles_single_multi_and_utf8() {
        assert_eq!(
            parse_gguf_shard("Huihui-Qwen4-UD-Q4_K_M-00001-of-00002.gguf"),
            Some(("Huihui-Qwen4-UD-Q4_K_M", 1, 2))
        );
        assert_eq!(
            parse_gguf_shard("模型-BF16-00003-of-00003.gguf"),
            Some(("模型-BF16", 3, 3))
        );
        assert_eq!(parse_gguf_shard("Qwen3-8B-Q4_K_M.gguf"), None);
        assert_eq!(parse_gguf_shard("not-a-gguf.safetensors"), None);
        assert_eq!(
            reconstruct_gguf_shard_paths("UD-Q4_K_M/Huihui-Qwen4-UD-Q4_K_M-00002-of-00002.gguf"),
            Some(vec![
                "UD-Q4_K_M/Huihui-Qwen4-UD-Q4_K_M-00001-of-00002.gguf".to_owned(),
                "UD-Q4_K_M/Huihui-Qwen4-UD-Q4_K_M-00002-of-00002.gguf".to_owned(),
            ])
        );
        assert_eq!(reconstruct_gguf_shard_paths("Qwen3-8B-Q4_K_M.gguf"), None);
    }

    #[test]
    fn huihui_multi_quant_manifest_groups_shards_disambiguates_duplicates_and_recommends() {
        let files = vec![
            RepoFileEntry {
                path: "config.json".to_owned(),
                size_bytes: 2048,
            },
            RepoFileEntry {
                path: "mmproj-BF16.gguf".to_owned(),
                size_bytes: GIB,
            },
            RepoFileEntry {
                path: "mmproj-F16.gguf".to_owned(),
                size_bytes: GIB,
            },
            RepoFileEntry {
                path: "Huihui-Qwen4-35B-A3B-UD-IQ1_S.gguf".to_owned(),
                size_bytes: 21 * GIB,
            },
            // Two distinct IQ2_S variants (13.4 GB vs 54.3 GB) in separate subfolders!
            RepoFileEntry {
                path: "lite/Huihui-Qwen4-35B-A3B-IQ2_S.gguf".to_owned(),
                size_bytes: 13 * GIB,
            },
            RepoFileEntry {
                path: "full/Huihui-Qwen4-35B-A3B-IQ2_S-00001-of-00002.gguf".to_owned(),
                size_bytes: 27 * GIB,
            },
            RepoFileEntry {
                path: "full/Huihui-Qwen4-35B-A3B-IQ2_S-00002-of-00002.gguf".to_owned(),
                size_bytes: 27 * GIB,
            },
            // Multi-shard UD-Q4_K_M (2 shards = 35 GB total)
            RepoFileEntry {
                path: "UD-Q4_K_M/Huihui-Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf".to_owned(),
                size_bytes: 20 * GIB,
            },
            RepoFileEntry {
                path: "UD-Q4_K_M/Huihui-Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf".to_owned(),
                size_bytes: 15 * GIB,
            },
            // Multi-shard BF16 (3 shards = 113 GB total)
            RepoFileEntry {
                path: "BF16/Huihui-Qwen4-35B-A3B-BF16-00001-of-00003.gguf".to_owned(),
                size_bytes: 40 * GIB,
            },
            RepoFileEntry {
                path: "BF16/Huihui-Qwen4-35B-A3B-BF16-00002-of-00003.gguf".to_owned(),
                size_bytes: 40 * GIB,
            },
            RepoFileEntry {
                path: "BF16/Huihui-Qwen4-35B-A3B-BF16-00003-of-00003.gguf".to_owned(),
                size_bytes: 33 * GIB,
            },
        ];

        let manifest =
            build_repo_manifest("huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF", &files);
        assert!(manifest.is_gguf_repo);
        assert_eq!(manifest.variants.len(), 5);
        assert_eq!(manifest.mmproj_options.len(), 2);
        assert_eq!(manifest.mmproj_options[0].label, "BF16");
        assert_eq!(manifest.metadata_files.len(), 1);

        // Distinct IQ2_S variants stay separate and get disambiguated!
        let iq2s: Vec<&RepoVariant> = manifest
            .variants
            .iter()
            .filter(|v| v.label == "IQ2_S")
            .collect();
        assert_eq!(iq2s.len(), 2);
        assert_eq!(iq2s[0].size_bytes, 13 * GIB);
        assert_eq!(iq2s[0].detail.as_deref(), Some("lite"));
        assert_eq!(iq2s[1].size_bytes, 54 * GIB);
        assert_eq!(iq2s[1].shard_count, 2);
        assert_eq!(iq2s[1].detail.as_deref(), Some("full · 2 shards"));

        // UD-Q4_K_M merges 2 shards cleanly into 35 GB!
        let q4 = manifest
            .variants
            .iter()
            .find(|v| v.label == "UD-Q4_K_M")
            .unwrap();
        assert_eq!(q4.size_bytes, 35 * GIB);
        assert_eq!(q4.files.len(), 2);
        assert_eq!(q4.quant_bucket, Some(QuantBucket::Bit4));

        // Hardware fit on RTX 4090 24 GB + 64 GB RAM:
        // - 13 GB IQ2_S fits in VRAM; 35 GB UD-Q4_K_M is Hybrid GPU+RAM; 113 GB BF16 is TooLarge!
        let rtx4090 = parse_nvidia_smi_csv("NVIDIA GeForce RTX 4090, 24576, 8.9", 65_536).unwrap();
        assert_eq!(
            estimate_hardware_fit(13 * GIB, Some(&rtx4090)),
            HardwareFit::FitsVram
        );
        assert_eq!(
            estimate_hardware_fit(35 * GIB, Some(&rtx4090)),
            HardwareFit::HybridGpuRam
        );
        assert_eq!(
            estimate_hardware_fit(113 * GIB, Some(&rtx4090)),
            HardwareFit::TooLarge
        );

        // On 12 GB RTX 3080 Ti + 64 GB RAM (nothing fits purely in 12 GB VRAM): recommends UD-Q4_K_M!
        let rtx3080ti =
            parse_nvidia_smi_csv("NVIDIA GeForce RTX 3080 Ti, 12288, 8.6", 65_536).unwrap();
        let rec_idx = recommend_variant(&manifest, Some(&rtx3080ti), GIB, None).unwrap();
        assert_eq!(manifest.variants[rec_idx].label, "UD-Q4_K_M");
    }

    #[test]
    fn diffusers_repo_detects_fp16_and_legacy_profiles() {
        let files = vec![
            RepoFileEntry {
                path: "model_index.json".to_owned(),
                size_bytes: 512,
            },
            RepoFileEntry {
                path: "sd_xl_base_1.0.safetensors".to_owned(),
                size_bytes: 6 * GIB,
            },
            RepoFileEntry {
                path: "unet/diffusion_pytorch_model.safetensors".to_owned(),
                size_bytes: 10 * GIB,
            },
            RepoFileEntry {
                path: "unet/diffusion_pytorch_model.fp16.safetensors".to_owned(),
                size_bytes: 5 * GIB,
            },
            RepoFileEntry {
                path: "unet/diffusion_pytorch_model.bin".to_owned(),
                size_bytes: 10 * GIB,
            },
            RepoFileEntry {
                path: "vae/diffusion_pytorch_model.safetensors".to_owned(),
                size_bytes: 330 * 1024 * 1024,
            },
            RepoFileEntry {
                path: "vae/diffusion_pytorch_model.fp16.safetensors".to_owned(),
                size_bytes: 165 * 1024 * 1024,
            },
            RepoFileEntry {
                path: "model.ckpt".to_owned(),
                size_bytes: 6 * GIB,
            },
        ];

        let manifest = build_repo_manifest("stabilityai/stable-diffusion-xl-base-1.0", &files);
        assert!(!manifest.is_gguf_repo);
        assert_eq!(manifest.variants.len(), 3);
        assert_eq!(manifest.variants[0].id, "diffusers-fp16");
        assert!(manifest.variants[0].size_bytes < 6 * GIB);
        assert_eq!(manifest.variants[1].id, "diffusers-standard");
        assert!(manifest.variants[1].size_bytes < 11 * GIB);
        assert_eq!(manifest.variants[2].id, "full-repo");
        assert_eq!(manifest.variants[2].size_bytes, manifest.total_repo_bytes);
    }

    #[test]
    fn parse_tree_response_prefers_lfs_size_and_filters_dirs() {
        let json = r#"[
            {"type": "directory", "path": "UD-Q4_K_M"},
            {"type": "file", "path": "config.json", "size": 1024},
            {"type": "file", "path": "UD-Q4_K_M/model.gguf", "size": 134, "lfs": {"size": 35000000000}},
            {"type": "file", "path": "../escape.gguf", "size": 999}
        ]"#;
        let parsed = parse_tree_response(json).unwrap();
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].path, "config.json");
        assert_eq!(parsed[0].size_bytes, 1024);
        assert_eq!(parsed[1].path, "UD-Q4_K_M/model.gguf");
        assert_eq!(parsed[1].size_bytes, 35_000_000_000);
    }

    #[test]
    fn lora_repo_builds_per_file_safetensors_variants_with_metadata() {
        let files = vec![
            RepoFileEntry {
                path: "README.md".to_owned(),
                size_bytes: 2048,
            },
            RepoFileEntry {
                path: "flux2_klein_9b_v1.safetensors".to_owned(),
                size_bytes: 240 * 1024 * 1024,
            },
            RepoFileEntry {
                path: "flux2_klein_9b_v2.safetensors".to_owned(),
                size_bytes: 245 * 1024 * 1024,
            },
        ];
        let manifest = build_repo_manifest("studio/flux2-klein-style-lora", &files);
        assert!(manifest.is_lora_repo);
        assert!(!manifest.is_gguf_repo);
        assert_eq!(manifest.metadata_files.len(), 1);
        assert_eq!(manifest.variants.len(), 3); // 2 safetensors + All Files
        assert_eq!(manifest.variants[0].kind, RepoVariantKind::LoraFile);
        assert_eq!(manifest.variants[0].label, "flux2_klein_9b_v1");
        assert_eq!(manifest.variants[1].kind, RepoVariantKind::LoraFile);
        assert_eq!(manifest.variants[2].kind, RepoVariantKind::FullRepo);
    }

    #[test]
    fn wan22_dual_expert_gguf_repo_pairs_high_and_low_noise_into_single_variants() {
        let files = vec![
            RepoFileEntry {
                path: "HighNoise/Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf".to_owned(),
                size_bytes: 9 * GIB,
            },
            RepoFileEntry {
                path: "LowNoise/Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf".to_owned(),
                size_bytes: 9 * GIB,
            },
            RepoFileEntry {
                path: "HighNoise/Wan2.2-I2V-A14B-HighNoise-Q6_K.gguf".to_owned(),
                size_bytes: 12 * GIB,
            },
            RepoFileEntry {
                path: "LowNoise/Wan2.2-I2V-A14B-LowNoise-Q6_K.gguf".to_owned(),
                size_bytes: 12 * GIB,
            },
        ];
        let manifest = build_repo_manifest("QuantStack/Wan2.2-I2V-A14B-GGUF", &files);
        assert!(manifest.is_gguf_repo);
        assert_eq!(manifest.variants.len(), 2);

        let q4 = manifest
            .variants
            .iter()
            .find(|v| v.label == "Q4_K_M")
            .unwrap();
        assert_eq!(q4.files.len(), 2);
        assert_eq!(q4.size_bytes, 18 * GIB);
        assert_eq!(q4.detail.as_deref(), Some("High + Low Noise (2 experts)"));
        assert_eq!(
            q4.primary_gguf_path.as_deref(),
            Some("HighNoise/Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf")
        );

        let flat_files = vec![
            RepoFileEntry {
                path: "wan2.2_i2v_high_noise_14B_Q5_K_M.gguf".to_owned(),
                size_bytes: 10 * GIB,
            },
            RepoFileEntry {
                path: "wan2.2_i2v_low_noise_14B_Q5_K_M.gguf".to_owned(),
                size_bytes: 10 * GIB,
            },
        ];
        let flat_manifest = build_repo_manifest("bullerwins/Wan2.2-I2V-A14B-GGUF", &flat_files);
        assert_eq!(flat_manifest.variants.len(), 1);
        assert_eq!(flat_manifest.variants[0].label, "Q5_K_M");
        assert_eq!(flat_manifest.variants[0].files.len(), 2);
        assert_eq!(flat_manifest.variants[0].size_bytes, 20 * GIB);

        // Non-ASCII filenames whose `len - 5` lands inside a multi-byte UTF-8 character
        // must never panic in `parse_gguf_shard` or `build_gguf_variants`.
        assert!(parse_gguf_shard("模型.pt").is_none());
        assert!(parse_gguf_shard("测试.txt").is_none());
        let utf8_files = vec![
            RepoFileEntry {
                path: "模型.gguf".to_owned(),
                size_bytes: 1024,
            },
            RepoFileEntry {
                path: "测试.txt".to_owned(),
                size_bytes: 128,
            },
        ];
        let utf8_manifest = build_repo_manifest("demo/utf8-gguf", &utf8_files);
        assert!(utf8_manifest.is_gguf_repo);
    }
}
