//! Hugging Face Hub model search (autocomplete) and cancellable background downloads
//! into the local HF cache directory. Always call network/disk functions off the UI thread.

use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fmt;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::hf::auth::default_hf_home;
use crate::hf::cache::{self, LoraMetadata, ModelCategory};
use crate::hf::variants::{self, RepoFileEntry, RepoManifest};
use crate::project::ModelAdapter;

const HF_API_MODELS: &str = "https://huggingface.co/api/models";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HubModelResult {
    pub repo_id: String,
    pub pipeline_tag: Option<String>,
    pub category: ModelCategory,
    pub downloads: u64,
    pub likes: u64,
    pub gated: bool,
    /// True when ligma recognizes a compatible diffusion/audio adapter, LoRA target, or GGUF LLM support.
    pub supported: bool,
    /// All categories this model can serve (e.g. `[VideoGeneration, AudioGeneration]` for MiniMax-H3 & LTX-2).
    pub supported_categories: Vec<ModelCategory>,
    /// Populated when this Hub repo is a LoRA adapter.
    pub lora: Option<LoraMetadata>,
}

impl HubModelResult {
    pub fn supports_category(&self, cat: ModelCategory) -> bool {
        if !self.supported_categories.is_empty() {
            return self.supported_categories.contains(&cat);
        }
        self.category == cat
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DownloadSelection {
    /// Download all files in the repository.
    FullRepo,
    /// Download a specific subset of files (e.g. a single GGUF quant + optional mmproj, or a Diffusers profile).
    Files {
        variant_label: String,
        files: Vec<String>,
        #[serde(default)]
        exclude_globs: Vec<String>,
        #[serde(default)]
        total_bytes: Option<u64>,
    },
}

/// Filename written inside `models--<org>--<repo>/` while a download is in progress so
/// restarting the app still knows which exact variant to resume instead of falling back to FullRepo.
pub const PENDING_DOWNLOAD_FILE: &str = ".ligma-download.json";

pub fn save_pending_download_selection(
    hf_home: &Path,
    repo_id: &str,
    selection: &DownloadSelection,
) {
    let Ok(cache_dir_name) = cache::repo_cache_dir_name(repo_id) else {
        return;
    };
    let model_dir = hf_home.join("hub").join(cache_dir_name);
    if fs::create_dir_all(&model_dir).is_err() {
        return;
    }
    if let Ok(json) = serde_json::to_string_pretty(selection) {
        let _ = fs::write(model_dir.join(PENDING_DOWNLOAD_FILE), json);
    }
}

pub fn load_pending_download_selection(model_dir: &Path) -> Option<DownloadSelection> {
    let raw = fs::read_to_string(model_dir.join(PENDING_DOWNLOAD_FILE)).ok()?;
    let sel: DownloadSelection = serde_json::from_str(&raw).ok()?;
    if let DownloadSelection::Files { ref files, .. } = sel
        && files
            .iter()
            .any(|f| crate::bundle::validate_bundle_rel_path(f).is_err())
    {
        return None;
    }
    Some(sel)
}

pub fn clear_pending_download_selection(hf_home: &Path, repo_id: &str) {
    let Ok(cache_dir_name) = cache::repo_cache_dir_name(repo_id) else {
        return;
    };
    let path = hf_home
        .join("hub")
        .join(cache_dir_name)
        .join(PENDING_DOWNLOAD_FILE);
    let _ = fs::remove_file(path);
}

impl DownloadSelection {
    pub fn variant_label(&self) -> Option<&str> {
        match self {
            DownloadSelection::FullRepo => None,
            DownloadSelection::Files { variant_label, .. } => Some(variant_label.as_str()),
        }
    }

    pub fn total_bytes(&self) -> Option<u64> {
        match self {
            DownloadSelection::FullRepo => None,
            DownloadSelection::Files { total_bytes, .. } => *total_bytes,
        }
    }

    pub fn display_title(&self, repo_id: &str) -> String {
        match self {
            DownloadSelection::FullRepo => repo_id.to_owned(),
            DownloadSelection::Files {
                variant_label,
                total_bytes,
                ..
            } => {
                let short_repo = repo_id.rsplit('/').next().unwrap_or(repo_id);
                match total_bytes {
                    Some(b) if *b > 0 => {
                        format!(
                            "{short_repo} · {variant_label} ({})",
                            cache::format_bytes(*b)
                        )
                    }
                    _ => format!("{short_repo} · {variant_label}"),
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub enum DownloadState {
    Idle,
    Downloading {
        repo_id: String,
        variant_label: Option<String>,
        detail: String,
        progress: Option<f32>,
        cancel: Arc<AtomicBool>,
    },
}

impl DownloadState {
    pub fn is_downloading(&self) -> bool {
        matches!(self, DownloadState::Downloading { .. })
    }

    pub fn active_repo(&self) -> Option<&str> {
        match self {
            DownloadState::Idle => None,
            DownloadState::Downloading { repo_id, .. } => Some(repo_id.as_str()),
        }
    }

    pub fn active_variant(&self) -> Option<&str> {
        match self {
            DownloadState::Idle => None,
            DownloadState::Downloading { variant_label, .. } => variant_label.as_deref(),
        }
    }

    pub fn cancel_active(&self) {
        if let DownloadState::Downloading { cancel, .. } = self {
            cancel.store(true, Ordering::Relaxed);
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum DownloadEvent {
    Progress {
        repo_id: String,
        detail: String,
        progress: Option<f32>,
    },
    Done {
        repo_id: String,
    },
    Cancelled {
        repo_id: String,
    },
    Error {
        repo_id: String,
        message: String,
    },
}

#[derive(Debug)]
pub enum HubError {
    Unauthorized(String),
    Network(String),
    Parse(String),
    Io(io::Error),
    Cancelled,
}

impl fmt::Display for HubError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HubError::Unauthorized(repo) => write!(
                f,
                "access denied for {repo} (401/403): sign in and accept the model license on huggingface.co"
            ),
            HubError::Network(msg) => write!(f, "HF Hub error: {msg}"),
            HubError::Parse(msg) => write!(f, "HF Hub parse error: {msg}"),
            HubError::Io(e) => write!(f, "download I/O error: {e}"),
            HubError::Cancelled => write!(f, "download cancelled"),
        }
    }
}

impl std::error::Error for HubError {}

impl From<io::Error> for HubError {
    fn from(err: io::Error) -> Self {
        HubError::Io(err)
    }
}

/// RFC 3986 percent-encoding for URL query values.
pub fn encode_query_component(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for byte in input.bytes() {
        let unreserved = byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~');
        if unreserved {
            out.push(byte as char);
        } else {
            out.push('%');
            let hi = byte >> 4;
            let lo = byte & 0x0f;
            out.push(hex_digit(hi));
            out.push(hex_digit(lo));
        }
    }
    out
}

fn hex_digit(n: u8) -> char {
    match n {
        0..=9 => (b'0' + n) as char,
        _ => (b'A' + (n - 10)) as char,
    }
}

pub fn classify_pipeline_tag(pipeline_tag: Option<&str>, repo_id: &str) -> ModelCategory {
    if let Some(tag) = pipeline_tag {
        let lower = tag.to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "text-to-audio" | "audio-to-audio" | "text-to-speech" | "audio-generation"
        ) {
            return ModelCategory::AudioGeneration;
        }
        if matches!(
            lower.as_str(),
            "text-to-video" | "image-to-video" | "video-to-video" | "video-text-to-text"
        ) {
            return ModelCategory::VideoGeneration;
        }
        if matches!(
            lower.as_str(),
            "text-to-image" | "image-to-image" | "inpainting" | "unconditional-image-generation"
        ) {
            return ModelCategory::ImageGeneration;
        }
        if matches!(
            lower.as_str(),
            "text-generation" | "text2text-generation" | "conversational"
        ) {
            return ModelCategory::LocalInference;
        }
    }
    cache::classify_model(repo_id, &[])
}

pub fn build_search_url(query: &str, limit: usize) -> String {
    let encoded = encode_query_component(query.trim());
    format!("{HF_API_MODELS}?search={encoded}&limit={limit}&sort=downloads&direction=-1")
}

pub fn build_lora_search_url(query: &str, limit: usize) -> String {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        format!(
            "{HF_API_MODELS}?filter=lora&cardData=true&limit={limit}&sort=downloads&direction=-1"
        )
    } else {
        let encoded = encode_query_component(trimmed);
        format!(
            "{HF_API_MODELS}?filter=lora&cardData=true&search={encoded}&limit={limit}&sort=downloads&direction=-1"
        )
    }
}

/// Normalizes a user search query (supporting pasted `https://huggingface.co/org/repo/...` URLs)
/// and returns `(search_query, exact_repo_id_if_detected)`.
pub fn normalize_repo_query(raw: &str) -> (String, Option<String>) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return (String::new(), None);
    }

    let stripped_url = trimmed
        .strip_prefix("https://huggingface.co/")
        .or_else(|| trimmed.strip_prefix("http://huggingface.co/"))
        .or_else(|| trimmed.strip_prefix("https://hf.co/"))
        .or_else(|| trimmed.strip_prefix("http://hf.co/"))
        .or_else(|| trimmed.strip_prefix("huggingface.co/"))
        .or_else(|| trimmed.strip_prefix("hf.co/"));

    if let Some(rest) = stripped_url {
        let clean = rest
            .split(['?', '#'])
            .next()
            .unwrap_or(rest)
            .trim_matches('/');
        let parts: Vec<&str> = clean.split('/').collect();
        if parts.len() >= 2 && is_valid_repo_segment(parts[0]) && is_valid_repo_segment(parts[1]) {
            let repo = format!("{}/{}", parts[0], parts[1]);
            return (repo.clone(), Some(repo));
        }
    }

    if let Some((org, repo)) = trimmed.split_once('/')
        && !repo.contains('/')
        && is_valid_repo_segment(org)
        && is_valid_repo_segment(repo)
    {
        return (trimmed.to_owned(), Some(trimmed.to_owned()));
    }

    (trimmed.to_owned(), None)
}

fn is_valid_repo_segment(seg: &str) -> bool {
    !seg.is_empty()
        && !seg.starts_with('.')
        && seg
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

fn encode_repo_path(repo_id: &str) -> String {
    repo_id
        .split('/')
        .map(encode_query_component)
        .collect::<Vec<_>>()
        .join("/")
}

/// Evaluates whether a Hugging Face Hub search result is compatible with ligma's supported
/// diffusion/audio adapters, LoRA targets, or `llama-server` GGUF inference, returning
/// `(primary_category, supported, supported_categories, lora_metadata)`.
fn classify_hub_model_with_card(
    repo_id: &str,
    pipeline_tag: Option<&str>,
    library_name: Option<&str>,
    tags: &[String],
    card_base_models: &[String],
    card_triggers: &[String],
) -> (
    ModelCategory,
    bool,
    Vec<ModelCategory>,
    Option<LoraMetadata>,
) {
    let base_cat = classify_pipeline_tag(pipeline_tag, repo_id);

    // Collect explicit base_model references from both cardData and HF Hub tags.
    let mut base_models: Vec<String> = card_base_models.to_vec();
    let mut has_lora_tag = library_name.is_some_and(|l| l.eq_ignore_ascii_case("peft"));
    let mut has_adapter_rel_tag = false;
    let mut saw_diffusers_pipeline_tag = false;
    let mut matched_pipeline_class: Option<(ModelCategory, ModelAdapter)> = None;

    for tag in tags {
        let lower_tag = tag.to_ascii_lowercase();
        if let Some(cls) = lower_tag.strip_prefix("diffusers:") {
            saw_diffusers_pipeline_tag = true;
            if matched_pipeline_class.is_none() {
                matched_pipeline_class = cache::adapter_from_pipeline_class(cls);
            }
        }
        if matches!(
            lower_tag.as_str(),
            "lora" | "peft" | "lycoris" | "lokr" | "loha" | "template:sd-lora"
        ) {
            has_lora_tag = true;
        }
        if let Some(bm) = tag.strip_prefix("base_model:adapter:") {
            has_adapter_rel_tag = true;
            let clean = bm.trim();
            if !clean.is_empty() && !base_models.iter().any(|b| b.eq_ignore_ascii_case(clean)) {
                base_models.push(clean.to_owned());
            }
        } else if let Some(bm) = tag.strip_prefix("base_model:") {
            let clean = bm.trim();
            if !clean.is_empty()
                && !clean.contains(':')
                && !base_models.iter().any(|b| b.eq_ignore_ascii_case(clean))
            {
                base_models.push(clean.to_owned());
            }
        }
    }

    // 1. LoRA adapter detection runs BEFORE base-model repo-ID heuristics so repos like
    //    `user/FLUX.2-klein-9b-watercolor-lora` classify as LoRAs instead of full base models!
    let is_lora = has_lora_tag
        || has_adapter_rel_tag
        || (!saw_diffusers_pipeline_tag && cache::repo_id_looks_like_lora(repo_id));
    if is_lora {
        let (lora_meta, lora_supported) = crate::models::detect_lora_target(
            &base_models,
            repo_id,
            tags,
            None,
            card_triggers.to_vec(),
            Vec::new(),
        );
        return (
            ModelCategory::Lora,
            lora_supported,
            vec![ModelCategory::Lora],
            Some(lora_meta),
        );
    }

    // 2. Authoritative Diffusers pipeline tag (`diffusers:StableDiffusionXLPipeline`, etc.).
    if let Some((cat, adapter)) = matched_pipeline_class {
        return (cat, true, adapter.supported_categories(repo_id), None);
    }

    // 3. Known supported image / video / audio model family by repo ID (covers GGUF diffusion,
    //    V2A Foley repos, ModularPipeline repos like MiniMax-H3, custom pipeline subclasses,
    //    and Transformers audio like MusicGen/Bark).
    if let Some((cat, adapter)) = cache::detect_supported_repo_id(repo_id) {
        return (cat, true, adapter.supported_categories(repo_id), None);
    }
    if saw_diffusers_pipeline_tag {
        // Explicit Diffusers pipeline class tag that doesn't match any supported adapter.
        return (base_cat, false, vec![base_cat], None);
    }

    // 4. Local GGUF LLMs / Vision LLMs runnable via `llama-server`.
    let has_gguf = library_name.is_some_and(|l| l.eq_ignore_ascii_case("gguf"))
        || tags.iter().any(|t| t.eq_ignore_ascii_case("gguf"))
        || repo_id.to_ascii_lowercase().contains("gguf");
    if has_gguf {
        let is_llm_tag = pipeline_tag.is_none_or(|p| {
            matches!(
                p.to_ascii_lowercase().as_str(),
                "text-generation"
                    | "text2text-generation"
                    | "conversational"
                    | "image-text-to-text"
                    | "any-to-any"
            )
        });
        if is_llm_tag
            && matches!(
                base_cat,
                ModelCategory::LocalInference | ModelCategory::Other
            )
        {
            return (
                ModelCategory::LocalInference,
                true,
                vec![ModelCategory::LocalInference],
                None,
            );
        }
    }

    (base_cat, false, vec![base_cat], None)
}

fn extract_card_strings(card: &serde_json::Value, key: &str) -> Vec<String> {
    let mut out = Vec::new();
    match card.get(key) {
        Some(serde_json::Value::String(s)) => {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                out.push(trimmed.to_owned());
            }
        }
        Some(serde_json::Value::Array(arr)) => {
            for item in arr {
                if let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty())
                    && !out.iter().any(|e: &String| e.eq_ignore_ascii_case(s))
                {
                    out.push(s.to_owned());
                }
            }
        }
        _ => {}
    }
    out
}

fn parse_model_item(item: &serde_json::Value) -> Option<HubModelResult> {
    let repo_id = item
        .get("id")
        .or_else(|| item.get("modelId"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())?;

    let pipeline_tag = item
        .get("pipeline_tag")
        .and_then(|v| v.as_str())
        .map(str::to_owned);
    let library_name = item.get("library_name").and_then(|v| v.as_str());
    let tags: Vec<String> = item
        .get("tags")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default();
    let mut card_base_models: Vec<String> = Vec::new();
    let mut card_triggers: Vec<String> = Vec::new();
    if let Some(card) = item.get("cardData") {
        card_base_models.extend(extract_card_strings(card, "base_model"));
        for k in ["instance_prompt", "trigger_word", "trigger_words"] {
            for t in extract_card_strings(card, k) {
                if !card_triggers.iter().any(|e| e.eq_ignore_ascii_case(&t)) {
                    card_triggers.push(t);
                }
            }
        }
    }
    let downloads = item.get("downloads").and_then(|v| v.as_u64()).unwrap_or(0);
    let likes = item.get("likes").and_then(|v| v.as_u64()).unwrap_or(0);
    let gated = match item.get("gated") {
        Some(serde_json::Value::Bool(b)) => *b,
        Some(serde_json::Value::String(s)) => !s.is_empty() && s != "false",
        _ => false,
    };
    let (category, supported, supported_categories, lora) = classify_hub_model_with_card(
        repo_id,
        pipeline_tag.as_deref(),
        library_name,
        &tags,
        &card_base_models,
        &card_triggers,
    );

    Some(HubModelResult {
        repo_id: repo_id.to_owned(),
        pipeline_tag,
        category,
        downloads,
        likes,
        gated,
        supported,
        supported_categories,
        lora,
    })
}

/// Pure JSON parser for `GET /api/models` search results.
pub fn parse_search_results(body: &str) -> Result<Vec<HubModelResult>, HubError> {
    let items: Vec<serde_json::Value> =
        serde_json::from_str(body).map_err(|e| HubError::Parse(e.to_string()))?;

    let mut out = Vec::with_capacity(items.len());
    for item in &items {
        if let Some(parsed) = parse_model_item(item) {
            out.push(parsed);
        }
    }
    Ok(out)
}

pub fn filter_search_results(
    results: &[HubModelResult],
    filter: Option<ModelCategory>,
    supported_only: bool,
) -> Vec<HubModelResult> {
    results
        .iter()
        .filter(|r| !supported_only || r.supported)
        .filter(|r| filter.is_none_or(|cat| r.supports_category(cat)))
        .cloned()
        .collect()
}

pub fn filter_lora_results(
    results: &[HubModelResult],
    adapter_filter: Option<ModelAdapter>,
    supported_only: bool,
) -> Vec<HubModelResult> {
    results
        .iter()
        .filter(|r| !supported_only || r.supported)
        .filter(|r| {
            adapter_filter.is_none_or(|a| {
                r.lora
                    .as_ref()
                    .and_then(|l| l.target_adapter)
                    .is_some_and(|t| t == a)
            })
        })
        .cloned()
        .collect()
}

/// Queries Hugging Face Hub specifically for LoRA adapters (`filter=lora&cardData=true`),
/// also accepting pasted HF URLs and exact `org/repo` lookups. Blocks; call off the UI thread.
pub fn search_loras(
    query: &str,
    token: Option<&str>,
    limit: usize,
) -> Result<Vec<HubModelResult>, HubError> {
    let (normalized, exact_repo) = normalize_repo_query(query);
    if normalized.len() < 2 {
        return Ok(Vec::new());
    }
    let url = build_lora_search_url(&normalized, limit);
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(15)))
        .http_status_as_error(false)
        .build()
        .new_agent();

    let mut req = agent
        .get(&url)
        .header("User-Agent", concat!("ligma/", env!("CARGO_PKG_VERSION")));
    if let Some(tok) = token {
        req = req.header("Authorization", &format!("Bearer {tok}"));
    }

    let mut resp = req.call().map_err(|e| HubError::Network(e.to_string()))?;
    let status = resp.status().as_u16();
    if !(200..300).contains(&status) {
        return Err(HubError::Network(format!("HTTP {status}")));
    }
    let body = resp
        .body_mut()
        .read_to_string()
        .map_err(|e| HubError::Parse(e.to_string()))?;
    let mut results = parse_search_results(&body)?;

    // Ensure every result returned from the `filter=lora` endpoint carries `LoraMetadata`
    // (even if a community repo omitted `lora` in its returned tags array).
    for r in &mut results {
        if r.lora.is_none() {
            let (meta, sup) = crate::models::detect_lora_target(
                &[],
                &r.repo_id,
                &[],
                None,
                Vec::new(),
                Vec::new(),
            );
            r.category = ModelCategory::Lora;
            r.supported = sup;
            r.supported_categories = vec![ModelCategory::Lora];
            r.lora = Some(meta);
        }
    }

    if let Some(exact) = exact_repo {
        if let Some(pos) = results
            .iter()
            .position(|r| r.repo_id.eq_ignore_ascii_case(&exact))
        {
            if pos > 0 {
                let item = results.remove(pos);
                results.insert(0, item);
            }
        } else if let Some(mut found) = fetch_model_summary(&agent, &exact, token) {
            if found.lora.is_none() {
                let (meta, sup) = crate::models::detect_lora_target(
                    &[],
                    &found.repo_id,
                    &[],
                    None,
                    Vec::new(),
                    Vec::new(),
                );
                found.category = ModelCategory::Lora;
                found.supported = sup;
                found.supported_categories = vec![ModelCategory::Lora];
                found.lora = Some(meta);
            }
            results.insert(0, found);
        }
    }

    Ok(results)
}

#[cfg(test)]
pub fn filter_results_by_category(
    results: &[HubModelResult],
    filter: Option<ModelCategory>,
) -> Vec<HubModelResult> {
    filter_search_results(results, filter, false)
}

/// Queries Hugging Face Hub for models matching `query` (also accepting pasted HF URLs
/// and performing an exact `org/repo` lookup when detected). Blocks; call off the UI thread.
pub fn search_models(
    query: &str,
    token: Option<&str>,
    limit: usize,
) -> Result<Vec<HubModelResult>, HubError> {
    let (normalized, exact_repo) = normalize_repo_query(query);
    if normalized.len() < 2 {
        return Ok(Vec::new());
    }
    let url = build_search_url(&normalized, limit);
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(15)))
        .http_status_as_error(false)
        .build()
        .new_agent();

    let mut req = agent
        .get(&url)
        .header("User-Agent", concat!("ligma/", env!("CARGO_PKG_VERSION")));
    if let Some(tok) = token {
        req = req.header("Authorization", &format!("Bearer {tok}"));
    }

    let mut resp = req.call().map_err(|e| HubError::Network(e.to_string()))?;
    let status = resp.status().as_u16();
    if !(200..300).contains(&status) {
        return Err(HubError::Network(format!("HTTP {status}")));
    }
    let body = resp
        .body_mut()
        .read_to_string()
        .map_err(|e| HubError::Parse(e.to_string()))?;
    let mut results = parse_search_results(&body)?;

    if let Some(exact) = exact_repo {
        if let Some(pos) = results
            .iter()
            .position(|r| r.repo_id.eq_ignore_ascii_case(&exact))
        {
            if pos > 0 {
                let item = results.remove(pos);
                results.insert(0, item);
            }
        } else if let Some(found) = fetch_model_summary(&agent, &exact, token) {
            results.insert(0, found);
        }
    }

    Ok(results)
}

fn fetch_model_summary(
    agent: &ureq::Agent,
    repo_id: &str,
    token: Option<&str>,
) -> Option<HubModelResult> {
    let url = format!("{HF_API_MODELS}/{}", encode_repo_path(repo_id));
    let mut req = agent
        .get(&url)
        .header("User-Agent", concat!("ligma/", env!("CARGO_PKG_VERSION")));
    if let Some(tok) = token {
        req = req.header("Authorization", &format!("Bearer {tok}"));
    }
    let mut resp = req.call().ok()?;
    let status = resp.status().as_u16();
    if !(200..300).contains(&status) {
        return None;
    }
    let body = resp.body_mut().read_to_string().ok()?;
    let val: serde_json::Value = serde_json::from_str(&body).ok()?;
    parse_model_item(&val)
}

fn parse_next_link(link_header: &str) -> Option<String> {
    for part in link_header.split(',') {
        let mut segments = part.split(';');
        let url_part = segments.next()?.trim();
        let is_next = segments.any(|s| s.trim().eq_ignore_ascii_case("rel=\"next\""));
        if is_next
            && let Some(inner) = url_part.strip_prefix('<').and_then(|s| s.strip_suffix('>'))
            && inner.starts_with("https://huggingface.co/")
        {
            return Some(inner.to_owned());
        }
    }
    None
}

/// Fetches a repository's recursive file listing and builds its structured `RepoManifest`
/// (GGUF quants, multi-shard totals, companion `mmproj`, or Diffusers profiles).
/// Blocks; always call off the UI thread.
pub fn fetch_repo_manifest(repo_id: &str, token: Option<&str>) -> Result<RepoManifest, HubError> {
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(20)))
        .http_status_as_error(false)
        .build()
        .new_agent();

    let encoded = encode_repo_path(repo_id);
    let mut next_url = Some(format!(
        "{HF_API_MODELS}/{encoded}/tree/main?recursive=true"
    ));
    let mut all_entries: Vec<RepoFileEntry> = Vec::new();
    let mut page = 0usize;

    while let Some(url) = next_url.take() {
        page += 1;
        let mut req = agent
            .get(&url)
            .header("User-Agent", concat!("ligma/", env!("CARGO_PKG_VERSION")));
        if let Some(tok) = token {
            req = req.header("Authorization", &format!("Bearer {tok}"));
        }
        let mut resp = req.call().map_err(|e| HubError::Network(e.to_string()))?;
        let status = resp.status().as_u16();
        if status == 401 || status == 403 {
            return Err(HubError::Unauthorized(repo_id.to_owned()));
        }
        if !(200..300).contains(&status) {
            if page == 1 {
                // Fallback to `/api/models/{repo_id}?blobs=true` in case the default branch isn't `main`.
                return fetch_manifest_via_blobs(&agent, repo_id, token);
            }
            return Err(HubError::Network(format!("HTTP {status}")));
        }

        let link_next = resp
            .headers()
            .get("link")
            .and_then(|v| v.to_str().ok())
            .and_then(parse_next_link);

        let body = resp
            .body_mut()
            .read_to_string()
            .map_err(|e| HubError::Parse(e.to_string()))?;
        let entries = variants::parse_tree_response(&body).map_err(HubError::Parse)?;
        all_entries.extend(entries);

        if page < 6 {
            next_url = link_next;
        }
    }

    Ok(variants::build_repo_manifest(repo_id, &all_entries))
}

fn fetch_manifest_via_blobs(
    agent: &ureq::Agent,
    repo_id: &str,
    token: Option<&str>,
) -> Result<RepoManifest, HubError> {
    let url = format!("{HF_API_MODELS}/{}?blobs=true", encode_repo_path(repo_id));
    let mut req = agent
        .get(&url)
        .header("User-Agent", concat!("ligma/", env!("CARGO_PKG_VERSION")));
    if let Some(tok) = token {
        req = req.header("Authorization", &format!("Bearer {tok}"));
    }
    let mut resp = req.call().map_err(|e| HubError::Network(e.to_string()))?;
    let status = resp.status().as_u16();
    if status == 401 || status == 403 {
        return Err(HubError::Unauthorized(repo_id.to_owned()));
    }
    if !(200..300).contains(&status) {
        return Err(HubError::Network(format!("HTTP {status}")));
    }
    let body = resp
        .body_mut()
        .read_to_string()
        .map_err(|e| HubError::Parse(e.to_string()))?;
    let meta: serde_json::Value =
        serde_json::from_str(&body).map_err(|e| HubError::Parse(e.to_string()))?;

    let entries: Vec<RepoFileEntry> = meta
        .get("siblings")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|s| {
                    let path = s.get("rfilename").and_then(|v| v.as_str())?;
                    if crate::bundle::validate_bundle_rel_path(path).is_err() {
                        return None;
                    }
                    let size_bytes = s
                        .get("lfs")
                        .and_then(|l| l.get("size"))
                        .and_then(|v| v.as_u64())
                        .or_else(|| s.get("size").and_then(|v| v.as_u64()))
                        .unwrap_or(0);
                    Some(RepoFileEntry {
                        path: path.to_owned(),
                        size_bytes,
                    })
                })
                .collect()
        })
        .unwrap_or_default();

    Ok(variants::build_repo_manifest(repo_id, &entries))
}

/// Resolves the `HF_HOME` directory from an optional cache override.
pub fn resolve_hf_home(override_dir: Option<&Path>) -> PathBuf {
    if let Some(dir) = override_dir {
        if dir.file_name().and_then(|n| n.to_str()) == Some("hub")
            && let Some(parent) = dir.parent()
        {
            return parent.to_path_buf();
        }
        return dir.to_path_buf();
    }
    default_hf_home()
}

/// Strips ANSI escape sequences (such as tqdm's `\x1b[A` cursor moves) from CLI output.
pub fn strip_ansi_escapes(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            if chars.peek() == Some(&'[') {
                let _ = chars.next();
                for c in chars.by_ref() {
                    if ('@'..='~').contains(&c) {
                        break;
                    }
                }
            } else {
                let _ = chars.next();
            }
        } else {
            out.push(ch);
        }
    }
    out
}

/// Parses a human-readable tqdm byte quantity (e.g. `"4.21GB"`, `"512MB"`, `"14.8G"`, `"750B"`)
/// into bytes. Returns `None` for transfer rates (ending in `"/s"`) or non-byte tokens.
pub fn parse_human_bytes(token: &str) -> Option<u64> {
    let trimmed = token
        .trim()
        .trim_matches(|c| matches!(c, '[' | ']' | ',' | '(' | ')'));
    if trimmed.is_empty() || trimmed.ends_with("/s") {
        return None;
    }
    let num_end = trimmed
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .unwrap_or(trimmed.len());
    if num_end == 0 {
        return None;
    }
    let value: f64 = trimmed[..num_end].parse().ok()?;
    let unit = trimmed[num_end..].trim();
    let mult: f64 = match unit {
        "B" => 1.0,
        "k" | "K" | "kB" | "KB" => 1_000.0,
        "Ki" | "KiB" => 1_024.0,
        "M" | "MB" => 1_000_000.0,
        "Mi" | "MiB" => 1_024.0 * 1_024.0,
        "G" | "GB" => 1_000_000_000.0,
        "Gi" | "GiB" => 1_024.0 * 1_024.0 * 1_024.0,
        "T" | "TB" => 1_000_000_000_000.0,
        "Ti" | "TiB" => 1_024.0 * 1_024.0 * 1_024.0 * 1_024.0,
        _ => return None,
    };
    Some((value * mult).max(0.0).round() as u64)
}

/// Stateful parser for `hf download` stderr progress streams (covering `huggingface_hub` 2.x
/// Xet `Downloading bytes` + `Reconstructing` dual bars, standard `hf_hub_download` byte bars,
/// and `Fetching N files` file-count fallback bars).
struct CliProgressTracker {
    display: String,
    expected_total_bytes: Option<u64>,
    saw_byte_progress: bool,
    best_reconstruct_frac: f32,
    best_transfer_frac: f32,
}

impl CliProgressTracker {
    fn new(display: String, expected_total_bytes: Option<u64>) -> Self {
        Self {
            display,
            expected_total_bytes: expected_total_bytes.filter(|&b| b > 0),
            saw_byte_progress: false,
            best_reconstruct_frac: 0.0,
            best_transfer_frac: 0.0,
        }
    }

    fn feed_line(&mut self, raw_line: &str) -> Option<(String, f32)> {
        let clean = strip_ansi_escapes(raw_line);
        let trimmed = clean.trim();
        if trimmed.is_empty() {
            return None;
        }

        let is_file_count = trimmed.starts_with("Fetching ") && trimmed.contains(" files");
        let is_xet_transfer = trimmed.starts_with("Downloading bytes:");
        let is_xet_reconstruct = trimmed.starts_with("Reconstructing");

        if is_xet_transfer {
            self.saw_byte_progress = true;
            let tail = trimmed.split('|').nth(1)?.trim();
            let tokens: Vec<&str> = tail.split_whitespace().collect();
            let transferred = tokens.iter().find_map(|tok| parse_human_bytes(tok))?;
            if transferred == 0 {
                return None;
            }
            if let Some(total) = self.expected_total_bytes {
                let approx = (transferred as f32 / total as f32).clamp(0.0, 0.99);
                self.best_transfer_frac = self.best_transfer_frac.max(approx);
            }
            let frac = self.best_reconstruct_frac.max(self.best_transfer_frac);
            let bytes_lbl = tokens
                .iter()
                .find(|tok| parse_human_bytes(tok).is_some())
                .copied()
                .unwrap_or("");
            let speed_lbl = tokens
                .iter()
                .find(|tok| tok.ends_with("/s") && !tok.contains('?'))
                .copied();
            let stats = match (bytes_lbl.is_empty(), speed_lbl) {
                (false, Some(spd)) => format!("{bytes_lbl} · {spd}"),
                (false, None) => bytes_lbl.to_owned(),
                (true, Some(spd)) => spd.to_owned(),
                (true, None) => format!("{}%", (frac * 100.0).round() as u32),
            };
            return Some((format!("Downloading {} ({stats})", self.display), frac));
        }

        if let Some(frac) = parse_cli_progress_percent(trimmed) {
            if is_file_count {
                // Ignore file-count bars once byte progress exists or when we have a known-size
                // targeted download (avoids jumping to 50%/67% when tiny metadata files finish).
                if self.saw_byte_progress || self.expected_total_bytes.is_some() {
                    return None;
                }
                let pct = (frac * 100.0).round() as u32;
                return Some((format!("Downloading {} ({pct}%)", self.display), frac));
            }

            self.saw_byte_progress = true;
            self.best_reconstruct_frac = self.best_reconstruct_frac.max(frac);
            let effective_frac = if is_xet_reconstruct {
                frac.max(self.best_transfer_frac)
            } else {
                frac
            };

            let compact_tail = trimmed
                .rsplit_once('|')
                .map(|(_, rest)| rest.split_whitespace().collect::<Vec<_>>().join(" "))
                .filter(|s| !s.is_empty() && !s.starts_with("0.00B / 0.00B"));

            let detail = match compact_tail {
                Some(stats)
                    if !(is_xet_reconstruct && frac == 0.0 && self.best_transfer_frac > 0.0) =>
                {
                    format!("Downloading {} ({stats})", self.display)
                }
                _ => {
                    let pct = (effective_frac * 100.0).round() as u32;
                    format!("Downloading {} ({pct}%)", self.display)
                }
            };
            return Some((detail, effective_frac));
        }

        None
    }
}

/// Extracts a `0.0..=1.0` completion fraction from `hf` / `tqdm` progress lines (e.g. `"42%|..."`).
pub fn parse_cli_progress_percent(line: &str) -> Option<f32> {
    let pct_idx = line.find('%')?;
    let prefix = &line[..pct_idx];
    let digits: String = prefix
        .chars()
        .rev()
        .take_while(|c| c.is_ascii_digit())
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    if digits.is_empty() {
        return None;
    }
    let val: f32 = digits.parse().ok()?;
    Some((val / 100.0).clamp(0.0, 1.0))
}

/// Downloads `repo_id` (either full repo or a targeted `DownloadSelection`) into the local
/// HF cache directory, preferring `hf download` CLI if available (with `HF_TOKEN` passed via
/// env var only) and falling back to a pure-Rust HF cache downloader.
pub fn download_model_to_cache<F>(
    repo_id: &str,
    selection: &DownloadSelection,
    hf_cache_override: Option<&Path>,
    token: Option<&str>,
    cancel: &Arc<AtomicBool>,
    mut on_progress: F,
) -> Result<(), HubError>
where
    F: FnMut(String, Option<f32>) + Send + 'static,
{
    let hf_home = resolve_hf_home(hf_cache_override);
    if cancel.load(Ordering::Relaxed) {
        return Err(HubError::Cancelled);
    }
    save_pending_download_selection(&hf_home, repo_id, selection);

    let can_use_cli = match selection {
        DownloadSelection::FullRepo => true,
        DownloadSelection::Files {
            files,
            exclude_globs,
            ..
        } => {
            if !exclude_globs.is_empty() && files.len() > 16 {
                true
            } else {
                let args_bytes: usize = files.iter().map(|f| f.len() + 1).sum();
                args_bytes <= 20_000
            }
        }
    };

    let display = selection.display_title(repo_id);
    let res = if can_use_cli && let Some(hf_bin) = find_hf_cli() {
        on_progress(format!("Downloading {display} via hf CLI..."), Some(0.0));
        download_via_hf_cli(
            &hf_bin,
            repo_id,
            selection,
            &hf_home,
            token,
            cancel,
            on_progress,
        )
    } else {
        download_via_http(repo_id, selection, &hf_home, token, cancel, on_progress)
    };
    if res.is_ok() {
        clear_pending_download_selection(&hf_home, repo_id);
        if let Ok(cache_dir_name) = cache::repo_cache_dir_name(repo_id) {
            let blobs_dir = hf_home.join("hub").join(cache_dir_name).join("blobs");
            cache::prune_superseded_incomplete_blobs(&blobs_dir);
        }
    }
    res
}

fn find_hf_cli() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    let (venv_hf, bin_name) = (
        PathBuf::from(".venv").join("Scripts").join("hf.exe"),
        "hf.exe",
    );
    #[cfg(not(target_os = "windows"))]
    let (venv_hf, bin_name) = (PathBuf::from(".venv/bin/hf"), "hf");

    if venv_hf.is_file() {
        return Some(venv_hf);
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(bin_name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn download_via_hf_cli<F>(
    hf_bin: &Path,
    repo_id: &str,
    selection: &DownloadSelection,
    hf_home: &Path,
    token: Option<&str>,
    cancel: &Arc<AtomicBool>,
    mut on_progress: F,
) -> Result<(), HubError>
where
    F: FnMut(String, Option<f32>) + Send + 'static,
{
    if repo_id.trim().starts_with('-') {
        return Err(HubError::Network(format!("unsafe repo_id: {repo_id}")));
    }
    let mut cmd = Command::new(hf_bin);
    cmd.arg("download").arg(repo_id);
    match selection {
        DownloadSelection::FullRepo => {}
        DownloadSelection::Files {
            files,
            exclude_globs,
            ..
        } => {
            if !exclude_globs.is_empty() && files.len() > 16 {
                for pat in exclude_globs {
                    if pat.starts_with('-') {
                        return Err(HubError::Network(format!("unsafe exclude glob: {pat}")));
                    }
                    cmd.arg("--exclude").arg(pat);
                }
            } else {
                for f in files {
                    if f.starts_with('-') {
                        return Err(HubError::Network(format!("unsafe filename: {f}")));
                    }
                    cmd.arg(f);
                }
            }
        }
    }
    cmd.env("HF_HOME", hf_home)
        // Force huggingface_hub/tqdm byte progress bars on even when stderr is piped (non-TTY)
        // or when agent-harness auto-detection would otherwise disable them.
        .env("TQDM_POSITION", "-1")
        .env("HF_HUB_DISABLE_PROGRESS_BARS", "0")
        .env("PYTHONUNBUFFERED", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    if let Some(tok) = token {
        cmd.env("HF_TOKEN", tok);
    }

    let display = selection.display_title(repo_id);
    let expected_total_bytes = selection.total_bytes();
    let mut child = cmd.spawn()?;
    let stderr_handle = child.stderr.take().map(|mut pipe| {
        std::thread::spawn(move || {
            let mut tracker = CliProgressTracker::new(display, expected_total_bytes);
            let mut last_line = String::new();
            let mut saw_auth_err = false;
            let mut pending = String::new();
            let mut last_live_probe = String::new();
            let mut last_emit_at: Option<Instant> = None;
            let mut last_emit_pct: Option<u32> = None;
            let mut buf = [0u8; 4096];

            let mut handle_line = |line: &str, record_last: bool| {
                let clean = strip_ansi_escapes(line);
                let trimmed = clean.trim();
                if trimmed.is_empty() {
                    return;
                }
                if trimmed.contains("401") || trimmed.contains("403") || trimmed.contains("Gated") {
                    saw_auth_err = true;
                }
                if let Some((msg, frac)) = tracker.feed_line(trimmed) {
                    let pct = (frac * 100.0).round() as u32;
                    let should_emit = last_emit_pct != Some(pct)
                        || last_emit_at.is_none_or(|t| t.elapsed() >= Duration::from_millis(120));
                    if should_emit {
                        last_emit_pct = Some(pct);
                        last_emit_at = Some(Instant::now());
                        on_progress(msg, Some(frac));
                    }
                }
                if record_last {
                    last_line = trimmed.to_owned();
                }
            };

            loop {
                match pipe.read(&mut buf) {
                    Ok(0) => {
                        if !pending.is_empty() {
                            handle_line(&pending, true);
                        }
                        break;
                    }
                    Ok(n) => {
                        let chunk = String::from_utf8_lossy(&buf[..n]);
                        pending.push_str(&chunk);
                        while let Some(pos) = pending.find(['\r', '\n']) {
                            let line: String = pending.drain(..pos).collect();
                            pending.drain(..1);
                            if !line.is_empty() {
                                handle_line(&line, true);
                            }
                        }
                        // tqdm writes `\r<bar>` without a trailing `\r`/`\n` until the next tick;
                        // parse the live buffered fragment immediately so progress never lags.
                        if pending.contains('|') && pending != last_live_probe {
                            last_live_probe.clone_from(&pending);
                            handle_line(&pending, false);
                        }
                        if pending.len() > 8192 {
                            pending.clear();
                        }
                    }
                    Err(_) => break,
                }
            }
            (last_line, saw_auth_err)
        })
    });

    loop {
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(HubError::Cancelled);
        }
        if let Some(status) = child.try_wait()? {
            let (last_line, saw_auth_err) = stderr_handle
                .and_then(|h| h.join().ok())
                .unwrap_or_default();
            if status.success() {
                return Ok(());
            }
            if saw_auth_err {
                return Err(HubError::Unauthorized(repo_id.to_owned()));
            }
            let summary = if last_line.is_empty() {
                "hf download failed".to_owned()
            } else {
                last_line
            };
            return Err(HubError::Network(summary));
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

fn download_via_http<F>(
    repo_id: &str,
    selection: &DownloadSelection,
    hf_home: &Path,
    token: Option<&str>,
    cancel: &Arc<AtomicBool>,
    mut on_progress: F,
) -> Result<(), HubError>
where
    F: FnMut(String, Option<f32>),
{
    let agent = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(15)))
        .timeout_recv_response(Some(Duration::from_secs(30)))
        .timeout_recv_body(None)
        .http_status_as_error(false)
        .build()
        .new_agent();

    let display = selection.display_title(repo_id);
    on_progress(format!("Fetching manifest for {display}..."), Some(0.0));
    let meta_url = format!("{HF_API_MODELS}/{}?blobs=true", encode_repo_path(repo_id));
    let mut req = agent
        .get(&meta_url)
        .header("User-Agent", concat!("ligma/", env!("CARGO_PKG_VERSION")));
    if let Some(tok) = token {
        req = req.header("Authorization", &format!("Bearer {tok}"));
    }
    let mut resp = req.call().map_err(|e| HubError::Network(e.to_string()))?;
    let status = resp.status().as_u16();
    if status == 401 || status == 403 {
        return Err(HubError::Unauthorized(repo_id.to_owned()));
    }
    if !(200..300).contains(&status) {
        return Err(HubError::Network(format!("HTTP {status}")));
    }

    let meta_body = resp
        .body_mut()
        .read_to_string()
        .map_err(|e| HubError::Parse(e.to_string()))?;
    let meta: serde_json::Value =
        serde_json::from_str(&meta_body).map_err(|e| HubError::Parse(e.to_string()))?;
    let sha = meta
        .get("sha")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("main");

    let all_siblings: Vec<(String, u64)> = meta
        .get("siblings")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|entry| {
                    let name = entry.get("rfilename").and_then(|v| v.as_str())?;
                    if crate::bundle::validate_bundle_rel_path(name).is_err() {
                        return None;
                    }
                    let size = entry
                        .get("lfs")
                        .and_then(|l| l.get("size"))
                        .and_then(|v| v.as_u64())
                        .or_else(|| entry.get("size").and_then(|v| v.as_u64()))
                        .unwrap_or(0);
                    Some((name.to_owned(), size))
                })
                .collect()
        })
        .unwrap_or_default();

    let siblings: Vec<(String, u64)> = match selection {
        DownloadSelection::FullRepo => all_siblings,
        DownloadSelection::Files { files, .. } => {
            let wanted: HashSet<&str> = files.iter().map(String::as_str).collect();
            let mut filtered: Vec<(String, u64)> = all_siblings
                .into_iter()
                .filter(|(name, _)| wanted.contains(name.as_str()))
                .collect();
            if filtered.is_empty() {
                filtered = files
                    .iter()
                    .filter(|name| crate::bundle::validate_bundle_rel_path(name).is_ok())
                    .map(|name| (name.clone(), 0))
                    .collect();
            }
            filtered
        }
    };

    let cache_dir_name = cache::repo_cache_dir_name(repo_id).map_err(HubError::Network)?;
    if sha.is_empty()
        || sha.contains('/')
        || sha.contains('\\')
        || sha.contains("..")
        || sha.contains('\0')
    {
        return Err(HubError::Network(format!(
            "invalid repository revision SHA: {sha}"
        )));
    }
    let repo_cache = hf_home.join("hub").join(cache_dir_name);
    let snap_dir = repo_cache.join("snapshots").join(sha);
    let refs_dir = repo_cache.join("refs");
    fs::create_dir_all(&snap_dir)?;
    fs::create_dir_all(&refs_dir)?;

    let total_expected_bytes: u64 = siblings
        .iter()
        .map(|(_, s)| *s)
        .sum::<u64>()
        .max(selection.total_bytes().unwrap_or(0));
    let mut completed_bytes: u64 = 0;

    let total = siblings.len().max(1);
    for (idx, (filename, manifest_size)) in siblings.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(HubError::Cancelled);
        }

        let safe_rel = crate::bundle::validate_bundle_rel_path(filename)
            .map_err(|e| HubError::Network(e.to_string()))?;
        let target = snap_dir.join(&safe_rel);
        // Fast-resume: skip already-downloaded files whose on-disk size matches manifest size.
        if *manifest_size > 0
            && let Ok(existing) = fs::metadata(&target)
            && existing.is_file()
            && existing.len() == *manifest_size
        {
            completed_bytes = completed_bytes.saturating_add(*manifest_size);
            continue;
        }

        let base_frac = if total_expected_bytes > 0 {
            (completed_bytes as f32 / total_expected_bytes as f32).clamp(0.0, 1.0)
        } else {
            idx as f32 / total as f32
        };
        on_progress(
            format!("Downloading {display} ({}/{total}): {filename}", idx + 1),
            Some(base_frac),
        );

        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        let encoded_file = filename
            .split('/')
            .map(encode_query_component)
            .collect::<Vec<_>>()
            .join("/");
        let file_url = format!(
            "https://huggingface.co/{}/resolve/{}/{}",
            encode_repo_path(repo_id),
            encode_query_component(sha),
            encoded_file
        );
        let mut freq = agent
            .get(&file_url)
            .header("User-Agent", concat!("ligma/", env!("CARGO_PKG_VERSION")));
        if let Some(tok) = token {
            freq = freq.header("Authorization", &format!("Bearer {tok}"));
        }
        let mut fresp = freq.call().map_err(|e| HubError::Network(e.to_string()))?;
        let fstatus = fresp.status().as_u16();
        if fstatus == 401 || fstatus == 403 {
            return Err(HubError::Unauthorized(repo_id.to_owned()));
        }
        if !(200..300).contains(&fstatus) {
            return Err(HubError::Network(format!(
                "HTTP {fstatus} downloading {filename}"
            )));
        }

        let content_len = fresp
            .headers()
            .get("content-length")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<u64>().ok())
            .filter(|&n| n > 0);

        let mut part_name = target
            .file_name()
            .map(|n| n.to_os_string())
            .unwrap_or_else(|| std::ffi::OsString::from("download"));
        part_name.push(".part");
        let tmp = target.with_file_name(part_name);
        let mut out = fs::File::create(&tmp)?;
        let mut reader = fresp.body_mut().as_reader();
        let mut buf = [0u8; 64 * 1024];
        let mut written = 0u64;
        let mut last_report = Instant::now();

        let transfer_res: Result<(), HubError> = (|| {
            loop {
                if cancel.load(Ordering::Relaxed) {
                    return Err(HubError::Cancelled);
                }
                let n = reader.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                out.write_all(&buf[..n])?;
                written = written.saturating_add(n as u64);

                if last_report.elapsed() >= Duration::from_millis(120) {
                    last_report = Instant::now();
                    let overall = if total_expected_bytes > 0 {
                        (completed_bytes.saturating_add(written) as f32
                            / total_expected_bytes as f32)
                            .clamp(0.0, 1.0)
                    } else {
                        let file_frac = content_len
                            .map(|len| (written as f32 / len as f32).clamp(0.0, 1.0))
                            .unwrap_or(0.5);
                        ((idx as f32 + file_frac) / total as f32).clamp(0.0, 1.0)
                    };
                    let pct = (overall * 100.0).round() as u32;
                    let msg = if total_expected_bytes > 0 {
                        format!(
                            "Downloading {display} ({} / {}, {pct}%)",
                            cache::format_bytes(completed_bytes.saturating_add(written)),
                            cache::format_bytes(total_expected_bytes)
                        )
                    } else {
                        format!(
                            "Downloading {display} ({}/{total}, {pct}%): {filename}",
                            idx + 1
                        )
                    };
                    on_progress(msg, Some(overall));
                }
            }
            out.flush()?;
            Ok(())
        })();
        drop(out);
        if let Err(err) = transfer_res {
            let _ = fs::remove_file(&tmp);
            return Err(err);
        }
        if let Some(expected_len) = content_len
            && written != expected_len
        {
            let _ = fs::remove_file(&tmp);
            return Err(HubError::Network(format!(
                "Truncated download for {filename}: received {written}/{expected_len} bytes"
            )));
        }
        fs::rename(&tmp, &target)?;
        completed_bytes = completed_bytes.saturating_add(written);
    }

    fs::write(refs_dir.join("main"), sha)?;
    on_progress(format!("Downloaded {display} (100%)"), Some(1.0));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn query_encoding_and_search_url() {
        assert_eq!(
            encode_query_component("FLUX.2 klein/9b"),
            "FLUX.2%20klein%2F9b"
        );
        let url = build_search_url("Wan 2.2", 20);
        assert_eq!(
            url,
            "https://huggingface.co/api/models?search=Wan%202.2&limit=20&sort=downloads&direction=-1"
        );
    }

    #[test]
    fn parse_search_results_maps_categories_support_and_gated_variants() {
        let payload = r#"[
            {"id":"black-forest-labs/FLUX.2-klein-9b-kv","pipeline_tag":"text-to-image","downloads":50000,"likes":1200,"gated":"manual"},
            {"id":"Wan-AI/Wan2.2-TI2V-5B-Diffusers","pipeline_tag":"image-to-video","downloads":30000,"likes":800,"gated":false},
            {"id":"Qwen/Qwen3-8B-GGUF","pipeline_tag":"text-generation","tags":["gguf"],"downloads":90000,"likes":2100,"gated":false},
            {"id":"unsloth/Qwen-Image-Edit-2511-GGUF","pipeline_tag":null,"downloads":12000,"likes":400,"gated":false},
            {"id":"studio/CustomAnimeV5","pipeline_tag":"text-to-image","tags":["diffusers:StableDiffusionXLPipeline"],"downloads":15000,"likes":300,"gated":false},
            {"id":"fal/AuraFlow-v0.3","pipeline_tag":"text-to-image","tags":["diffusers:AuraFlowPipeline"],"downloads":20000,"likes":500,"gated":false},
            {"id":"openai/whisper-large-v3","pipeline_tag":"automatic-speech-recognition","downloads":100000,"likes":3000,"gated":false},
            {"id":"MiniMaxAI/MiniMax-H3","pipeline_tag":"text-to-video","downloads":80000,"likes":2200,"gated":false}
        ]"#;
        let parsed = parse_search_results(payload).unwrap();
        assert_eq!(parsed.len(), 8);
        assert_eq!(parsed[0].category, ModelCategory::ImageGeneration);
        assert!(parsed[0].gated);
        assert!(parsed[0].supported);
        assert_eq!(parsed[1].category, ModelCategory::VideoGeneration);
        assert!(!parsed[1].gated);
        assert!(parsed[1].supported);
        assert_eq!(parsed[2].category, ModelCategory::LocalInference);
        assert!(parsed[2].supported);
        assert_eq!(parsed[3].category, ModelCategory::ImageGeneration);
        assert!(parsed[3].supported);
        // Custom-named SDXL fine-tune with diffusers pipeline tag is recognized as supported!
        assert_eq!(parsed[4].category, ModelCategory::ImageGeneration);
        assert!(parsed[4].supported);
        // AuraFlow & Whisper are marked unsupported.
        assert!(!parsed[5].supported);
        assert!(!parsed[6].supported);
        // MiniMax-H3 is supported for BOTH VideoGeneration and AudioGeneration!
        assert!(parsed[7].supported);
        assert!(parsed[7].supports_category(ModelCategory::VideoGeneration));
        assert!(parsed[7].supports_category(ModelCategory::AudioGeneration));

        let supported_only = filter_search_results(&parsed, None, true);
        assert_eq!(supported_only.len(), 6);
        let all_results = filter_search_results(&parsed, None, false);
        assert_eq!(all_results.len(), 8);
        let image_supported =
            filter_search_results(&parsed, Some(ModelCategory::ImageGeneration), true);
        assert_eq!(image_supported.len(), 3);
        let video_only = filter_results_by_category(&parsed, Some(ModelCategory::VideoGeneration));
        assert_eq!(video_only.len(), 2);
        let audio_only = filter_search_results(&parsed, Some(ModelCategory::AudioGeneration), true);
        assert_eq!(audio_only.len(), 1);
        assert_eq!(audio_only[0].repo_id, "MiniMaxAI/MiniMax-H3");
    }

    #[test]
    fn parse_cli_progress_percent_extracts_fraction() {
        assert_eq!(
            parse_cli_progress_percent("Fetching 8 files:  42%|████"),
            Some(0.42)
        );
        assert_eq!(
            parse_cli_progress_percent("100%|████████| 1.2G/1.2G"),
            Some(1.0)
        );
        assert_eq!(parse_cli_progress_percent("no percent here"), None);
    }

    #[test]
    fn cli_progress_tracker_handles_xet_dual_bars_ansi_and_ignores_file_count_jumps() {
        assert_eq!(
            strip_ansi_escapes("\x1b[AReconstructing:  12%|█▏  | 4.21GB / 35.2GB"),
            "Reconstructing:  12%|█▏  | 4.21GB / 35.2GB"
        );
        assert_eq!(parse_human_bytes("4.21GB"), Some(4_210_000_000));
        assert_eq!(parse_human_bytes("512MB"), Some(512_000_000));
        assert_eq!(parse_human_bytes("125MB/s"), None);

        let mut tracker = CliProgressTracker::new(
            "Huihui-Qwen4-35B-A3B-abliterated-GGUF · UD-Q4_K_M".to_owned(),
            Some(35_200_000_000),
        );

        // File-count bar (50% after 2 KB config.json finishes) must NOT jump the bar prematurely!
        assert_eq!(
            tracker.feed_line("Fetching 2 files:  50%|█████     | 1/2 [00:00<00:00, 39.35it/s]"),
            None
        );

        // Xet `Downloading bytes` transfer bar (no `%`) estimates live progress & shows bytes + speed.
        let (msg1, frac1) = tracker
            .feed_line("\x1b[ADownloading bytes: ██████▌   | 5.10GB   125MB/s")
            .unwrap();
        assert!(msg1.contains("5.10GB"));
        assert!(msg1.contains("125MB/s"));
        assert!((frac1 - (5.10 / 35.2)).abs() < 0.01);

        // Initial `Reconstructing: 0%` must NOT regress the bar back to 0% behind transfer progress.
        let (_, frac2) = tracker
            .feed_line("Reconstructing:   0%|          | 0.00B / 35.2GB")
            .unwrap();
        assert!((frac2 - frac1).abs() < 0.001);

        // Once `Reconstructing` advances past transfer estimate, its exact % & stats take over.
        let (msg3, frac3) = tracker
            .feed_line("Reconstructing:  42%|████▏     | 14.8GB / 35.2GB   132MB/s")
            .unwrap();
        assert!(msg3.contains("14.8GB / 35.2GB"));
        assert_eq!(frac3, 0.42);
    }

    #[test]
    fn download_state_cancellation_flag_works() {
        let cancel = Arc::new(AtomicBool::new(false));
        let state = DownloadState::Downloading {
            repo_id: "Qwen/Qwen3-8B-GGUF".to_owned(),
            variant_label: Some("Q4_K_M".to_owned()),
            detail: "Downloading...".to_owned(),
            progress: Some(0.42),
            cancel: cancel.clone(),
        };
        assert!(state.is_downloading());
        assert_eq!(state.active_repo(), Some("Qwen/Qwen3-8B-GGUF"));
        assert_eq!(state.active_variant(), Some("Q4_K_M"));
        state.cancel_active();
        assert!(cancel.load(Ordering::Relaxed));
    }

    #[test]
    fn normalize_repo_query_handles_urls_and_exact_repo_ids() {
        assert_eq!(
            normalize_repo_query(
                "https://huggingface.co/huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF/tree/main"
            ),
            (
                "huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF".to_owned(),
                Some("huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF".to_owned())
            )
        );
        assert_eq!(
            normalize_repo_query("Qwen/Qwen3-8B-GGUF"),
            (
                "Qwen/Qwen3-8B-GGUF".to_owned(),
                Some("Qwen/Qwen3-8B-GGUF".to_owned())
            )
        );
        assert_eq!(
            normalize_repo_query("flux klein"),
            ("flux klein".to_owned(), None)
        );
    }

    #[test]
    fn parse_search_results_classifies_supported_and_unsupported_loras() {
        let payload = r#"[
            {
                "id": "studio/FLUX.2-klein-9B-anime-lora",
                "pipeline_tag": "text-to-image",
                "tags": ["diffusers", "lora", "base_model:adapter:black-forest-labs/FLUX.2-klein-9B"],
                "cardData": {"base_model": "black-forest-labs/FLUX.2-klein-9B", "instance_prompt": "anime ink style"},
                "downloads": 4200,
                "likes": 180,
                "gated": false
            },
            {
                "id": "community/auraflow-sketch-lora",
                "pipeline_tag": "text-to-image",
                "tags": ["lora", "base_model:fal/AuraFlow-v0.3"],
                "downloads": 900,
                "likes": 45,
                "gated": false
            }
        ]"#;
        let parsed = parse_search_results(payload).unwrap();
        assert_eq!(parsed.len(), 2);

        // Supported FLUX.2-klein 9B LoRA — NOT misclassified as ImageGeneration base model!
        assert_eq!(parsed[0].category, ModelCategory::Lora);
        assert!(parsed[0].supported);
        let lora0 = parsed[0].lora.as_ref().unwrap();
        assert_eq!(lora0.target_adapter, Some(ModelAdapter::Flux2KleinKv));
        assert_eq!(lora0.target_variant.as_deref(), Some("klein-9b"));
        assert_eq!(lora0.trigger_words, vec!["anime ink style".to_owned()]);

        // Unsupported AuraFlow LoRA
        assert_eq!(parsed[1].category, ModelCategory::Lora);
        assert!(!parsed[1].supported);
        assert_eq!(parsed[1].lora.as_ref().unwrap().target_adapter, None);

        let sup_only = filter_lora_results(&parsed, None, true);
        assert_eq!(sup_only.len(), 1);
        assert_eq!(sup_only[0].repo_id, "studio/FLUX.2-klein-9B-anime-lora");
        let klein_only = filter_lora_results(&parsed, Some(ModelAdapter::Flux2KleinKv), true);
        assert_eq!(klein_only.len(), 1);
        let sdxl_only = filter_lora_results(&parsed, Some(ModelAdapter::Sdxl), true);
        assert!(sdxl_only.is_empty());
    }
}
