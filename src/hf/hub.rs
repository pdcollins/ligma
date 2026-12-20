//! Hugging Face Hub model search (autocomplete) and cancellable background downloads
//! into the local HF cache directory. Always call network/disk functions off the UI thread.

use std::fmt;
use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::hf::auth::default_hf_home;
use crate::hf::cache::{self, ModelCategory};

const HF_API_MODELS: &str = "https://huggingface.co/api/models";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HubModelResult {
    pub repo_id: String,
    pub pipeline_tag: Option<String>,
    pub category: ModelCategory,
    pub downloads: u64,
    pub likes: u64,
    pub gated: bool,
    /// True when ligma recognizes a compatible diffusion/audio adapter or GGUF LLM support.
    pub supported: bool,
    /// All categories this model can serve (e.g. `[VideoGeneration, AudioGeneration]` for MiniMax-H3 & LTX-2).
    pub supported_categories: Vec<ModelCategory>,
}

impl HubModelResult {
    pub fn supports_category(&self, cat: ModelCategory) -> bool {
        if !self.supported_categories.is_empty() {
            return self.supported_categories.contains(&cat);
        }
        self.category == cat
    }
}

#[derive(Clone, Debug)]
pub enum DownloadState {
    Idle,
    Downloading {
        repo_id: String,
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

/// Evaluates whether a Hugging Face Hub search result is compatible with ligma's supported
/// diffusion/audio adapters or `llama-server` GGUF inference, returning
/// `(primary_category, supported, supported_categories)`.
pub fn classify_hub_model(
    repo_id: &str,
    pipeline_tag: Option<&str>,
    library_name: Option<&str>,
    tags: &[String],
) -> (ModelCategory, bool, Vec<ModelCategory>) {
    let base_cat = classify_pipeline_tag(pipeline_tag, repo_id);

    // 1. Authoritative Diffusers pipeline tag (`diffusers:StableDiffusionXLPipeline`, etc.).
    let mut saw_diffusers_pipeline_tag = false;
    for tag in tags {
        let lower_tag = tag.to_ascii_lowercase();
        if let Some(cls) = lower_tag.strip_prefix("diffusers:") {
            saw_diffusers_pipeline_tag = true;
            if let Some((cat, adapter)) = cache::adapter_from_pipeline_class(cls) {
                return (cat, true, adapter.supported_categories(repo_id));
            }
        }
    }

    // 2. Known supported image / video / audio model family by repo ID (covers GGUF diffusion,
    //    V2A Foley repos, ModularPipeline repos like MiniMax-H3, custom pipeline subclasses,
    //    and Transformers audio like MusicGen/Bark).
    if let Some((cat, adapter)) = cache::detect_supported_repo_id(repo_id) {
        return (cat, true, adapter.supported_categories(repo_id));
    }
    if saw_diffusers_pipeline_tag {
        // Explicit Diffusers pipeline class tag that doesn't match any supported adapter.
        return (base_cat, false, vec![base_cat]);
    }

    // 3. Local GGUF LLMs / Vision LLMs runnable via `llama-server`.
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
            );
        }
    }

    (base_cat, false, vec![base_cat])
}

/// Pure JSON parser for `GET /api/models` search results.
pub fn parse_search_results(body: &str) -> Result<Vec<HubModelResult>, HubError> {
    let items: Vec<serde_json::Value> =
        serde_json::from_str(body).map_err(|e| HubError::Parse(e.to_string()))?;

    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Some(repo_id) = item
            .get("id")
            .or_else(|| item.get("modelId"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };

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
        let downloads = item.get("downloads").and_then(|v| v.as_u64()).unwrap_or(0);
        let likes = item.get("likes").and_then(|v| v.as_u64()).unwrap_or(0);
        let gated = match item.get("gated") {
            Some(serde_json::Value::Bool(b)) => *b,
            Some(serde_json::Value::String(s)) => !s.is_empty() && s != "false",
            _ => false,
        };
        let (category, supported, supported_categories) =
            classify_hub_model(repo_id, pipeline_tag.as_deref(), library_name, &tags);

        out.push(HubModelResult {
            repo_id: repo_id.to_owned(),
            pipeline_tag,
            category,
            downloads,
            likes,
            gated,
            supported,
            supported_categories,
        });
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

#[cfg(test)]
pub fn filter_results_by_category(
    results: &[HubModelResult],
    filter: Option<ModelCategory>,
) -> Vec<HubModelResult> {
    filter_search_results(results, filter, false)
}

/// Queries Hugging Face Hub for models matching `query`. Blocks; call off the UI thread.
pub fn search_models(
    query: &str,
    token: Option<&str>,
    limit: usize,
) -> Result<Vec<HubModelResult>, HubError> {
    let trimmed = query.trim();
    if trimmed.len() < 2 {
        return Ok(Vec::new());
    }
    let url = build_search_url(trimmed, limit);
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(15)))
        .http_status_as_error(false)
        .build()
        .new_agent();

    let mut req = agent.get(&url).header("User-Agent", "ligma/0.1");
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
    parse_search_results(&body)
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

/// Downloads `repo_id` into the local HF cache directory, preferring `hf download` CLI if available
/// (with `HF_TOKEN` passed via env var only) and falling back to a pure-Rust HF cache downloader.
pub fn download_model_to_cache<F>(
    repo_id: &str,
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

    let res = if let Some(hf_bin) = find_hf_cli() {
        on_progress(format!("Downloading {repo_id} via hf CLI..."), Some(0.0));
        download_via_hf_cli(&hf_bin, repo_id, &hf_home, token, cancel, on_progress)
    } else {
        download_via_http(repo_id, &hf_home, token, cancel, on_progress)
    };
    if res.is_ok() {
        let cache_dir_name = format!("models--{}", repo_id.replace('/', "--"));
        let blobs_dir = hf_home.join("hub").join(cache_dir_name).join("blobs");
        cache::prune_superseded_incomplete_blobs(&blobs_dir);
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
    hf_home: &Path,
    token: Option<&str>,
    cancel: &Arc<AtomicBool>,
    mut on_progress: F,
) -> Result<(), HubError>
where
    F: FnMut(String, Option<f32>) + Send + 'static,
{
    let mut cmd = Command::new(hf_bin);
    cmd.arg("download")
        .arg(repo_id)
        .env("HF_HOME", hf_home)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    if let Some(tok) = token {
        cmd.env("HF_TOKEN", tok);
    }

    let mut child = cmd.spawn()?;
    let stderr_handle = child.stderr.take().map(|pipe| {
        let repo = repo_id.to_owned();
        std::thread::spawn(move || {
            let mut reader = BufReader::new(pipe);
            let mut last_line = String::new();
            let mut saw_auth_err = false;
            let mut raw = Vec::new();
            loop {
                raw.clear();
                match reader.read_until(b'\r', &mut raw) {
                    Ok(0) => break,
                    Ok(_) => {
                        let text = String::from_utf8_lossy(&raw);
                        for segment in text.split('\n') {
                            let trimmed = segment.trim();
                            if trimmed.is_empty() {
                                continue;
                            }
                            if trimmed.contains("401")
                                || trimmed.contains("403")
                                || trimmed.contains("Gated")
                            {
                                saw_auth_err = true;
                            }
                            if let Some(frac) = parse_cli_progress_percent(trimmed) {
                                let pct = (frac * 100.0).round() as u32;
                                on_progress(format!("Downloading {repo} ({pct}%)"), Some(frac));
                            }
                            last_line = trimmed.to_owned();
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
        .timeout_recv_body(Some(Duration::from_secs(120)))
        .http_status_as_error(false)
        .build()
        .new_agent();

    on_progress(format!("Fetching manifest for {repo_id}..."), Some(0.0));
    let meta_url = format!("{HF_API_MODELS}/{repo_id}");
    let mut req = agent.get(&meta_url).header("User-Agent", "ligma/0.1");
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

    let siblings: Vec<String> = meta
        .get("siblings")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|entry| entry.get("rfilename").and_then(|v| v.as_str()))
                .filter(|name| crate::bundle::validate_bundle_rel_path(name).is_ok())
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();

    let cache_dir_name = format!("models--{}", repo_id.replace('/', "--"));
    let repo_cache = hf_home.join("hub").join(cache_dir_name);
    let snap_dir = repo_cache.join("snapshots").join(sha);
    let refs_dir = repo_cache.join("refs");
    fs::create_dir_all(&snap_dir)?;
    fs::create_dir_all(&refs_dir)?;

    let total = siblings.len().max(1);
    for (idx, filename) in siblings.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(HubError::Cancelled);
        }
        let base_frac = idx as f32 / total as f32;
        on_progress(
            format!("Downloading {repo_id} ({}/{total}): {filename}", idx + 1),
            Some(base_frac),
        );

        let safe_rel = crate::bundle::validate_bundle_rel_path(filename)
            .map_err(|e| HubError::Network(e.to_string()))?;
        let target = snap_dir.join(&safe_rel);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        let encoded_file = filename
            .split('/')
            .map(encode_query_component)
            .collect::<Vec<_>>()
            .join("/");
        let file_url = format!("https://huggingface.co/{repo_id}/resolve/{sha}/{encoded_file}");
        let mut freq = agent.get(&file_url).header("User-Agent", "ligma/0.1");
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

        loop {
            if cancel.load(Ordering::Relaxed) {
                drop(out);
                let _ = fs::remove_file(&tmp);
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
                let file_frac = content_len
                    .map(|len| (written as f32 / len as f32).clamp(0.0, 1.0))
                    .unwrap_or(0.5);
                let overall = ((idx as f32 + file_frac) / total as f32).clamp(0.0, 1.0);
                let pct = (overall * 100.0).round() as u32;
                on_progress(
                    format!(
                        "Downloading {repo_id} ({}/{total}, {pct}%): {filename}",
                        idx + 1
                    ),
                    Some(overall),
                );
            }
        }
        out.flush()?;
        drop(out);
        if let Some(expected_len) = content_len
            && written != expected_len
        {
            let _ = fs::remove_file(&tmp);
            return Err(HubError::Network(format!(
                "Truncated download for {filename}: received {written}/{expected_len} bytes"
            )));
        }
        fs::rename(&tmp, &target)?;
    }

    fs::write(refs_dir.join("main"), sha)?;
    on_progress(format!("Downloaded {repo_id} (100%)"), Some(1.0));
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
    fn download_state_cancellation_flag_works() {
        let cancel = Arc::new(AtomicBool::new(false));
        let state = DownloadState::Downloading {
            repo_id: "Qwen/Qwen3-8B-GGUF".to_owned(),
            detail: "Downloading...".to_owned(),
            progress: Some(0.42),
            cancel: cancel.clone(),
        };
        assert!(state.is_downloading());
        assert_eq!(state.active_repo(), Some("Qwen/Qwen3-8B-GGUF"));
        state.cancel_active();
        assert!(cancel.load(Ordering::Relaxed));
    }
}
