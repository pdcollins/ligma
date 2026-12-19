//! Hugging Face Hub model search (autocomplete) and cancellable background downloads
//! into the local HF cache directory. Always call network/disk functions off the UI thread.

use std::fmt;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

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
}

#[derive(Clone, Debug)]
pub enum DownloadState {
    Idle,
    Downloading {
        repo_id: String,
        detail: String,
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

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DownloadEvent {
    Progress { repo_id: String, detail: String },
    Done { repo_id: String },
    Cancelled { repo_id: String },
    Error { repo_id: String, message: String },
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
        let downloads = item.get("downloads").and_then(|v| v.as_u64()).unwrap_or(0);
        let likes = item.get("likes").and_then(|v| v.as_u64()).unwrap_or(0);
        let gated = match item.get("gated") {
            Some(serde_json::Value::Bool(b)) => *b,
            Some(serde_json::Value::String(s)) => !s.is_empty() && s != "false",
            _ => false,
        };
        let category = classify_pipeline_tag(pipeline_tag.as_deref(), repo_id);

        out.push(HubModelResult {
            repo_id: repo_id.to_owned(),
            pipeline_tag,
            category,
            downloads,
            likes,
            gated,
        });
    }
    Ok(out)
}

pub fn filter_results_by_category(
    results: &[HubModelResult],
    filter: Option<ModelCategory>,
) -> Vec<HubModelResult> {
    match filter {
        None => results.to_vec(),
        Some(cat) => results
            .iter()
            .filter(|r| r.category == cat)
            .cloned()
            .collect(),
    }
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
    F: FnMut(String),
{
    let hf_home = resolve_hf_home(hf_cache_override);
    if cancel.load(Ordering::Relaxed) {
        return Err(HubError::Cancelled);
    }

    if let Some(hf_bin) = find_hf_cli() {
        on_progress(format!("Downloading {repo_id} via hf CLI..."));
        return download_via_hf_cli(&hf_bin, repo_id, &hf_home, token, cancel);
    }

    download_via_http(repo_id, &hf_home, token, cancel, on_progress)
}

fn find_hf_cli() -> Option<PathBuf> {
    let venv_hf = PathBuf::from(".venv/bin/hf");
    if venv_hf.is_file() {
        return Some(venv_hf);
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join("hf");
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn download_via_hf_cli(
    hf_bin: &Path,
    repo_id: &str,
    hf_home: &Path,
    token: Option<&str>,
    cancel: &Arc<AtomicBool>,
) -> Result<(), HubError> {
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
    loop {
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(HubError::Cancelled);
        }
        if let Some(status) = child.try_wait()? {
            if status.success() {
                return Ok(());
            }
            let mut stderr_msg = String::new();
            if let Some(mut err_pipe) = child.stderr.take() {
                let _ = err_pipe.read_to_string(&mut stderr_msg);
            }
            if stderr_msg.contains("401")
                || stderr_msg.contains("403")
                || stderr_msg.contains("Gated")
            {
                return Err(HubError::Unauthorized(repo_id.to_owned()));
            }
            let summary = stderr_msg
                .lines()
                .last()
                .unwrap_or("hf download failed")
                .trim()
                .to_owned();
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
    F: FnMut(String),
{
    let agent = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(15)))
        .http_status_as_error(false)
        .build()
        .new_agent();

    on_progress(format!("Fetching manifest for {repo_id}..."));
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
                .filter(|name| !name.contains("..") && !name.starts_with('/'))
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

    let total = siblings.len();
    for (idx, filename) in siblings.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(HubError::Cancelled);
        }
        on_progress(format!(
            "Downloading {repo_id} ({}/{total}): {filename}",
            idx + 1
        ));

        let target = snap_dir.join(filename);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        let file_url = format!("https://huggingface.co/{repo_id}/resolve/{sha}/{filename}");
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

        let tmp = target.with_extension("part");
        let mut out = fs::File::create(&tmp)?;
        let mut reader = fresp.body_mut().as_reader();
        let mut buf = [0u8; 64 * 1024];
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
        }
        out.flush()?;
        drop(out);
        fs::rename(&tmp, &target)?;
    }

    fs::write(refs_dir.join("main"), sha)?;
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
    fn parse_search_results_maps_categories_and_gated_variants() {
        let payload = r#"[
            {"id":"black-forest-labs/FLUX.2-klein-9b-kv","pipeline_tag":"text-to-image","downloads":50000,"likes":1200,"gated":"manual"},
            {"id":"Wan-AI/Wan2.2-TI2V-5B-Diffusers","pipeline_tag":"image-to-video","downloads":30000,"likes":800,"gated":false},
            {"id":"Qwen/Qwen3-8B-GGUF","pipeline_tag":"text-generation","downloads":90000,"likes":2100,"gated":false},
            {"id":"unsloth/Qwen-Image-Edit-2511-GGUF","pipeline_tag":null,"downloads":12000,"likes":400,"gated":false}
        ]"#;
        let parsed = parse_search_results(payload).unwrap();
        assert_eq!(parsed.len(), 4);
        assert_eq!(parsed[0].category, ModelCategory::ImageGeneration);
        assert!(parsed[0].gated);
        assert_eq!(parsed[1].category, ModelCategory::VideoGeneration);
        assert!(!parsed[1].gated);
        assert_eq!(parsed[2].category, ModelCategory::LocalInference);
        assert_eq!(parsed[3].category, ModelCategory::ImageGeneration);

        let image_only = filter_results_by_category(&parsed, Some(ModelCategory::ImageGeneration));
        assert_eq!(image_only.len(), 2);
        let video_only = filter_results_by_category(&parsed, Some(ModelCategory::VideoGeneration));
        assert_eq!(video_only.len(), 1);
    }

    #[test]
    fn download_state_cancellation_flag_works() {
        let cancel = Arc::new(AtomicBool::new(false));
        let state = DownloadState::Downloading {
            repo_id: "Qwen/Qwen3-8B-GGUF".to_owned(),
            detail: "Downloading...".to_owned(),
            cancel: cancel.clone(),
        };
        assert!(state.is_downloading());
        assert_eq!(state.active_repo(), Some("Qwen/Qwen3-8B-GGUF"));
        state.cancel_active();
        assert!(cancel.load(Ordering::Relaxed));
    }
}
