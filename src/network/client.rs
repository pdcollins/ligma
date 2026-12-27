//! LAN client: UDP server discovery, info probing, on-demand remote Vision/LLM RPCs,
//! and streaming bundle job submission / re-attachment.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::net::UdpSocket;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::bundle::{self, JobBundleSpec};
use crate::network::lan_diag::{
    detect_lan_ipv4_addresses, format_host_port_for_url, local_hostname,
};
use crate::network::protocol::{
    DISCOVERY_MAGIC, DiscoveredServer, DiscoveryBeacon, JOB_SEQ, JobPhase, PendingRemoteJob,
    RemoteExpandPromptRequest, RemoteExpandPromptResponse, RemoteJobStatus,
    RemoteStoryCharacterRequest, RemoteStoryCharacterResponse, RemoteVisionDescribeRequest,
    RemoteVisionDescribeResponse, ServerInfo, SubmitJobResponse, remove_pending_remote_job,
    upsert_pending_remote_job,
};
use crate::network::server::percent_encode_query;
use crate::project::{self, SystemConfig};
use crate::queue::{PlannedStep, WorkItemRunState};
use crate::worker::QueueRunEvent;
use crate::workspace::ExecutionReport;

// ---------------------------------------------------------------------------
// LAN Client: Discovery, Info Probe, and Remote Streaming Execution
// ---------------------------------------------------------------------------

fn short_http_agent(timeout_secs: u64) -> ureq::Agent {
    ureq::Agent::config_builder()
        .proxy(None)
        .timeout_global(Some(Duration::from_secs(timeout_secs)))
        .http_status_as_error(false)
        .max_idle_connections(0)
        .build()
        .into()
}

fn apply_bearer_auth<B>(
    req: ureq::RequestBuilder<B>,
    auth_token: Option<&str>,
) -> ureq::RequestBuilder<B> {
    if let Some(tok) = auth_token.map(str::trim).filter(|s| !s.is_empty()) {
        req.header("Authorization", format!("Bearer {tok}"))
    } else {
        req
    }
}

#[allow(clippy::too_many_arguments)]
pub fn remote_describe_reference(
    host: &str,
    port: u16,
    auth_token: Option<&str>,
    vision_llm: &crate::project::VisionLlmConfig,
    image_path: &Path,
    adapter: crate::project::ModelAdapter,
    model_id: &str,
    ref_idx: usize,
    role_label: &str,
    project_name: &str,
    work_item_name: &str,
) -> Result<String, crate::prompt_expand::ExpansionFailure> {
    let bytes = fs::read(image_path).map_err(|e| crate::prompt_expand::ExpansionFailure {
        summary: format!("Failed to read reference image: {e}"),
        details: image_path.display().to_string(),
        exit_code: None,
    })?;
    let image_ext = image_path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("png")
        .to_owned();
    let req = RemoteVisionDescribeRequest {
        vision_llm: vision_llm.clone(),
        adapter,
        model_id: model_id.to_owned(),
        ref_idx,
        role_label: role_label.to_owned(),
        image_ext,
        image_b64: crate::prompt_expand::encode_base64(&bytes),
        client_name: local_hostname(),
        project_name: project_name.to_owned(),
        work_item_name: work_item_name.to_owned(),
    };
    let req_json =
        serde_json::to_string(&req).map_err(|e| crate::prompt_expand::ExpansionFailure {
            summary: format!("Failed serializing remote vision request: {e}"),
            details: String::new(),
            exit_code: None,
        })?;
    let url = format!(
        "http://{}/api/v1/vision-describe",
        format_host_port_for_url(host, port)
    );
    let agent = ureq::Agent::config_builder()
        .proxy(None)
        .timeout_global(Some(Duration::from_secs(
            vision_llm
                .request_timeout_secs
                .clamp(15, 600)
                .max(180)
                .saturating_add(60),
        )))
        .http_status_as_error(false)
        .build()
        .new_agent();
    let http_req = apply_bearer_auth(
        agent.post(&url).header("Content-Type", "application/json"),
        auth_token,
    );
    let mut resp = http_req
        .send(req_json)
        .map_err(|e| crate::prompt_expand::ExpansionFailure {
            summary: format!("Remote Vision LLM request failed: {e}"),
            details: format!("Target server: {url}"),
            exit_code: None,
        })?;
    let status = resp.status().as_u16();
    let text =
        resp.body_mut()
            .read_to_string()
            .map_err(|e| crate::prompt_expand::ExpansionFailure {
                summary: format!("Failed reading remote Vision LLM response: {e}"),
                details: String::new(),
                exit_code: None,
            })?;
    if !(200..300).contains(&status) {
        if let Ok(parsed) = serde_json::from_str::<RemoteVisionDescribeResponse>(&text)
            && let Some(summary) = parsed.summary
        {
            return Err(crate::prompt_expand::ExpansionFailure {
                summary,
                details: parsed.details.unwrap_or_default(),
                exit_code: None,
            });
        }
        let body = text.trim();
        return Err(crate::prompt_expand::ExpansionFailure {
            summary: if body.is_empty() {
                format!("Remote Vision LLM returned HTTP {status}")
            } else {
                format!("Remote Vision LLM error (HTTP {status}): {body}")
            },
            details: format!("Target server: {url}"),
            exit_code: None,
        });
    }
    let parsed: RemoteVisionDescribeResponse =
        serde_json::from_str(&text).map_err(|e| crate::prompt_expand::ExpansionFailure {
            summary: format!("Invalid JSON from remote Vision LLM: {e}"),
            details: text.clone(),
            exit_code: None,
        })?;
    if parsed.ok {
        parsed
            .description
            .ok_or_else(|| crate::prompt_expand::ExpansionFailure {
                summary: "Remote Vision LLM returned empty description".to_owned(),
                details: String::new(),
                exit_code: None,
            })
    } else {
        Err(crate::prompt_expand::ExpansionFailure {
            summary: parsed
                .summary
                .unwrap_or_else(|| "Remote Vision LLM failed".to_owned()),
            details: parsed.details.unwrap_or_default(),
            exit_code: None,
        })
    }
}

pub fn remote_expand_prompt(
    host: &str,
    port: u16,
    auth_token: Option<&str>,
    local_llm: &crate::project::LocalLlmConfig,
    item: &crate::project::WorkItem,
    project_name: &str,
) -> Result<crate::prompt_expand::ExpandedPromptResult, crate::prompt_expand::ExpansionFailure> {
    remote_expand_prompt_inner(host, port, auth_token, local_llm, item, project_name, false)
}

pub fn remote_expand_audio_prompt(
    host: &str,
    port: u16,
    auth_token: Option<&str>,
    local_llm: &crate::project::LocalLlmConfig,
    item: &crate::project::WorkItem,
    project_name: &str,
) -> Result<crate::prompt_expand::ExpandedPromptResult, crate::prompt_expand::ExpansionFailure> {
    remote_expand_prompt_inner(host, port, auth_token, local_llm, item, project_name, true)
}

fn remote_expand_prompt_inner(
    host: &str,
    port: u16,
    auth_token: Option<&str>,
    local_llm: &crate::project::LocalLlmConfig,
    item: &crate::project::WorkItem,
    project_name: &str,
    is_audio: bool,
) -> Result<crate::prompt_expand::ExpandedPromptResult, crate::prompt_expand::ExpansionFailure> {
    let req = RemoteExpandPromptRequest {
        local_llm: local_llm.clone(),
        item: item.clone(),
        is_audio,
        client_name: local_hostname(),
        project_name: project_name.to_owned(),
    };
    let req_json =
        serde_json::to_string(&req).map_err(|e| crate::prompt_expand::ExpansionFailure {
            summary: format!("Failed serializing remote expand request: {e}"),
            details: String::new(),
            exit_code: None,
        })?;
    let url = format!(
        "http://{}/api/v1/expand-prompt",
        format_host_port_for_url(host, port)
    );
    let agent = ureq::Agent::config_builder()
        .proxy(None)
        .timeout_global(Some(Duration::from_secs(
            local_llm
                .request_timeout_secs
                .clamp(15, 600)
                .max(180)
                .saturating_add(60),
        )))
        .http_status_as_error(false)
        .build()
        .new_agent();
    let http_req = apply_bearer_auth(
        agent.post(&url).header("Content-Type", "application/json"),
        auth_token,
    );
    let mut resp = http_req
        .send(req_json)
        .map_err(|e| crate::prompt_expand::ExpansionFailure {
            summary: format!("Remote Prompt Expansion request failed: {e}"),
            details: format!("Target server: {url}"),
            exit_code: None,
        })?;
    let status = resp.status().as_u16();
    let text =
        resp.body_mut()
            .read_to_string()
            .map_err(|e| crate::prompt_expand::ExpansionFailure {
                summary: format!("Failed reading remote Prompt Expansion response: {e}"),
                details: String::new(),
                exit_code: None,
            })?;
    if !(200..300).contains(&status) {
        if let Ok(parsed) = serde_json::from_str::<RemoteExpandPromptResponse>(&text)
            && let Some(summary) = parsed.summary
        {
            return Err(crate::prompt_expand::ExpansionFailure {
                summary,
                details: parsed.details.unwrap_or_default(),
                exit_code: None,
            });
        }
        let body = text.trim();
        return Err(crate::prompt_expand::ExpansionFailure {
            summary: if body.is_empty() {
                format!("Remote Prompt Expansion returned HTTP {status}")
            } else {
                format!("Remote Prompt Expansion error (HTTP {status}): {body}")
            },
            details: format!("Target server: {url}"),
            exit_code: None,
        });
    }
    let parsed: RemoteExpandPromptResponse =
        serde_json::from_str(&text).map_err(|e| crate::prompt_expand::ExpansionFailure {
            summary: format!("Invalid JSON from remote Prompt Expansion: {e}"),
            details: text.clone(),
            exit_code: None,
        })?;
    if parsed.ok {
        Ok(crate::prompt_expand::ExpandedPromptResult {
            prompt: parsed.prompt.unwrap_or_default(),
            negative_prompt: parsed.negative_prompt,
        })
    } else {
        Err(crate::prompt_expand::ExpansionFailure {
            summary: parsed
                .summary
                .unwrap_or_else(|| "Remote Prompt Expansion failed".to_owned()),
            details: parsed.details.unwrap_or_default(),
            exit_code: None,
        })
    }
}

/// Offloads two-pass Story -> Character synthesis to a remote LAN server's `llama-server`.
pub fn remote_synthesize_story_character(
    host: &str,
    port: u16,
    auth_token: Option<&str>,
    local_llm: &crate::project::LocalLlmConfig,
    story: &crate::project::StoryConfig,
    story_name: &str,
    project_name: &str,
) -> Result<crate::project::StoryCharacterSynthesis, crate::prompt_expand::ExpansionFailure> {
    let req = RemoteStoryCharacterRequest {
        local_llm: local_llm.clone(),
        story: story.clone(),
        story_name: story_name.to_owned(),
        client_name: local_hostname(),
        project_name: project_name.to_owned(),
    };
    let req_json =
        serde_json::to_string(&req).map_err(|e| crate::prompt_expand::ExpansionFailure {
            summary: format!("Failed serializing remote Story request: {e}"),
            details: String::new(),
            exit_code: None,
        })?;
    let url = format!(
        "http://{}/api/v1/story-character",
        format_host_port_for_url(host, port)
    );
    let global_timeout = local_llm
        .request_timeout_secs
        .clamp(15, 600)
        .saturating_mul(5)
        .clamp(240, 900);
    let agent = ureq::Agent::config_builder()
        .proxy(None)
        .timeout_global(Some(Duration::from_secs(global_timeout)))
        .http_status_as_error(false)
        .build()
        .new_agent();
    let http_req = apply_bearer_auth(
        agent.post(&url).header("Content-Type", "application/json"),
        auth_token,
    );
    let mut resp = http_req
        .send(req_json)
        .map_err(|e| crate::prompt_expand::ExpansionFailure {
            summary: format!("Remote Story synthesis request failed: {e}"),
            details: format!("Target server: {url}"),
            exit_code: None,
        })?;
    let status = resp.status().as_u16();
    let text =
        resp.body_mut()
            .read_to_string()
            .map_err(|e| crate::prompt_expand::ExpansionFailure {
                summary: format!("Failed reading remote Story synthesis response: {e}"),
                details: String::new(),
                exit_code: None,
            })?;
    if !(200..300).contains(&status) {
        if let Ok(parsed) = serde_json::from_str::<RemoteStoryCharacterResponse>(&text)
            && let Some(summary) = parsed.summary
        {
            return Err(crate::prompt_expand::ExpansionFailure {
                summary,
                details: parsed.details.unwrap_or_default(),
                exit_code: None,
            });
        }
        let body = text.trim();
        return Err(crate::prompt_expand::ExpansionFailure {
            summary: if body.is_empty() {
                format!("Remote Story synthesis returned HTTP {status}")
            } else {
                format!("Remote Story synthesis error (HTTP {status}): {body}")
            },
            details: format!("Target server: {url}"),
            exit_code: None,
        });
    }
    let parsed: RemoteStoryCharacterResponse =
        serde_json::from_str(&text).map_err(|e| crate::prompt_expand::ExpansionFailure {
            summary: format!("Invalid JSON from remote Story synthesis: {e}"),
            details: text.clone(),
            exit_code: None,
        })?;
    if parsed.ok
        && let Some(synthesis) = parsed.synthesis
    {
        Ok(synthesis)
    } else {
        Err(crate::prompt_expand::ExpansionFailure {
            summary: parsed
                .summary
                .unwrap_or_else(|| "Remote Story synthesis failed".to_owned()),
            details: parsed.details.unwrap_or_default(),
            exit_code: None,
        })
    }
}

/// Fetches full `ServerInfo` (hardware, dependencies, cached models, queue) from a LAN server
/// with configurable TCP connect and global timeouts.
pub fn fetch_server_info_with_timeout(
    host: &str,
    port: u16,
    auth_token: Option<&str>,
    connect_timeout: Duration,
    total_timeout: Duration,
) -> Result<ServerInfo, String> {
    let url = format!(
        "http://{}/api/v1/info",
        format_host_port_for_url(host, port)
    );
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .proxy(None)
        .timeout_connect(Some(connect_timeout))
        .timeout_global(Some(total_timeout))
        .http_status_as_error(false)
        .max_idle_connections(0)
        .build()
        .into();
    let req = apply_bearer_auth(agent.get(&url), auth_token);
    let mut resp = req
        .call()
        .map_err(|e| format!("Could not reach {host}:{port}: {e}"))?;
    let status = resp.status().as_u16();
    let body = resp
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("Failed reading server response: {e}"))?;
    if !(200..300).contains(&status) {
        let msg = body.trim();
        return Err(if msg.is_empty() {
            format!("Server {host}:{port} returned HTTP {status}")
        } else {
            format!("Server {host}:{port} returned HTTP {status}: {msg}")
        });
    }
    serde_json::from_str::<ServerInfo>(&body)
        .map_err(|e| format!("Invalid server info JSON from {host}:{port}: {e}"))
}

/// Fetches full `ServerInfo` (hardware, dependencies, cached models, queue) from a LAN server.
pub fn fetch_server_info(
    host: &str,
    port: u16,
    auth_token: Option<&str>,
) -> Result<ServerInfo, String> {
    fetch_server_info_with_timeout(
        host,
        port,
        auth_token,
        Duration::from_secs(3),
        Duration::from_secs(8),
    )
}

/// Broadcasts UDP discovery packets on the LAN and returns `(host, DiscoveryBeacon)` keyed by
/// `server_id` without issuing follow-up HTTP requests.
pub fn discover_lan_beacons(
    discovery_port: u16,
    listen_window: Duration,
) -> HashMap<String, (String, DiscoveryBeacon)> {
    let Ok(sock) = UdpSocket::bind("0.0.0.0:0") else {
        return HashMap::new();
    };
    let _ = sock.set_broadcast(true);
    let _ = sock.set_read_timeout(Some(Duration::from_millis(200)));

    let mut targets = vec![
        format!("255.255.255.255:{discovery_port}"),
        format!("127.0.0.1:{discovery_port}"),
    ];
    // Also send to subnet broadcast for each detected /24 LAN interface.
    for ip in detect_lan_ipv4_addresses() {
        let parts: Vec<&str> = ip.split('.').collect();
        if parts.len() == 4 {
            targets.push(format!(
                "{}.{}.{}.255:{discovery_port}",
                parts[0], parts[1], parts[2]
            ));
        }
    }

    for target in &targets {
        let _ = sock.send_to(DISCOVERY_MAGIC, target);
    }

    let deadline = std::time::Instant::now() + listen_window;
    let mut by_id: HashMap<String, (String, DiscoveryBeacon)> = HashMap::new();
    let mut buf = [0u8; 2048];

    while std::time::Instant::now() < deadline {
        if let Ok((n, peer)) = sock.recv_from(&mut buf)
            && let Ok(beacon) = serde_json::from_slice::<DiscoveryBeacon>(&buf[..n])
        {
            let peer_ip = peer.ip().to_string();
            let replace = match by_id.get(&beacon.server_id) {
                None => true,
                // Prefer non-loopback LAN IP when both 127.0.0.1 and LAN reply.
                Some((existing_ip, _)) => existing_ip == "127.0.0.1" && peer_ip != "127.0.0.1",
            };
            if replace {
                by_id.insert(beacon.server_id.clone(), (peer_ip, beacon));
            }
        }
    }

    by_id
}

/// Broadcasts UDP discovery packets on the LAN and probes responding `ligma` servers.
pub fn discover_lan_servers(discovery_port: u16) -> Vec<DiscoveredServer> {
    let by_id = discover_lan_beacons(discovery_port, Duration::from_millis(1200));
    let mut out = Vec::with_capacity(by_id.len());
    for (_, (host, beacon)) in by_id {
        let port = beacon.port;
        let info = fetch_server_info(&host, port, None).ok();
        out.push(DiscoveredServer {
            host,
            port,
            beacon,
            info,
        });
    }
    out.sort_by(|a, b| a.beacon.server_name.cmp(&b.beacon.server_name));
    out
}

/// Parses user-entered `host`, `host:port`, `[ipv6]:port`, or bare `ipv6` text into `(host, port)`.
pub fn parse_host_and_port(input: &str, default_port: u16) -> Result<(String, u16), String> {
    let trimmed = input
        .trim()
        .trim_start_matches("http://")
        .trim_start_matches("https://")
        .trim_end_matches('/');
    if trimmed.is_empty() {
        return Err("Enter a server hostname or IP address".to_owned());
    }
    // Bracketed IPv6: `[::1]:47820` or `[::1]`
    if let Some(rest) = trimmed.strip_prefix('[') {
        let Some((h, after)) = rest.split_once(']') else {
            return Err("Unclosed IPv6 bracket `[`".to_owned());
        };
        if h.is_empty() {
            return Err("Enter a server hostname or IP address".to_owned());
        }
        if let Some(p) = after.strip_prefix(':') {
            let port = p
                .parse::<u16>()
                .map_err(|_| format!("Invalid port `{p}`"))?;
            return Ok((h.to_owned(), port));
        }
        if !after.is_empty() {
            return Err(format!(
                "Unexpected characters `{after}` after IPv6 address"
            ));
        }
        return Ok((h.to_owned(), default_port));
    }
    // Bare IPv6 address (contains 2+ colons): treat entire string as host with `default_port`.
    if trimmed.bytes().filter(|&b| b == b':').count() >= 2 {
        return Ok((trimmed.to_owned(), default_port));
    }
    if let Some((h, p)) = trimmed.rsplit_once(':')
        && !h.is_empty()
    {
        let port = p
            .parse::<u16>()
            .map_err(|_| format!("Invalid port `{p}`"))?;
        return Ok((h.to_owned(), port));
    }
    Ok((trimmed.to_owned(), default_port))
}

fn sleep_cancelable(dur: Duration, cancel: &AtomicBool) {
    let deadline = std::time::Instant::now() + dur;
    while std::time::Instant::now() < deadline {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let remaining = deadline.saturating_duration_since(std::time::Instant::now());
        std::thread::sleep(remaining.min(Duration::from_millis(200)));
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn download_remote_output(
    host: &str,
    port: u16,
    auth_token: Option<&str>,
    job_id: &str,
    remote_rel_path: &str,
    expected_size_bytes: u64,
    local_dest_path: &Path,
    cancel: &AtomicBool,
) -> Result<u64, String> {
    let encoded = percent_encode_query(remote_rel_path);
    let url = format!(
        "http://{}/api/v1/jobs/{job_id}/output?path={encoded}",
        format_host_port_for_url(host, port)
    );
    if let Some(parent) = local_dest_path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("Failed creating local output dir: {e}"))?;
    }

    let mut part_name = local_dest_path
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_else(|| std::ffi::OsString::from("output"));
    part_name.push(".part");
    let part_path = local_dest_path.with_file_name(part_name);

    const MAX_ATTEMPTS: usize = 10;
    let mut last_err = String::new();

    for attempt in 1..=MAX_ATTEMPTS {
        if cancel.load(Ordering::Relaxed) {
            let _ = fs::remove_file(&part_path);
            return Err("Download cancelled".to_owned());
        }

        let existing_len = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
        let resume_from = if existing_len > 0
            && (expected_size_bytes == 0 || existing_len < expected_size_bytes)
        {
            existing_len
        } else {
            0
        };

        let agent = short_http_agent(600);
        let req = apply_bearer_auth(agent.get(&url), auth_token);
        let req = if resume_from > 0 {
            req.header("Range", format!("bytes={resume_from}-"))
        } else {
            req
        };

        match req.call() {
            Ok(mut resp) => {
                let status_code = resp.status().as_u16();
                if status_code == 404 {
                    let _ = fs::remove_file(&part_path);
                    return Err(format!(
                        "Output `{remote_rel_path}` was not found on server (404)"
                    ));
                }
                if status_code == 401 || status_code == 403 {
                    let _ = fs::remove_file(&part_path);
                    return Err(format!(
                        "Unauthorized downloading `{remote_rel_path}` (HTTP {status_code})"
                    ));
                }
                if status_code == 416 {
                    let _ = fs::remove_file(&part_path);
                    last_err = format!(
                        "Range not satisfiable for `{remote_rel_path}` (HTTP 416); restarting from byte 0"
                    );
                    continue;
                }
                if !(200..300).contains(&status_code) {
                    last_err =
                        format!("Failed downloading `{remote_rel_path}`: HTTP {status_code}");
                    if attempt < MAX_ATTEMPTS {
                        let backoff_secs = (1u64 << (attempt.min(4))).min(15);
                        sleep_cancelable(Duration::from_secs(backoff_secs), cancel);
                    }
                    continue;
                }
                let (file_res, base_offset) = if status_code == 206 && resume_from > 0 {
                    (
                        fs::OpenOptions::new()
                            .create(true)
                            .append(true)
                            .open(&part_path),
                        resume_from,
                    )
                } else {
                    (File::create(&part_path), 0)
                };
                let file = match file_res {
                    Ok(f) => f,
                    Err(e) => {
                        return Err(format!("Failed opening local temp file: {e}"));
                    }
                };
                let mut out = BufWriter::new(file);
                let mut body_reader = resp.body_mut().as_reader();
                let copy_res = (|| -> io::Result<u64> {
                    use io::Read;
                    let mut buf = [0u8; 64 * 1024];
                    let mut written = 0u64;
                    loop {
                        if cancel.load(Ordering::Relaxed) {
                            return Err(io::Error::new(
                                io::ErrorKind::Interrupted,
                                "Download cancelled",
                            ));
                        }
                        let n = body_reader.read(&mut buf)?;
                        if n == 0 {
                            break;
                        }
                        out.write_all(&buf[..n])?;
                        written = written.saturating_add(n as u64);
                    }
                    out.flush()?;
                    Ok(written)
                })();
                match copy_res {
                    Ok(written) => {
                        drop(out);
                        let total_len = base_offset.saturating_add(written);
                        if expected_size_bytes > 0 && total_len < expected_size_bytes {
                            last_err = format!(
                                "Truncated download for `{remote_rel_path}`: received {total_len}/{expected_size_bytes} bytes"
                            );
                        } else {
                            fs::rename(&part_path, local_dest_path).map_err(|e| {
                                format!("Failed finalizing downloaded output file: {e}")
                            })?;
                            return Ok(total_len);
                        }
                    }
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => {
                        let _ = fs::remove_file(&part_path);
                        return Err("Download cancelled".to_owned());
                    }
                    Err(e) => {
                        let partial_now = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
                        last_err = format!(
                            "Failed streaming output `{remote_rel_path}` (at {partial_now} bytes): {e}"
                        );
                    }
                }
            }
            Err(e) => {
                last_err = format!("Failed downloading `{remote_rel_path}` from server: {e}");
            }
        }

        if attempt < MAX_ATTEMPTS {
            let backoff_secs = (1u64 << (attempt.min(4))).min(15);
            sleep_cancelable(Duration::from_secs(backoff_secs), cancel);
        }
    }

    let _ = fs::remove_file(&part_path);
    Err(last_err)
}

/// Parameters for executing a planned project batch on a remote LAN `ligma` server.
pub struct RemoteQueueRequest<'a> {
    pub server_id: &'a str,
    pub host: &'a str,
    pub port: u16,
    pub auth_token: Option<&'a str>,
    pub server_display_name: &'a str,
    pub project_root: &'a Path,
    pub project_name: &'a str,
    pub system: &'a SystemConfig,
    pub steps: &'a [PlannedStep],
    pub target_output_folder_id: Option<&'a str>,
}

/// Bundles a queued batch of work items, submits them to a connected LAN `ligma` server,
/// persists the pending job handle, and attaches to stream progress and download outputs.
pub fn run_remote_queue_blocking<F>(
    req: &RemoteQueueRequest<'_>,
    cancel: &Arc<AtomicBool>,
    mut on_event: F,
) where
    F: FnMut(QueueRunEvent),
{
    let host = req.host;
    let port = req.port;
    let server_display_name = req.server_display_name;
    let project_root = req.project_root;
    let project_name = req.project_name;
    let system = req.system;
    let steps = req.steps;
    let fail_all = |summary: String, details: String, on_event: &mut F| {
        for step in steps {
            let report = ExecutionReport {
                work_item_id: step.item.id.clone(),
                work_item_name: step.item.name.clone(),
                stage: format!("Remote Server ({server_display_name})"),
                summary: summary.clone(),
                details: details.clone(),
                exit_code: None,
            };
            on_event(QueueRunEvent::ItemFailed {
                work_item_id: step.item.id.clone(),
                message: summary.clone(),
                report,
            });
        }
        on_event(QueueRunEvent::QueueFinished {
            completed: 0,
            failed: steps.len(),
        });
    };

    if cancel.load(Ordering::Relaxed) {
        on_event(QueueRunEvent::QueueCancelled);
        return;
    }

    if let Some(first) = steps.first() {
        on_event(QueueRunEvent::ItemStatus {
            work_item_id: first.item.id.clone(),
            message: format!("Bundling inputs for {server_display_name}..."),
        });
    }

    let seq = JOB_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_bundle = std::env::temp_dir().join(format!(
        "ligma-client-job-{}-{seq}.ligma-bundle",
        std::process::id()
    ));

    let spec = JobBundleSpec {
        project_name: project_name.to_owned(),
        client_name: local_hostname(),
        system: system.clone(),
        steps: steps.to_vec(),
    };

    if let Err(err) = bundle::pack_job_bundle_to_file(project_root, &spec, &tmp_bundle) {
        let _ = fs::remove_file(&tmp_bundle);
        fail_all(
            "Failed to package work items into job bundle".to_owned(),
            err.to_string(),
            &mut on_event,
        );
        return;
    }

    if cancel.load(Ordering::Relaxed) {
        let _ = fs::remove_file(&tmp_bundle);
        on_event(QueueRunEvent::QueueCancelled);
        return;
    }

    if let Some(first) = steps.first() {
        on_event(QueueRunEvent::ItemStatus {
            work_item_id: first.item.id.clone(),
            message: format!("Uploading bundle to {server_display_name}..."),
        });
    }

    let upload_file = match File::open(&tmp_bundle) {
        Ok(f) => f,
        Err(err) => {
            let _ = fs::remove_file(&tmp_bundle);
            fail_all(
                "Failed to open temporary job bundle".to_owned(),
                err.to_string(),
                &mut on_event,
            );
            return;
        }
    };

    let submit_url = format!(
        "http://{}/api/v1/jobs",
        format_host_port_for_url(host, port)
    );
    let submit_agent = short_http_agent(300);
    let submit_req = apply_bearer_auth(
        submit_agent
            .post(&submit_url)
            .header("Content-Type", "application/octet-stream"),
        req.auth_token,
    );
    let submit_res = submit_req.send(upload_file);
    let _ = fs::remove_file(&tmp_bundle);

    let job_id = match submit_res {
        Ok(mut resp) => {
            let status = resp.status().as_u16();
            let body = resp.body_mut().read_to_string().unwrap_or_default();
            if !(200..300).contains(&status) {
                fail_all(
                    format!("Server {server_display_name} rejected job (HTTP {status})"),
                    body.trim().to_owned(),
                    &mut on_event,
                );
                return;
            }
            match serde_json::from_str::<SubmitJobResponse>(&body) {
                Ok(parsed) => parsed.job_id,
                Err(_) => {
                    fail_all(
                        format!("Invalid response submitting job to {server_display_name}"),
                        "Server returned unexpected response for POST /api/v1/jobs".to_owned(),
                        &mut on_event,
                    );
                    return;
                }
            }
        }
        Err(err) => {
            fail_all(
                format!("Could not connect to server {server_display_name} ({host}:{port})"),
                err.to_string(),
                &mut on_event,
            );
            return;
        }
    };

    let submitted_at_unix = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let pending = PendingRemoteJob {
        job_id,
        server_id: req.server_id.to_owned(),
        server_name: server_display_name.to_owned(),
        host: host.to_owned(),
        port,
        auth_token: req.auth_token.map(str::to_owned),
        project_name: project_name.to_owned(),
        steps: steps.to_vec(),
        downloaded_keys: Vec::new(),
        downloaded_local_paths: BTreeMap::new(),
        target_output_folder_id: req.target_output_folder_id.map(str::to_owned),
        submitted_at_unix,
    };
    let _ = upsert_pending_remote_job(project_root, &pending);
    on_event(QueueRunEvent::RemoteJobAssigned {
        server_job_id: pending.job_id.clone(),
    });

    // Transition uploaded batch from temporary "Uploading..." status into `Queued` until the
    // server starts running its first item (prevents pipelined Batch 2 from appearing stuck).
    on_event(QueueRunEvent::BatchQueued {
        message: format!("Queued on {server_display_name}"),
    });

    attach_remote_job_blocking(pending, project_root, cancel, on_event);
}

fn encode_url_component(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for b in input.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// Requests immediate per-item cancellation/kill on a remote LAN server without aborting
/// independent remaining items in the same batch.
pub fn cancel_remote_job_item(
    host: &str,
    port: u16,
    auth_token: Option<&str>,
    job_id: &str,
    item_id: &str,
) -> Result<bool, String> {
    let host_port = format_host_port_for_url(host, port);
    let encoded_item = encode_url_component(item_id);
    let url = format!("http://{host_port}/api/v1/jobs/{job_id}/items/{encoded_item}/cancel");
    let agent = short_http_agent(10);
    let req = apply_bearer_auth(agent.post(&url), auth_token);
    let resp = req.send_empty().map_err(|e| e.to_string())?;
    let status = resp.status().as_u16();
    if (200..300).contains(&status) {
        Ok(true)
    } else if status == 404 {
        Ok(false)
    } else {
        Err(format!("Server returned HTTP {status}"))
    }
}

/// Attaches to an already-submitted remote LAN job (either right after submission or after
/// re-opening a project / recovering from a disconnect), streams live progress and reports,
/// downloads completed outputs with HTTP Range resume, and only cleans up the server job
/// once all outputs are safely downloaded locally.
pub fn attach_remote_job_blocking<F>(
    mut pending: PendingRemoteJob,
    project_root: &Path,
    cancel: &Arc<AtomicBool>,
    mut on_event: F,
) where
    F: FnMut(QueueRunEvent),
{
    let host = pending.host.clone();
    let port = pending.port;
    let auth_token = pending.auth_token.clone();
    let job_id = pending.job_id.clone();
    let server_display_name = pending.server_name.clone();
    let steps = pending.steps.clone();

    let host_port = format_host_port_for_url(&host, port);
    let status_url = format!("http://{host_port}/api/v1/jobs/{job_id}");
    let cancel_url = format!("http://{host_port}/api/v1/jobs/{job_id}/cancel");

    let mut poll_agent = short_http_agent(30);
    let mut last_states: BTreeMap<String, WorkItemRunState> = BTreeMap::new();
    let mut emitted_ref_descs: BTreeSet<(String, usize, String)> = BTreeSet::new();
    let mut emitted_expanded: BTreeSet<String> = BTreeSet::new();
    let mut emitted_audio_expanded: BTreeSet<String> = BTreeSet::new();
    let mut emitted_failed: BTreeSet<String> = BTreeSet::new();
    let mut emitted_cancelled: BTreeSet<String> = BTreeSet::new();
    let mut downloaded_outputs: BTreeSet<String> =
        pending.downloaded_keys.iter().cloned().collect();
    let mut completed_step_ids: BTreeSet<String> = pending
        .downloaded_keys
        .iter()
        .filter_map(|k| k.split_once("::").map(|(id, _)| id.to_owned()))
        .collect();
    let mut emitted_queued = false;
    let mut cancel_sent = false;
    let mut completed_count = completed_step_ids.len();
    let mut failed_count = 0usize;
    let mut all_downloads_ok = true;
    let mut poll_errors = 0usize;
    let mut disconnected_since: Option<std::time::Instant> = None;

    let fail_remaining = |summary: String,
                          details: String,
                          emitted_failed: &BTreeSet<String>,
                          downloaded_outputs: &BTreeSet<String>,
                          completed_count: usize,
                          mut failed_count: usize,
                          on_event: &mut F| {
        for step in &steps {
            let already_done = downloaded_outputs
                .iter()
                .any(|k| k.starts_with(&format!("{}::", step.item.id)));
            if already_done || emitted_failed.contains(&step.item.id) {
                continue;
            }
            failed_count += 1;
            let report = ExecutionReport {
                work_item_id: step.item.id.clone(),
                work_item_name: step.item.name.clone(),
                stage: format!("Remote Server ({server_display_name})"),
                summary: summary.clone(),
                details: details.clone(),
                exit_code: None,
            };
            on_event(QueueRunEvent::ItemFailed {
                work_item_id: step.item.id.clone(),
                message: summary.clone(),
                report,
            });
        }
        on_event(QueueRunEvent::QueueFinished {
            completed: completed_count,
            failed: failed_count,
        });
    };

    loop {
        if cancel.load(Ordering::Relaxed) && !cancel_sent {
            let req = apply_bearer_auth(poll_agent.post(&cancel_url), auth_token.as_deref());
            let _ = req.send_empty();
            cancel_sent = true;
        }

        let get_req = apply_bearer_auth(poll_agent.get(&status_url), auth_token.as_deref());
        let poll_res: Result<RemoteJobStatus, (bool, String)> = match get_req.call() {
            Ok(mut r) => {
                let status = r.status().as_u16();
                if status == 404 {
                    Err((
                        true,
                        format!(
                            "Job `{job_id}` no longer exists on {server_display_name} (server may have restarted or cleared finished jobs)."
                        ),
                    ))
                } else if status == 401 || status == 403 {
                    Err((
                        true,
                        format!(
                            "Authentication rejected by {server_display_name} (HTTP {status}). Check the server bearer token in Settings -> Client / Server Networking."
                        ),
                    ))
                } else if !(200..300).contains(&status) {
                    let body = r.body_mut().read_to_string().unwrap_or_default();
                    Err((
                        false,
                        format!("Server returned HTTP {status}: {}", body.trim()),
                    ))
                } else {
                    match r.body_mut().read_to_string() {
                        Ok(s) => serde_json::from_str::<RemoteJobStatus>(&s)
                            .map_err(|e| (false, format!("Invalid status JSON: {e}"))),
                        Err(e) => Err((false, format!("Failed reading status body: {e}"))),
                    }
                }
            }
            Err(e) => Err((false, e.to_string())),
        };

        let status: RemoteJobStatus = match poll_res {
            Ok(st) => {
                poll_errors = 0;
                disconnected_since = None;
                st
            }
            Err((fatal, err_msg)) => {
                if fatal {
                    remove_pending_remote_job(project_root, &job_id);
                    fail_remaining(
                        format!("Server {server_display_name} lost job `{job_id}`"),
                        err_msg,
                        &emitted_failed,
                        &downloaded_outputs,
                        completed_count,
                        failed_count,
                        &mut on_event,
                    );
                    return;
                }
                poll_errors += 1;
                let since = *disconnected_since.get_or_insert_with(std::time::Instant::now);
                let elapsed = since.elapsed();
                // Rebuild agent so stale DNS/socket state is cleared after Wi-Fi roam or sleep.
                poll_agent = short_http_agent(30);

                if cancel.load(Ordering::Relaxed) {
                    let mut req = poll_agent.post(&cancel_url);
                    if let Some(tok) = auth_token
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        req = req.header("Authorization", format!("Bearer {tok}"));
                    }
                    let _ = req.send_empty();
                    remove_pending_remote_job(project_root, &job_id);
                    on_event(QueueRunEvent::QueueCancelled);
                    return;
                }
                if poll_errors == 1 || poll_errors.is_multiple_of(5) {
                    let elapsed_s = elapsed.as_secs();
                    let msg = if elapsed_s >= 5 {
                        format!(
                            "Reconnecting to {server_display_name} ({elapsed_s}s, attempt {poll_errors}) — server continues rendering..."
                        )
                    } else {
                        format!(
                            "Connection to {server_display_name} interrupted — reconnecting (attempt {poll_errors})..."
                        )
                    };
                    if let Some(active_id) = steps.iter().map(|s| s.item.id.as_str()).find(|id| {
                        matches!(last_states.get(*id), Some(WorkItemRunState::Running { .. }))
                    }) {
                        on_event(QueueRunEvent::ItemStatus {
                            work_item_id: active_id.to_owned(),
                            message: msg,
                        });
                    } else {
                        on_event(QueueRunEvent::BatchQueued { message: msg });
                    }
                }
                // Exponential backoff: 500ms -> 5s, rising to 10s after 2 minutes offline.
                // Never gives up automatically; user can cancel anytime.
                let cap_ms = if elapsed >= Duration::from_secs(120) {
                    10_000
                } else {
                    5_000
                };
                let backoff_ms = (500u64 << (poll_errors.saturating_sub(1).min(4))).min(cap_ms);
                sleep_cancelable(Duration::from_millis(backoff_ms), cancel);
                continue;
            }
        };

        // Emit newly generated reference descriptions BEFORE expanded prompts so the client
        // updates input_descriptions first and computes a matching expansion_fingerprint.
        for r in &status.reference_descriptions {
            if emitted_ref_descs.insert((
                r.work_item_id.clone(),
                r.input_idx,
                r.description.clone(),
            )) {
                on_event(QueueRunEvent::ItemReferenceDescribed {
                    work_item_id: r.work_item_id.clone(),
                    input_idx: r.input_idx,
                    description: r.description.clone(),
                    source_hash: r.source_hash.clone(),
                });
            }
        }

        // Emit newly expanded prompts (metadata sync only).
        for (id, (exp, exp_neg)) in &status.expanded_prompts {
            if emitted_expanded.insert(id.clone()) {
                on_event(QueueRunEvent::ItemPromptExpanded {
                    work_item_id: id.clone(),
                    expanded_prompt: exp.clone(),
                    expanded_negative_prompt: exp_neg.clone(),
                });
            }
        }
        for (id, (exp, exp_neg)) in &status.expanded_audio_prompts {
            if emitted_audio_expanded.insert(id.clone()) {
                on_event(QueueRunEvent::ItemAudioPromptExpanded {
                    work_item_id: id.clone(),
                    expanded_prompt: exp.clone(),
                    expanded_negative_prompt: exp_neg.clone(),
                });
            }
        }

        // Emit terminal failure reports and per-item cancellations BEFORE downloading or
        // promoting the next running item so items transition cleanly without overlap.
        for (id, report) in &status.reports {
            if emitted_failed.insert(id.clone()) {
                failed_count += 1;
                last_states.insert(
                    id.clone(),
                    WorkItemRunState::Failed {
                        message: report.summary.clone(),
                    },
                );
                on_event(QueueRunEvent::ItemFailed {
                    work_item_id: id.clone(),
                    message: report.summary.clone(),
                    report: report.clone(),
                });
            }
        }
        for (id, st) in &status.item_states {
            if *st == WorkItemRunState::Cancelled
                && status.summary.phase != JobPhase::Cancelled
                && emitted_cancelled.insert(id.clone())
            {
                last_states.insert(id.clone(), WorkItemRunState::Cancelled);
                on_event(QueueRunEvent::ItemCancelled {
                    work_item_id: id.clone(),
                    message: "Cancelled on server".to_owned(),
                });
            }
        }

        // Download any newly produced outputs BEFORE emitting `Running` for the next item
        // so the completed item finishes downloading and moves to COMPLETED before the next
        // item moves into IN PROGRESS (never showing two items active at once).
        // Skipped outputs already exist locally on the client, so emit ItemDone immediately
        // without downloading or creating a duplicate retained copy.
        for out_meta in &status.outputs {
            let key = format!("{}::{}", out_meta.work_item_id, out_meta.rel_path);
            if downloaded_outputs.contains(&key) {
                continue;
            }
            // Validate remote output relative path so a compromised server cannot traverse outside `project_root`.
            if let Err(err) = bundle::validate_bundle_rel_path(&out_meta.rel_path) {
                all_downloads_ok = false;
                failed_count += 1;
                let msg = format!(
                    "Rejected unsafe remote output path `{}`: {err}",
                    out_meta.rel_path
                );
                let report = ExecutionReport {
                    work_item_id: out_meta.work_item_id.clone(),
                    work_item_name: out_meta.produced_item.name.clone(),
                    stage: format!("Output Download ({server_display_name})"),
                    summary: "Rejected unsafe output path from remote server".to_owned(),
                    details: msg.clone(),
                    exit_code: None,
                };
                emitted_failed.insert(out_meta.work_item_id.clone());
                last_states.insert(
                    out_meta.work_item_id.clone(),
                    WorkItemRunState::Failed {
                        message: msg.clone(),
                    },
                );
                on_event(QueueRunEvent::ItemFailed {
                    work_item_id: out_meta.work_item_id.clone(),
                    message: msg,
                    report,
                });
                continue;
            }
            if out_meta.skipped {
                downloaded_outputs.insert(key.clone());
                pending.downloaded_keys.push(key);
                pending
                    .downloaded_local_paths
                    .entry(out_meta.work_item_id.clone())
                    .or_insert_with(|| out_meta.rel_path.clone());
                let _ = upsert_pending_remote_job(project_root, &pending);
                let local_bytes = fs::metadata(project_root.join(&out_meta.rel_path))
                    .map(|m| m.len())
                    .unwrap_or(out_meta.size_bytes);
                if completed_step_ids.insert(out_meta.work_item_id.clone()) {
                    completed_count += 1;
                }
                last_states.insert(out_meta.work_item_id.clone(), WorkItemRunState::Skipped);
                let mut upstream_items = out_meta.upstream_items.clone();
                for up in &mut upstream_items {
                    if let Some(local_up) = pending.downloaded_local_paths.get(&up.id) {
                        up.output_path = local_up.clone();
                    }
                }
                on_event(QueueRunEvent::ItemDone {
                    work_item_id: out_meta.work_item_id.clone(),
                    output_path: out_meta.rel_path.clone(),
                    size_bytes: local_bytes,
                    skipped: true,
                    elapsed_ms: out_meta.elapsed_ms,
                    produced_item: Box::new(out_meta.produced_item.clone()),
                    upstream_items,
                    provenance_blobs: Vec::new(),
                });
                continue;
            }
            on_event(QueueRunEvent::ItemStatus {
                work_item_id: out_meta.work_item_id.clone(),
                message: format!("Downloading output from {server_display_name}..."),
            });
            let local_rel =
                project::allocate_retained_output_path(project_root, &out_meta.rel_path);
            let local_abs = project_root.join(&local_rel);
            match download_remote_output(
                &host,
                port,
                auth_token.as_deref(),
                &job_id,
                &out_meta.rel_path,
                out_meta.size_bytes,
                &local_abs,
                cancel,
            ) {
                Ok(written_bytes) => {
                    downloaded_outputs.insert(key.clone());
                    pending.downloaded_keys.push(key);
                    pending
                        .downloaded_local_paths
                        .entry(out_meta.work_item_id.clone())
                        .or_insert_with(|| local_rel.clone());
                    let _ = upsert_pending_remote_job(project_root, &pending);
                    let mut produced_item = out_meta.produced_item.clone();
                    produced_item.output_path = local_rel.clone();
                    let mut upstream_items = out_meta.upstream_items.clone();
                    for up in &mut upstream_items {
                        if let Some(local_up) = pending.downloaded_local_paths.get(&up.id) {
                            up.output_path = local_up.clone();
                        }
                    }
                    let provenance_blobs = collect_remote_item_provenance(
                        project_root,
                        &pending.steps,
                        &out_meta.work_item_id,
                        &upstream_items,
                    );
                    if completed_step_ids.insert(out_meta.work_item_id.clone()) {
                        completed_count += 1;
                    }
                    last_states.insert(out_meta.work_item_id.clone(), WorkItemRunState::Completed);
                    on_event(QueueRunEvent::ItemDone {
                        work_item_id: out_meta.work_item_id.clone(),
                        output_path: local_rel,
                        size_bytes: written_bytes,
                        skipped: false,
                        elapsed_ms: out_meta.elapsed_ms,
                        produced_item: Box::new(produced_item),
                        upstream_items,
                        provenance_blobs,
                    });
                }
                Err(err) => {
                    all_downloads_ok = false;
                    failed_count += 1;
                    let report = ExecutionReport {
                        work_item_id: out_meta.work_item_id.clone(),
                        work_item_name: out_meta.produced_item.name.clone(),
                        stage: format!("Output Download ({server_display_name})"),
                        summary: "Failed to download generated output from server (output retained on server for retry)".to_owned(),
                        details: err.clone(),
                        exit_code: None,
                    };
                    emitted_failed.insert(out_meta.work_item_id.clone());
                    last_states.insert(
                        out_meta.work_item_id.clone(),
                        WorkItemRunState::Failed {
                            message: err.clone(),
                        },
                    );
                    on_event(QueueRunEvent::ItemFailed {
                        work_item_id: out_meta.work_item_id.clone(),
                        message: err,
                        report,
                    });
                }
            }
        }

        // If the server still has this batch waiting behind an earlier job, emit `BatchQueued`
        // once so a re-attached or newly uploaded batch cleanly shows `Queued` instead of
        // remaining stuck in a temporary "Re-attaching..." / "Uploading..." state.
        if status.summary.phase == JobPhase::Queued {
            if !emitted_queued {
                emitted_queued = true;
                on_event(QueueRunEvent::BatchQueued {
                    message: format!("Queued on {server_display_name}"),
                });
            }
        } else {
            emitted_queued = false;
        }

        // Emit state transitions & live step progress: first demote any items that returned
        // from a pre-pass (Vision/LLM) back to `Queued`, then emit the active `Running` item.
        for (id, st) in &status.item_states {
            if *st == WorkItemRunState::Queued
                && matches!(last_states.get(id), Some(WorkItemRunState::Running { .. }))
            {
                last_states.insert(id.clone(), WorkItemRunState::Queued);
                on_event(QueueRunEvent::ItemQueued {
                    work_item_id: id.clone(),
                });
            }
        }
        for (id, st) in &status.item_states {
            if completed_step_ids.contains(id)
                || emitted_failed.contains(id)
                || emitted_cancelled.contains(id)
            {
                continue;
            }
            if last_states.get(id) != Some(st) {
                last_states.insert(id.clone(), st.clone());
                if let WorkItemRunState::Running {
                    step,
                    total,
                    message,
                } = st
                {
                    if *total > 0 {
                        on_event(QueueRunEvent::ItemProgress {
                            work_item_id: id.clone(),
                            step: *step,
                            total: *total,
                            message: message.clone(),
                        });
                    } else {
                        on_event(QueueRunEvent::ItemStatus {
                            work_item_id: id.clone(),
                            message: message.clone(),
                        });
                    }
                }
            }
        }

        if !status.summary.phase.is_active() {
            if all_downloads_ok {
                let mut del_req = poll_agent.delete(&status_url);
                if let Some(tok) = auth_token
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    del_req = del_req.header("Authorization", format!("Bearer {tok}"));
                }
                let _ = del_req.call();
                remove_pending_remote_job(project_root, &job_id);
            }
            if status.summary.phase == JobPhase::Cancelled || cancel_sent {
                on_event(QueueRunEvent::QueueCancelled);
            } else {
                on_event(QueueRunEvent::QueueFinished {
                    completed: completed_count,
                    failed: failed_count,
                });
            }
            return;
        }

        sleep_cancelable(Duration::from_millis(750), cancel);
    }
}

fn collect_remote_item_provenance(
    project_root: &Path,
    steps: &[PlannedStep],
    work_item_id: &str,
    upstream_items: &[crate::project::WorkItem],
) -> Vec<crate::project::ProvenanceBlob> {
    let mut sources: Vec<(String, Option<String>)> = Vec::new();
    let collect_from_step = |step: &PlannedStep, out: &mut Vec<(String, Option<String>)>| {
        for (inp, res) in step
            .item
            .inputs
            .iter()
            .zip(step.resolved_inputs.iter())
            .chain(
                step.item
                    .audio
                    .inputs
                    .iter()
                    .zip(step.audio_resolved_inputs.iter()),
            )
        {
            match inp {
                crate::project::WorkInput::OutputRef { output_id, .. } => {
                    out.push((res.path.clone(), Some(output_id.clone())));
                }
                crate::project::WorkInput::AssetFile { .. }
                | crate::project::WorkInput::WorkItemOutput { .. } => {
                    out.push((res.path.clone(), None));
                }
            }
        }
        if let Some(pf) = &step.item.prompt_file {
            out.push((pf.clone(), None));
        }
    };
    if let Some(step) = steps.iter().find(|s| s.item.id == work_item_id) {
        collect_from_step(step, &mut sources);
    }
    for up in upstream_items {
        sources.push((up.output_path.clone(), None));
        if let Some(up_step) = steps.iter().find(|s| s.item.id == up.id) {
            collect_from_step(up_step, &mut sources);
        }
    }
    project::archive_provenance_inputs(project_root, &sources)
}
