//! Managed `llama-server` process lifecycle and OpenAI-compatible prompt expansion client.

use serde::Serialize;
use std::collections::HashMap;
use std::io::{BufRead, BufReader};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::hf::cache::resolve_cached_gguf_path;
use crate::project::{LocalLlmConfig, WorkInput, WorkItem};
use crate::queue::PlannedStep;

use super::guides::{
    audio_expansion_response_format, build_audio_expansion_messages,
    build_expansion_messages_with_context, expansion_response_format,
    parse_audio_chat_completion_body, parse_chat_completion_body,
};
use super::{ExpandedPromptResult, ExpansionEvent, ExpansionFailure};

/// RAII wrapper around a spawned `llama-server` (or supervisor) child process.
/// Guarantees the process is killed and reaped on drop so GPU VRAM is always freed.
/// Also watches `cancel` in the background so cancelling a queue terminates `llama-server`
/// immediately even while an HTTP completion request is in flight.
pub(crate) struct ManagedServer {
    child: Arc<Mutex<Child>>,
    is_supervised: bool,
    stderr_log: Arc<Mutex<Vec<String>>>,
    watcher_stop: Arc<AtomicBool>,
}

impl ManagedServer {
    pub(crate) fn stderr_tail(&self) -> String {
        let Ok(lines) = self.stderr_log.lock() else {
            return String::new();
        };
        let start = lines.len().saturating_sub(40);
        lines[start..].join("\n")
    }

    pub(crate) fn try_wait(&self) -> std::io::Result<Option<std::process::ExitStatus>> {
        let mut ch = self
            .child
            .lock()
            .map_err(|_| std::io::Error::other("llama-server child mutex poisoned"))?;
        ch.try_wait()
    }

    pub(crate) fn shutdown(&mut self) {
        self.watcher_stop.store(true, Ordering::Relaxed);
        let Ok(mut ch) = self.child.lock() else {
            return;
        };
        // Closing stdin notifies `worker/supervise.py` immediately to terminate the child group.
        drop(ch.stdin.take());
        if !self.is_supervised {
            let _ = ch.kill();
            let _ = ch.wait();
            return;
        }
        // Wait up to 3.0s (> supervise.py's ~1.2s SIGTERM grace window) before hard-killing the
        // supervisor so `llama-server` in its own session is never orphaned holding GPU VRAM.
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if let Ok(Some(_)) = ch.try_wait() {
                return;
            }
            std::thread::sleep(Duration::from_millis(30));
        }
        let _ = ch.kill();
        let _ = ch.wait();
    }
}

impl Drop for ManagedServer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

pub(crate) enum PostError {
    Cancelled,
    Transport(String),
}

/// Sends an HTTP JSON POST request on a helper thread while polling `cancel` every 50 ms so
/// cancelling a queue or on-demand LLM action unblocks immediately instead of waiting for
/// `request_timeout_secs`.
pub(crate) fn post_json_cancellable(
    url: String,
    req_json: String,
    timeout_secs: u64,
    cancel: &Arc<AtomicBool>,
) -> Result<(u16, String), PostError> {
    if cancel.load(Ordering::Relaxed) {
        return Err(PostError::Cancelled);
    }

    let clamped_timeout = timeout_secs.clamp(10, 600);
    let (tx, rx) = std::sync::mpsc::channel::<Result<(u16, String), String>>();
    std::thread::spawn(move || {
        let agent = ureq::Agent::config_builder()
            .proxy(None)
            .timeout_global(Some(Duration::from_secs(clamped_timeout)))
            .http_status_as_error(false)
            .build()
            .new_agent();
        let outcome = agent
            .post(&url)
            .header("Content-Type", "application/json")
            .send(req_json)
            .map_err(|e| format!("{e}"))
            .and_then(|mut resp| {
                let status = resp.status().as_u16();
                resp.body_mut()
                    .read_to_string()
                    .map(|text| (status, text))
                    .map_err(|e| format!("Failed reading response body: {e}"))
            });
        let _ = tx.send(outcome);
    });

    loop {
        match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(Ok(pair)) => return Ok(pair),
            Ok(Err(err)) => {
                if cancel.load(Ordering::Relaxed) {
                    return Err(PostError::Cancelled);
                }
                return Err(PostError::Transport(err));
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                if cancel.load(Ordering::Relaxed) {
                    return Err(PostError::Cancelled);
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                if cancel.load(Ordering::Relaxed) {
                    return Err(PostError::Cancelled);
                }
                return Err(PostError::Transport(
                    "HTTP request thread disconnected unexpectedly".to_owned(),
                ));
            }
        }
    }
}

fn resolve_supervisor_script() -> Option<PathBuf> {
    let local = PathBuf::from("worker").join("supervise.py");
    if local.is_file() {
        return Some(local);
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1).take(4) {
            let candidate = ancestor.join("worker").join("supervise.py");
            if candidate.is_file() {
                return Some(candidate);
            }
            let resources = ancestor
                .join("Resources")
                .join("worker")
                .join("supervise.py");
            if resources.is_file() {
                return Some(resources);
            }
        }
    }
    None
}

pub(crate) fn pick_free_loopback_port() -> Result<u16, String> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .map_err(|e| format!("failed to allocate loopback port for llama-server: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("failed reading allocated port: {e}"))?
        .port();
    Ok(port)
}

pub(crate) fn spawn_llama_server(
    cfg: &LocalLlmConfig,
    hf_hub_dir: &Path,
    hf_token: Option<&str>,
    port: u16,
    mmproj: Option<&Path>,
    cancel: &Arc<AtomicBool>,
) -> Result<ManagedServer, ExpansionFailure> {
    let server_bin = if cfg.server_bin.trim().is_empty() {
        "llama-server"
    } else {
        cfg.server_bin.trim()
    };

    let mut llama_args: Vec<String> = Vec::new();
    let mut using_hf_repo = false;
    if let Some(gguf_path) =
        resolve_cached_gguf_path(hf_hub_dir, &cfg.model_id, cfg.gguf_file.as_deref())
    {
        llama_args.push("-m".to_owned());
        llama_args.push(gguf_path.display().to_string());
    } else {
        let model_id = cfg.model_id.trim();
        if model_id.is_empty() {
            return Err(ExpansionFailure {
                summary: "Local LLM model is not configured".to_owned(),
                details: "Open System Config -> Local LLM and select an installed GGUF model (such as Qwen3-8B-GGUF) before enabling prompt expansion.".to_owned(),
                exit_code: None,
            });
        }
        let hf_spec = match cfg
            .gguf_file
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(file) => format!("{model_id}:{file}"),
            None => model_id.to_owned(),
        };
        llama_args.push("--hf-repo".to_owned());
        llama_args.push(hf_spec);
        using_hf_repo = true;
    }

    llama_args.extend([
        "--host".to_owned(),
        "127.0.0.1".to_owned(),
        "--port".to_owned(),
        port.to_string(),
        "-c".to_owned(),
        cfg.ctx_size.max(512).to_string(),
        "-ngl".to_owned(),
        if cfg.gpu_layers.trim().is_empty() {
            "auto".to_owned()
        } else {
            cfg.gpu_layers.trim().to_owned()
        },
    ]);
    if let Some(mmproj_path) = mmproj {
        llama_args.push("--mmproj".to_owned());
        llama_args.push(mmproj_path.display().to_string());
        // Cap dynamic-resolution ViT tokens so high-res reference images never overflow `-c`.
        let has_img_cap = cfg
            .extra_args
            .iter()
            .any(|a| a.trim().starts_with("--image-max-tokens"));
        if !has_img_cap {
            llama_args.push("--image-max-tokens".to_owned());
            llama_args.push("1024".to_owned());
        }
    } else if using_hf_repo {
        // Avoid auto-loading an unneeded vision projector during text-only prompt expansion.
        llama_args.push("--no-mmproj".to_owned());
    }
    for extra in &cfg.extra_args {
        if !extra.trim().is_empty() {
            llama_args.push(extra.trim().to_owned());
        }
    }

    // Wrap via `worker/supervise.py` when present so llama-server is guaranteed to exit
    // if `ligma` itself is killed (including SIGKILL).
    let resolved_server_bin = crate::deps::resolve_executable_path(server_bin);
    let (mut cmd, is_supervised) = if let Some(sup) = resolve_supervisor_script() {
        let py = crate::worker::resolve_python_bin("");
        let mut c = Command::new(py);
        c.arg("-u").arg(sup).arg("--").arg(&resolved_server_bin);
        c.args(&llama_args);
        (c, true)
    } else {
        let mut c = Command::new(&resolved_server_bin);
        c.args(&llama_args);
        (c, false)
    };
    crate::deps::configure_background_command(&mut cmd);

    cmd.stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    if let Some(tok) = hf_token {
        cmd.env("HF_TOKEN", tok);
    }
    if let Some(hf_home) = hf_hub_dir.parent() {
        cmd.env("HF_HOME", hf_home);
    }

    let mut child = cmd.spawn().map_err(|e| ExpansionFailure {
        summary: format!("Failed to start `{server_bin}`: {e}"),
        details: format!(
            "Command: {} {}\nError: {e}\nMake sure `llama-server` (llama.cpp) is installed and on PATH, or set the binary path in System Config.",
            server_bin,
            llama_args.join(" ")
        ),
        exit_code: None,
    })?;
    crate::worker::raise_child_oom_score_adj(child.id(), 500);

    let stderr_log = Arc::new(Mutex::new(Vec::<String>::new()));
    if let Some(stderr) = child.stderr.take() {
        let log_clone = Arc::clone(&stderr_log);
        std::thread::spawn(move || {
            let reader = BufReader::new(stderr);
            for line in reader.lines().map_while(Result::ok) {
                if let Ok(mut buf) = log_clone.lock() {
                    buf.push(line);
                    if buf.len() > 200 {
                        let drain = buf.len() - 200;
                        buf.drain(0..drain);
                    }
                }
            }
        });
    }

    let child = Arc::new(Mutex::new(child));
    let watcher_stop = Arc::new(AtomicBool::new(false));
    {
        let watch_child = Arc::clone(&child);
        let watch_cancel = Arc::clone(cancel);
        let watch_stop = Arc::clone(&watcher_stop);
        std::thread::spawn(move || {
            while !watch_stop.load(Ordering::Relaxed) {
                if watch_cancel.load(Ordering::Relaxed) {
                    if let Ok(mut ch) = watch_child.lock() {
                        drop(ch.stdin.take());
                        if !is_supervised {
                            let _ = ch.kill();
                        }
                    }
                    return;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        });
    }

    Ok(ManagedServer {
        child,
        is_supervised,
        stderr_log,
        watcher_stop,
    })
}

pub(crate) fn wait_for_health(
    server: &mut ManagedServer,
    port: u16,
    timeout_secs: u64,
    cancel: &Arc<AtomicBool>,
) -> Result<(), ExpansionFailure> {
    let url = format!("http://127.0.0.1:{port}/health");
    let clamped_timeout = timeout_secs.clamp(10, 600);
    let deadline = Instant::now() + Duration::from_secs(clamped_timeout);
    let agent = ureq::Agent::config_builder()
        .proxy(None)
        .timeout_global(Some(Duration::from_secs(1)))
        .http_status_as_error(false)
        .build()
        .new_agent();

    while Instant::now() < deadline {
        if cancel.load(Ordering::Relaxed) {
            return Err(ExpansionFailure {
                summary: "Prompt expansion cancelled while starting llama-server".to_owned(),
                details: String::new(),
                exit_code: None,
            });
        }
        if let Ok(Some(status)) = server.try_wait() {
            if cancel.load(Ordering::Relaxed) {
                return Err(ExpansionFailure {
                    summary: "Prompt expansion cancelled while starting llama-server".to_owned(),
                    details: String::new(),
                    exit_code: None,
                });
            }
            return Err(ExpansionFailure {
                summary: format!(
                    "llama-server exited early during startup (code {:?})",
                    status.code()
                ),
                details: server.stderr_tail(),
                exit_code: status.code(),
            });
        }
        if let Ok(resp) = agent.get(&url).call()
            && resp.status().as_u16() == 200
        {
            if cancel.load(Ordering::Relaxed) {
                return Err(ExpansionFailure {
                    summary: "Prompt expansion cancelled while starting llama-server".to_owned(),
                    details: String::new(),
                    exit_code: None,
                });
            }
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(100));
    }

    Err(ExpansionFailure {
        summary: format!("llama-server did not become ready within {timeout_secs}s"),
        details: server.stderr_tail(),
        exit_code: None,
    })
}

#[derive(Serialize)]
struct ChatTemplateKwargs {
    enable_thinking: bool,
}

#[derive(Serialize)]
struct ChatRequest {
    model: String,
    temperature: f32,
    top_p: f32,
    min_p: f32,
    repeat_penalty: f32,
    max_tokens: u32,
    chat_template_kwargs: ChatTemplateKwargs,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<serde_json::Value>,
    messages: Vec<ChatMessage>,
}

#[derive(Serialize)]
struct ChatMessage {
    role: &'static str,
    content: String,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn post_chat_completion_with_limits(
    port: u16,
    cfg: &LocalLlmConfig,
    system_prompt: String,
    user_prompt: String,
    response_format: Option<serde_json::Value>,
    temperature: f32,
    max_tokens: u32,
    server: &ManagedServer,
    cancel: &Arc<AtomicBool>,
) -> Result<String, ExpansionFailure> {
    let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
    let timeout_secs = cfg.request_timeout_secs.max(15);

    let send_once = |rf: Option<serde_json::Value>| -> Result<(u16, String), ExpansionFailure> {
        let req_body = ChatRequest {
            model: "local".to_owned(),
            temperature,
            top_p: 0.9,
            min_p: 0.05,
            repeat_penalty: 1.05,
            max_tokens: max_tokens.max(64),
            chat_template_kwargs: ChatTemplateKwargs {
                enable_thinking: false,
            },
            response_format: rf,
            messages: vec![
                ChatMessage {
                    role: "system",
                    content: system_prompt.clone(),
                },
                ChatMessage {
                    role: "user",
                    content: user_prompt.clone(),
                },
            ],
        };
        let req_json = serde_json::to_string(&req_body).map_err(|e| ExpansionFailure {
            summary: format!("Failed serializing llama-server chat request: {e}"),
            details: String::new(),
            exit_code: None,
        })?;
        post_json_cancellable(url.clone(), req_json, timeout_secs, cancel).map_err(|e| match e {
            PostError::Cancelled => ExpansionFailure {
                summary: "Prompt expansion cancelled".to_owned(),
                details: String::new(),
                exit_code: None,
            },
            PostError::Transport(msg) => ExpansionFailure {
                summary: format!("llama-server completion request failed: {msg}"),
                details: server.stderr_tail(),
                exit_code: None,
            },
        })
    };

    let has_rf = response_format.is_some();
    let (mut status, mut text) = send_once(response_format)?;
    // Graceful fallback if an older custom `llama-server` build rejects `response_format`.
    if status == 400 && has_rf && !cancel.load(Ordering::Relaxed) {
        let retry = send_once(None)?;
        status = retry.0;
        text = retry.1;
    }
    if cancel.load(Ordering::Relaxed) {
        return Err(ExpansionFailure {
            summary: "Prompt expansion cancelled".to_owned(),
            details: String::new(),
            exit_code: None,
        });
    }
    if !(200..300).contains(&status) {
        return Err(ExpansionFailure {
            summary: format!("llama-server returned HTTP {status}"),
            details: format!(
                "Response body:\n{text}\n\nllama-server stderr:\n{}",
                server.stderr_tail()
            ),
            exit_code: None,
        });
    }
    Ok(text)
}

fn post_chat_completion(
    port: u16,
    cfg: &LocalLlmConfig,
    system_prompt: String,
    user_prompt: String,
    response_format: Option<serde_json::Value>,
    server: &ManagedServer,
    cancel: &Arc<AtomicBool>,
) -> Result<String, ExpansionFailure> {
    post_chat_completion_with_limits(
        port,
        cfg,
        system_prompt,
        user_prompt,
        response_format,
        cfg.temperature,
        cfg.max_tokens.max(64),
        server,
        cancel,
    )
}

fn request_chat_expansion(
    port: u16,
    cfg: &LocalLlmConfig,
    item: &WorkItem,
    project_root: Option<&Path>,
    upstream_prompt: Option<&str>,
    server: &ManagedServer,
    cancel: &Arc<AtomicBool>,
) -> Result<ExpandedPromptResult, ExpansionFailure> {
    let (system_prompt, user_prompt) =
        build_expansion_messages_with_context(item, project_root, upstream_prompt);
    let rf = expansion_response_format(item);
    let has_rf = rf.is_some();
    let resp_text = post_chat_completion(
        port,
        cfg,
        system_prompt.clone(),
        user_prompt.clone(),
        rf,
        server,
        cancel,
    )?;
    match parse_chat_completion_body(item, &resp_text) {
        Ok(res) => Ok(res),
        Err(first_err) if has_rf && !cancel.load(Ordering::Relaxed) => {
            // Some GGUF chat templates clash with `llama-server`'s GBNF `json_schema` grammar
            // (emitting empty or malformed JSON); retry once unconstrained before failing.
            if let Ok(retry_text) =
                post_chat_completion(port, cfg, system_prompt, user_prompt, None, server, cancel)
                && let Ok(res) = parse_chat_completion_body(item, &retry_text)
            {
                return Ok(res);
            }
            if cancel.load(Ordering::Relaxed) {
                return Err(ExpansionFailure {
                    summary: "Prompt expansion cancelled".to_owned(),
                    details: String::new(),
                    exit_code: None,
                });
            }
            Err(ExpansionFailure {
                summary: first_err,
                details: format!(
                    "Response body:\n{resp_text}\n\nllama-server stderr:\n{}",
                    server.stderr_tail()
                ),
                exit_code: None,
            })
        }
        Err(msg) => Err(ExpansionFailure {
            summary: msg,
            details: format!(
                "Response body:\n{resp_text}\n\nllama-server stderr:\n{}",
                server.stderr_tail()
            ),
            exit_code: None,
        }),
    }
}

fn request_audio_chat_expansion(
    port: u16,
    cfg: &LocalLlmConfig,
    item: &WorkItem,
    server: &ManagedServer,
    cancel: &Arc<AtomicBool>,
) -> Result<ExpandedPromptResult, ExpansionFailure> {
    let (system_prompt, user_prompt) = build_audio_expansion_messages(item);
    let rf = audio_expansion_response_format(item);
    let has_rf = rf.is_some();
    let resp_text = post_chat_completion(
        port,
        cfg,
        system_prompt.clone(),
        user_prompt.clone(),
        rf,
        server,
        cancel,
    )?;
    match parse_audio_chat_completion_body(item, &resp_text) {
        Ok(res) => Ok(res),
        Err(first_err) if has_rf && !cancel.load(Ordering::Relaxed) => {
            // Retry once without `response_format` in case the GGUF template clashed with GBNF.
            if let Ok(retry_text) =
                post_chat_completion(port, cfg, system_prompt, user_prompt, None, server, cancel)
                && let Ok(res) = parse_audio_chat_completion_body(item, &retry_text)
            {
                return Ok(res);
            }
            if cancel.load(Ordering::Relaxed) {
                return Err(ExpansionFailure {
                    summary: "Audio prompt expansion cancelled".to_owned(),
                    details: String::new(),
                    exit_code: None,
                });
            }
            Err(ExpansionFailure {
                summary: first_err,
                details: format!(
                    "Response body:\n{resp_text}\n\nllama-server stderr:\n{}",
                    server.stderr_tail()
                ),
                exit_code: None,
            })
        }
        Err(msg) => Err(ExpansionFailure {
            summary: msg,
            details: format!(
                "Response body:\n{resp_text}\n\nllama-server stderr:\n{}",
                server.stderr_tail()
            ),
            exit_code: None,
        }),
    }
}

/// Runs Phase 1 prompt expansion for all steps in `steps` where `item.expand_prompt` or
/// `item.audio.expand_prompt` (for video items with audio enabled) is true:
/// 1. Starts `llama-server` once on loopback.
/// 2. Expands each opted-in work item (injecting upstream Clip N prompts for multi-clip video
///    continuity) and its enabled audio prompt using distilled model contracts.
/// 3. Immediately shuts down `llama-server` (via RAII Drop) so 100% of GPU VRAM is freed
///    before Phase 2 (image/video/audio generation) starts.
pub fn expand_batch_prompts<F>(
    cfg: &LocalLlmConfig,
    hf_hub_dir: &Path,
    hf_token: Option<&str>,
    project_root: Option<&Path>,
    steps: &mut [PlannedStep],
    cancel: &Arc<AtomicBool>,
    mut on_event: F,
) -> Vec<String>
where
    F: FnMut(ExpansionEvent),
{
    // If Local LLM is disabled in System Config, gracefully bypass prompt expansion
    // (rather than blocking with an error) so users can toggle Local LLM off cleanly.
    if !cfg.enabled {
        return Vec::new();
    }

    let primary_indices: Vec<usize> = steps
        .iter()
        .enumerate()
        .filter(|(_, s)| {
            s.skip_unchanged_output.is_none()
                && s.item.needs_prompt_expansion(&cfg.model_id)
                && s.item.adapter.capabilities(&s.item.model_id).uses_prompt
                && (!s.item.composite_prompt().is_empty()
                    || s.item
                        .prompt_file
                        .as_deref()
                        .is_some_and(|pf| !pf.trim().is_empty()))
        })
        .map(|(i, _)| i)
        .collect();

    let audio_indices: Vec<usize> = steps
        .iter()
        .enumerate()
        .filter(|(_, s)| {
            s.skip_unchanged_output.is_none()
                && s.item.kind == crate::project::WorkItemKind::VideoGenerate
                && s.item.audio.enabled
                && s.item
                    .audio
                    .needs_prompt_expansion(&s.item.composite_prompt(), &cfg.model_id)
                && (!s.item.audio.composite_prompt().is_empty()
                    || !s.item.composite_prompt().is_empty())
        })
        .map(|(i, _)| i)
        .collect();

    if primary_indices.is_empty() && audio_indices.is_empty() {
        return Vec::new();
    }

    let mut all_target_indices: Vec<usize> = primary_indices.clone();
    for &idx in &audio_indices {
        if !all_target_indices.contains(&idx) {
            all_target_indices.push(idx);
        }
    }

    let mut failed_ids = Vec::new();

    let port = match pick_free_loopback_port() {
        Ok(p) => p,
        Err(msg) => {
            let failure = ExpansionFailure {
                summary: msg,
                details: String::new(),
                exit_code: None,
            };
            for idx in all_target_indices {
                let id = steps[idx].item.id.clone();
                failed_ids.push(id.clone());
                on_event(ExpansionEvent::Failed {
                    work_item_id: id,
                    failure: failure.clone(),
                });
            }
            return failed_ids;
        }
    };

    let first_target_id = steps[all_target_indices[0]].item.id.clone();
    on_event(ExpansionEvent::Status {
        work_item_id: first_target_id.clone(),
        message: format!("Starting llama-server ({})...", cfg.model_id),
    });

    if cancel.load(Ordering::Relaxed) {
        return Vec::new();
    }

    let mut server = match spawn_llama_server(cfg, hf_hub_dir, hf_token, port, None, cancel) {
        Ok(s) => s,
        Err(failure) => {
            for idx in all_target_indices {
                let id = steps[idx].item.id.clone();
                failed_ids.push(id.clone());
                on_event(ExpansionEvent::Failed {
                    work_item_id: id,
                    failure: failure.clone(),
                });
            }
            return failed_ids;
        }
    };

    if let Err(failure) = wait_for_health(&mut server, port, cfg.startup_timeout_secs, cancel) {
        if cancel.load(Ordering::Relaxed) {
            server.shutdown();
            return failed_ids;
        }
        for idx in all_target_indices {
            let id = steps[idx].item.id.clone();
            failed_ids.push(id.clone());
            on_event(ExpansionEvent::Failed {
                work_item_id: id,
                failure: failure.clone(),
            });
        }
        return failed_ids;
    }

    // Track effective prompt per work item ID (both step ID and canonical source ID) in
    // topological order so chained video clips (Clip N -> Clip N+1) receive Clip N's prompt
    // for lexical continuity even when queued as immutable snapshots.
    let mut prompt_by_id: HashMap<String, String> = HashMap::new();
    for s in steps.iter() {
        let p = s
            .item
            .expanded_prompt
            .as_deref()
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| s.item.composite_prompt());
        prompt_by_id.insert(s.item.id.clone(), p.clone());
        if let Some(src) = s.source_work_item_id.as_ref() {
            prompt_by_id.insert(src.clone(), p);
        }
    }

    // Deduplicate expansions across base + seed variations of the same work item that share
    // an identical expansion fingerprint so `llama-server` runs once per distinct prompt.
    let mut primary_var_cache: HashMap<(String, String), ExpandedPromptResult> = HashMap::new();
    let mut primary_var_failed: HashMap<(String, String), ExpansionFailure> = HashMap::new();
    let mut active_item_id: Option<String> = Some(first_target_id);

    for idx in primary_indices {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let item_id = steps[idx].item.id.clone();
        let fp = steps[idx].item.expansion_fingerprint(&cfg.model_id);
        let dedup_key = steps[idx]
            .variation_of
            .clone()
            .or_else(|| steps[idx].source_work_item_id.clone())
            .map(|src| (src, fp.clone()));
        if let Some(ref key) = dedup_key {
            if let Some(cached) = primary_var_cache.get(key) {
                prompt_by_id.insert(item_id.clone(), cached.prompt.clone());
                if let Some(src) = steps[idx].source_work_item_id.as_ref() {
                    prompt_by_id.insert(src.clone(), cached.prompt.clone());
                }
                steps[idx].item.expanded_prompt = Some(cached.prompt.clone());
                steps[idx].item.expanded_negative_prompt = cached.negative_prompt.clone();
                steps[idx].item.expanded_source_hash = Some(fp);
                continue;
            }
            if let Some(failure) = primary_var_failed.get(key) {
                failed_ids.push(item_id.clone());
                on_event(ExpansionEvent::Failed {
                    work_item_id: item_id,
                    failure: failure.clone(),
                });
                continue;
            }
        }
        let upstream_prompt = if steps[idx].item.kind == crate::project::WorkItemKind::VideoGenerate
        {
            steps[idx]
                .resolved_inputs
                .iter()
                .find_map(|r| {
                    r.from_work_item
                        .as_deref()
                        .and_then(|id| prompt_by_id.get(id))
                        .cloned()
                })
                .or_else(|| {
                    steps[idx].item.inputs.iter().find_map(|inp| match inp {
                        WorkInput::WorkItemOutput { work_item_id, .. } => {
                            prompt_by_id.get(work_item_id).cloned()
                        }
                        _ => None,
                    })
                })
        } else {
            None
        };
        if active_item_id.as_deref() != Some(item_id.as_str())
            && let Some(prev_id) = active_item_id.take()
            && !failed_ids.contains(&prev_id)
        {
            on_event(ExpansionEvent::Queued {
                work_item_id: prev_id,
            });
        }
        active_item_id = Some(item_id.clone());
        on_event(ExpansionEvent::Status {
            work_item_id: item_id.clone(),
            message: "Expanding prompt with local LLM...".to_owned(),
        });

        match request_chat_expansion(
            port,
            cfg,
            &steps[idx].item,
            project_root,
            upstream_prompt.as_deref(),
            &server,
            cancel,
        ) {
            Ok(result) => {
                if let Some(key) = dedup_key {
                    primary_var_cache.insert(key, result.clone());
                }
                prompt_by_id.insert(item_id.clone(), result.prompt.clone());
                if let Some(src) = steps[idx].source_work_item_id.as_ref() {
                    prompt_by_id.insert(src.clone(), result.prompt.clone());
                }
                steps[idx].item.expanded_prompt = Some(result.prompt.clone());
                steps[idx].item.expanded_negative_prompt = result.negative_prompt.clone();
                steps[idx].item.expanded_source_hash = Some(fp);
                on_event(ExpansionEvent::Expanded {
                    work_item_id: item_id.clone(),
                    result,
                });
                on_event(ExpansionEvent::Queued {
                    work_item_id: item_id,
                });
                active_item_id = None;
            }
            Err(failure) => {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                if let Some(key) = dedup_key {
                    primary_var_failed.insert(key, failure.clone());
                }
                failed_ids.push(item_id.clone());
                on_event(ExpansionEvent::Failed {
                    work_item_id: item_id,
                    failure,
                });
                active_item_id = None;
            }
        }
    }

    let mut audio_var_cache: HashMap<(String, String), ExpandedPromptResult> = HashMap::new();
    let mut audio_var_failed: HashMap<(String, String), ExpansionFailure> = HashMap::new();

    for idx in audio_indices {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let item_id = steps[idx].item.id.clone();
        if failed_ids.contains(&item_id) {
            continue;
        }
        let video_ctx = steps[idx].item.composite_prompt();
        let audio_fp = steps[idx]
            .item
            .audio
            .expansion_fingerprint(&video_ctx, &cfg.model_id);
        let dedup_key = steps[idx]
            .variation_of
            .clone()
            .or_else(|| steps[idx].source_work_item_id.clone())
            .map(|src| (src, audio_fp.clone()));
        if let Some(ref key) = dedup_key {
            if let Some(cached) = audio_var_cache.get(key) {
                steps[idx].item.audio.expanded_prompt = Some(cached.prompt.clone());
                steps[idx].item.audio.expanded_negative_prompt = cached.negative_prompt.clone();
                steps[idx].item.audio.expanded_source_hash = Some(audio_fp);
                continue;
            }
            if let Some(failure) = audio_var_failed.get(key) {
                failed_ids.push(item_id.clone());
                on_event(ExpansionEvent::Failed {
                    work_item_id: item_id,
                    failure: failure.clone(),
                });
                continue;
            }
        }
        if active_item_id.as_deref() != Some(item_id.as_str())
            && let Some(prev_id) = active_item_id.take()
            && !failed_ids.contains(&prev_id)
        {
            on_event(ExpansionEvent::Queued {
                work_item_id: prev_id,
            });
        }
        active_item_id = Some(item_id.clone());
        on_event(ExpansionEvent::Status {
            work_item_id: item_id.clone(),
            message: "Expanding audio prompt with local LLM...".to_owned(),
        });

        match request_audio_chat_expansion(port, cfg, &steps[idx].item, &server, cancel) {
            Ok(result) => {
                if let Some(key) = dedup_key {
                    audio_var_cache.insert(key, result.clone());
                }
                steps[idx].item.audio.expanded_prompt = Some(result.prompt.clone());
                steps[idx].item.audio.expanded_negative_prompt = result.negative_prompt.clone();
                steps[idx].item.audio.expanded_source_hash = Some(audio_fp);
                on_event(ExpansionEvent::AudioExpanded {
                    work_item_id: item_id.clone(),
                    result,
                });
                on_event(ExpansionEvent::Queued {
                    work_item_id: item_id,
                });
                active_item_id = None;
            }
            Err(failure) => {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                if let Some(key) = dedup_key {
                    audio_var_failed.insert(key, failure.clone());
                }
                failed_ids.push(item_id.clone());
                on_event(ExpansionEvent::Failed {
                    work_item_id: item_id,
                    failure,
                });
                active_item_id = None;
            }
        }
    }

    if let Some(prev_id) = active_item_id.take()
        && !cancel.load(Ordering::Relaxed)
        && !failed_ids.contains(&prev_id)
    {
        on_event(ExpansionEvent::Queued {
            work_item_id: prev_id,
        });
    }

    server.shutdown();
    failed_ids
}

/// Runs Local LLM prompt expansion on a single video work item's Audio prompt on-demand.
pub fn expand_single_audio_prompt(
    cfg: &LocalLlmConfig,
    hf_hub_dir: &Path,
    hf_token: Option<&str>,
    item: &WorkItem,
    cancel: &Arc<AtomicBool>,
) -> Result<ExpandedPromptResult, ExpansionFailure> {
    if !cfg.enabled || cfg.model_id.trim().is_empty() {
        return Err(ExpansionFailure {
            summary: "Local LLM is not enabled or no GGUF model is selected".to_owned(),
            details:
                "Open System Config -> Local LLM, enable it, and select an installed GGUF model."
                    .to_owned(),
            exit_code: None,
        });
    }
    if item.audio.composite_prompt().trim().is_empty() && item.composite_prompt().trim().is_empty()
    {
        return Err(ExpansionFailure {
            summary: "Audio and video prompts are both empty".to_owned(),
            details:
                "Enter an audio prompt (or a parent video prompt for context) before expanding."
                    .to_owned(),
            exit_code: None,
        });
    }
    if cancel.load(Ordering::Relaxed) {
        return Err(ExpansionFailure {
            summary: "Audio prompt expansion cancelled".to_owned(),
            details: String::new(),
            exit_code: None,
        });
    }
    let port = pick_free_loopback_port().map_err(|msg| ExpansionFailure {
        summary: msg,
        details: String::new(),
        exit_code: None,
    })?;
    let mut server = spawn_llama_server(cfg, hf_hub_dir, hf_token, port, None, cancel)?;
    wait_for_health(&mut server, port, cfg.startup_timeout_secs, cancel)?;
    if cancel.load(Ordering::Relaxed) {
        server.shutdown();
        return Err(ExpansionFailure {
            summary: "Audio prompt expansion cancelled".to_owned(),
            details: String::new(),
            exit_code: None,
        });
    }
    let res = request_audio_chat_expansion(port, cfg, item, &server, cancel);
    server.shutdown();
    res
}

/// Runs Local LLM prompt expansion on a single work item on-demand (outside of a queue run).
pub fn expand_single_work_item_prompt(
    cfg: &LocalLlmConfig,
    hf_hub_dir: &Path,
    hf_token: Option<&str>,
    project_root: Option<&Path>,
    item: &WorkItem,
    cancel: &Arc<AtomicBool>,
) -> Result<ExpandedPromptResult, ExpansionFailure> {
    if !cfg.enabled || cfg.model_id.trim().is_empty() {
        return Err(ExpansionFailure {
            summary: "Local LLM is not enabled or no GGUF model is selected".to_owned(),
            details:
                "Open System Config -> Local LLM, enable it, and select an installed GGUF model."
                    .to_owned(),
            exit_code: None,
        });
    }
    let has_prompt_file = item
        .prompt_file
        .as_deref()
        .is_some_and(|pf| !pf.trim().is_empty());
    if item.composite_prompt().trim().is_empty() && !has_prompt_file {
        return Err(ExpansionFailure {
            summary: "Prompt is empty".to_owned(),
            details: "Enter a base prompt or reference description before expanding.".to_owned(),
            exit_code: None,
        });
    }
    if cancel.load(Ordering::Relaxed) {
        return Err(ExpansionFailure {
            summary: "Prompt expansion cancelled".to_owned(),
            details: String::new(),
            exit_code: None,
        });
    }
    let port = pick_free_loopback_port().map_err(|msg| ExpansionFailure {
        summary: msg,
        details: String::new(),
        exit_code: None,
    })?;
    let mut server = spawn_llama_server(cfg, hf_hub_dir, hf_token, port, None, cancel)?;
    wait_for_health(&mut server, port, cfg.startup_timeout_secs, cancel)?;
    if cancel.load(Ordering::Relaxed) {
        server.shutdown();
        return Err(ExpansionFailure {
            summary: "Prompt expansion cancelled".to_owned(),
            details: String::new(),
            exit_code: None,
        });
    }
    let res = request_chat_expansion(port, cfg, item, project_root, None, &server, cancel);
    server.shutdown();
    res
}

/// Tailored per-shot title/prompt/caption/outfit update returned by `tailor_character_shots_with_llm`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TailoredShotPatch {
    pub id: String,
    pub label: String,
    pub prompt_body: String,
    pub caption_template: String,
    pub outfit_hint: String,
}

fn ensure_tailored_outfit_token(text: &str) -> String {
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed.contains("{outfit}") {
        return trimmed.to_owned();
    }
    if let Some(stem) = trimmed.strip_suffix('.') {
        format!("{stem}, {{outfit}}.")
    } else {
        format!("{trimmed}, {{outfit}}.")
    }
}

fn ensure_tailored_caption_tokens(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let with_trigger = if trimmed.contains("{trigger}") {
        trimmed.to_owned()
    } else {
        format!("{{trigger}}, {trimmed}")
    };
    if with_trigger.contains("{outfit}") {
        with_trigger
    } else {
        format!("{}, {{outfit}}", with_trigger.trim_end_matches(['.', ',']))
    }
}

fn truncate_shot_label(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.chars().count() > 52 {
        let s: String = trimmed.chars().take(51).collect();
        format!("{s}…")
    } else {
        trimmed.to_owned()
    }
}

fn extract_tailor_json_slice(raw: &str) -> &str {
    let cleaned = raw.trim();
    let arr = cleaned.find('[').and_then(|s| {
        cleaned
            .rfind(']')
            .filter(|&e| e >= s)
            .map(|e| (s, &cleaned[s..=e]))
    });
    let obj = cleaned.find('{').and_then(|s| {
        cleaned
            .rfind('}')
            .filter(|&e| e >= s)
            .map(|e| (s, &cleaned[s..=e]))
    });
    match (obj, arr) {
        (Some((os, oslice)), Some((as_, aslice))) => {
            if os < as_ {
                oslice
            } else {
                aslice
            }
        }
        (Some((_, oslice)), None) => oslice,
        (None, Some((_, aslice))) => aslice,
        (None, None) => cleaned,
    }
}

/// JSON Schema `response_format` for chunked Stage 2 shot tailoring.
pub fn tailor_shots_response_format() -> serde_json::Value {
    serde_json::json!({
        "type": "json_schema",
        "json_schema": {
            "name": "tailored_shot_patches",
            "strict": true,
            "schema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "shots": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": false,
                            "properties": {
                                "id": { "type": "string" },
                                "label": { "type": "string" },
                                "prompt_body": { "type": "string" },
                                "caption_template": { "type": "string" },
                                "outfit_hint": { "type": "string" }
                            },
                            "required": ["id", "label", "prompt_body", "caption_template", "outfit_hint"]
                        }
                    }
                },
                "required": ["shots"]
            }
        }
    })
}

/// Parses a Local LLM JSON object `{"shots": [...]}` or bare JSON array of
/// `{id, label, prompt_body, caption_template, outfit_hint}` patches.
pub fn parse_tailored_shots_json(raw: &str) -> Result<Vec<TailoredShotPatch>, String> {
    let cleaned = super::guides::clean_llm_output(raw);
    let slice = extract_tailor_json_slice(&cleaned);
    let val: serde_json::Value = serde_json::from_str(slice)
        .map_err(|e| format!("Invalid JSON array from Local LLM: {e}"))?;
    let arr = val
        .as_array()
        .or_else(|| val.get("shots").and_then(|v| v.as_array()))
        .ok_or_else(|| "Expected a JSON object with `shots` array or a JSON array".to_owned())?;
    let mut out = Vec::with_capacity(arr.len());
    for entry in arr {
        let Some(id) = entry.get("id").and_then(|v| v.as_str()).map(str::trim) else {
            continue;
        };
        if id.is_empty() {
            continue;
        }
        let label = entry
            .get("label")
            .and_then(|v| v.as_str())
            .map(truncate_shot_label)
            .unwrap_or_default();
        let raw_body = entry
            .get("prompt_body")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        let prompt_body = ensure_tailored_outfit_token(raw_body);
        let raw_caption = entry
            .get("caption_template")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        let caption_template = ensure_tailored_caption_tokens(raw_caption);
        let outfit_hint = entry
            .get("outfit_hint")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_owned();
        if !prompt_body.is_empty() {
            out.push(TailoredShotPatch {
                id: id.to_owned(),
                label,
                prompt_body,
                caption_template,
                outfit_hint,
            });
        }
    }
    if out.is_empty() {
        return Err("Local LLM returned zero usable shot patches".to_owned());
    }
    Ok(out)
}

/// Builds `(system, user)` messages for one chunk of Stage 2 LLM theme tailoring, preserving
/// framing/yaw balance, rewriting concise shot titles (`label`), and strictly respecting
/// active secondary signature concept tags (preventing conflicting garments/footwear and
/// anti-bleed visual description leaks into LoRA captions).
#[allow(clippy::too_many_arguments)]
pub fn build_tailor_character_shots_messages(
    theme: &str,
    domain: crate::project::CharacterDomainPreset,
    keep_signature_outfit: bool,
    class_token: &str,
    identity_summary: &str,
    concept_tags: &[crate::project::CharacterConceptTag],
    chunk: &[crate::project::CharacterShotSpec],
    prior_labels: &[String],
    chunk_index: usize,
    total_chunks: usize,
) -> (String, String) {
    let outfit_rule = if keep_signature_outfit {
        "Set `outfit_hint` to `\"\"` because signature outfit lock is ON, while still placing literal `{outfit}` inside `prompt_body` and `caption_template`."
    } else {
        "Give each shot a distinct, theme-authentic `outfit_hint` starting with `wearing ...`, and place literal `{outfit}` inside BOTH `prompt_body` AND `caption_template`. NEVER hardcode clothing, footwear, or accessories directly inside `prompt_body` or `caption_template` — keep all variable clothing inside `outfit_hint`."
    };

    let concept_rules = if concept_tags.is_empty() {
        String::new()
    } else {
        let tag_lines: Vec<String> = concept_tags
            .iter()
            .map(|t| {
                format!(
                    "- `{}` (category: {}, scope: {})",
                    t.display_name(),
                    t.category().label(),
                    t.scope.short_label()
                )
            })
            .collect();
        format!(
            "\nSignature Concept Tags configured on this character:\n{}\n\
Anti-Conflict & Anti-Bleed Rules for Signature Concept Tags:\n\
- Whenever a shot lists `active_concept_tags`, the app AUTOMATICALLY injects that signature item's visual appearance into the image prompt and its trigger token into the LoRA caption. Therefore:\n\
  1. For shots with `active_concept_tags`, OMIT any competing item of those listed categories from `outfit_hint`, `prompt_body`, AND `caption_template` (for example, if a `footwear` tag is active, do NOT mention shoes, boots, sneakers, loafers, heels, sandals, oxfords, or any footwear anywhere in that shot!).\n\
  2. NEVER write the signature item's physical/visual description or trigger token into `caption_template` or `outfit_hint` (strict anti-bleed).\n\
  3. For `Detail` (`AccessoryDetail`) shots, follow `framing_guidance` strictly so the signature item fills the frame cleanly in a theme-authentic environment while still including `{{outfit}}` and starting `caption_template` with `{{trigger}}, `.\n\
- Whenever a shot lists `contrast_for_concepts` (untagged contrast shot), include a clearly different, theme-authentic item of that category inside `outfit_hint` (when signature outfit lock is OFF) so contrast shots stay distinct from the signature item.",
            tag_lines.join("\n")
        )
    };

    let subject_ctx = {
        let ct = class_token.trim();
        let id_sum = identity_summary.trim();
        match (ct.is_empty(), id_sum.is_empty()) {
            (true, true) => String::new(),
            (false, true) => format!("Character class: {ct}.\n"),
            (true, false) => format!(
                "Character context (for theme coherence only — NEVER repeat immutable traits in `caption_template`): {id_sum}.\n"
            ),
            (false, false) => format!(
                "Character class: {ct}. Character context (for theme coherence only — NEVER repeat immutable traits in `caption_template`): {id_sum}.\n"
            ),
        }
    };

    let system_msg = format!(
        "You are a cinematographer and LoRA dataset designer authoring a brand-new Stage 2 character training shot list from scratch for the theme/concept: \"{theme}\" (visual style: {}).\n\
{subject_ctx}\
Return a JSON object `{{\"shots\": [...]}}` containing EVERY requested slot with exact keys: \"id\", \"label\", \"prompt_body\", \"caption_template\", \"outfit_hint\".\n\
Rules:\n\
- Author every shot completely fresh for \"{theme}\" — vary environments, lighting moods, camera angles, expressions, and poses across all slots so every shot feels distinct and authentic to the theme.\n\
- Preserve every shot's exact `id`, framing scale (`Close-Up`, `Portrait`, `Waist-Up`, `Profile`, `Full-Body`, `Expression`, `Lighting`, `Action`, or `Detail`), and head/camera yaw orientation (`front`, `three_quarter_left`, `three_quarter_right`, `profile_left`, `profile_right`).\n\
- Write `label` as a fresh, concise 2–5 word title reflecting the tailored scene/theme and framing or angle (e.g. `Noir Alley 3/4 Right`, `Neon Rain Close-Up`, `Full-Body Rooftop Stride`, `Cobblestone Footwear Detail`).\n\
- {outfit_rule}\n\
- Start `caption_template` with `{{trigger}}, ` and describe ONLY variable scene, framing, yaw, expression, pose, `{{outfit}}`, environment, and lighting details (NEVER describe immutable face/eye/hair/skin traits).{concept_rules}\n\
- Output ONLY the raw JSON object (no markdown fences, no commentary).",
        domain.label()
    );

    let compact_in: Vec<serde_json::Value> = chunk
        .iter()
        .map(|s| {
            let mut active_tags: Vec<String> = Vec::new();
            let mut contrast_cats: Vec<String> = Vec::new();
            let mut detail_cat: Option<crate::project::ConceptCategory> = None;
            for tag in concept_tags {
                let is_active = s.concept_tag_ids.iter().any(|id| id == &tag.id);
                if is_active {
                    if detail_cat.is_none() {
                        detail_cat = Some(tag.category());
                    }
                    active_tags.push(format!(
                        "{} ({})",
                        tag.display_name(),
                        tag.category().label()
                    ));
                } else if tag.scope.matches_shot(s) {
                    let cat_lbl = tag.category().label().to_owned();
                    if !contrast_cats.contains(&cat_lbl) {
                        contrast_cats.push(cat_lbl);
                    }
                }
            }
            let mut obj = serde_json::json!({
                "id": s.id,
                "category": s.category.short_label(),
                "expected_yaw": s.expected_yaw,
                "aspect": format!("{}x{}", s.width, s.height),
            });
            if s.category == crate::project::CharacterShotCategory::AccessoryDetail {
                let guidance = match detail_cat.unwrap_or(crate::project::ConceptCategory::Footwear)
                {
                    crate::project::ConceptCategory::Footwear => {
                        "Tight lower-body / knee-down close-up framing the character's feet and lower legs standing or stepping on a theme-authentic ground surface so the signature footwear fills the frame sharply (face out of frame)."
                    }
                    crate::project::ConceptCategory::Outerwear
                    | crate::project::ConceptCategory::Bag => {
                        "Tight waist-to-shoulder detail shot framing the character's torso so the signature garment/bag cut, material, and hardware are clearly visible."
                    }
                    crate::project::ConceptCategory::Bottomwear => {
                        "Tight waist-to-ankle lower-body shot framing the character's silhouette and fabric drape clearly."
                    }
                    _ => {
                        "Tight close-up detail framing highlighting the signature accessory prominently in sharp focus."
                    }
                };
                obj["framing_guidance"] = serde_json::json!(guidance);
            } else if !s.prompt_body.trim().is_empty() {
                obj["current_prompt_body"] = serde_json::json!(s.prompt_body);
            }
            if !active_tags.is_empty() {
                obj["active_concept_tags"] = serde_json::json!(active_tags);
            }
            if !contrast_cats.is_empty() {
                obj["contrast_for_concepts"] = serde_json::json!(contrast_cats);
            }
            obj
        })
        .collect();

    let avoid_note = if prior_labels.is_empty() {
        String::new()
    } else {
        format!(
            "\nPreviously generated titles in earlier chunks (avoid repeating these scenes/titles): {}\n",
            prior_labels.join(", ")
        )
    };

    let user_msg = format!(
        "Chunk {}/{total_chunks} ({} slots). Author a completely fresh, unique set of shots for theme \"{theme}\" with tailored `label` titles matching every slot's exact `id`, `category`, `expected_yaw`, and concept rules:{avoid_note}\n{}",
        chunk_index + 1,
        chunk.len(),
        serde_json::to_string(&compact_in).unwrap_or_default()
    );
    (system_msg, user_msg)
}

/// Runs Local LLM once to rewrite Stage 2 shot titles, environments, lighting, and outfits for a
/// custom theme while strictly preserving each shot's framing scale, camera yaw, `{trigger}`/`{outfit}`
/// tokens, and active signature concept anti-conflict / anti-bleed separation.
#[allow(clippy::too_many_arguments)]
pub fn tailor_character_shots_with_llm(
    cfg: &LocalLlmConfig,
    hf_hub_dir: &Path,
    hf_token: Option<&str>,
    theme: &str,
    domain: crate::project::CharacterDomainPreset,
    keep_signature_outfit: bool,
    class_token: &str,
    identity_summary: &str,
    concept_tags: &[crate::project::CharacterConceptTag],
    shots: &[crate::project::CharacterShotSpec],
    cancel: &Arc<AtomicBool>,
) -> Result<Vec<TailoredShotPatch>, ExpansionFailure> {
    if !cfg.enabled || cfg.model_id.trim().is_empty() {
        return Err(ExpansionFailure {
            summary: "Local LLM is not enabled or no GGUF model is selected".to_owned(),
            details:
                "Open System Config -> Local LLM, enable it, and select an installed GGUF model."
                    .to_owned(),
            exit_code: None,
        });
    }
    let effective_theme = {
        let trimmed = theme.trim();
        if !trimmed.is_empty() {
            trimmed.to_owned()
        } else if !concept_tags.is_empty() {
            let names: Vec<String> = concept_tags
                .iter()
                .map(|t| {
                    let lbl = t.label.trim();
                    if !lbl.is_empty() {
                        lbl.to_owned()
                    } else {
                        t.display_name()
                    }
                })
                .collect();
            format!(
                "{} scenes highlighting {}",
                domain.label(),
                names.join(", ")
            )
        } else {
            return Err(ExpansionFailure {
                summary: "Theme is empty".to_owned(),
                details: "Enter a genre or setting theme (e.g. '1920s noir detective' or 'cyberpunk neon courier') or add a Signature Concept Tag before rewriting shots.".to_owned(),
                exit_code: None,
            });
        }
    };
    let theme = effective_theme.as_str();
    if shots.is_empty() {
        return Ok(Vec::new());
    }
    if cancel.load(Ordering::Relaxed) {
        return Err(ExpansionFailure {
            summary: "Shot tailoring cancelled".to_owned(),
            details: String::new(),
            exit_code: None,
        });
    }

    let port = pick_free_loopback_port().map_err(|msg| ExpansionFailure {
        summary: msg,
        details: String::new(),
        exit_code: None,
    })?;
    let mut server = spawn_llama_server(cfg, hf_hub_dir, hf_token, port, None, cancel)?;
    if let Err(err) = wait_for_health(&mut server, port, cfg.startup_timeout_secs, cancel) {
        server.shutdown();
        return Err(err);
    }

    let request_chunk = |sub_chunk: &[crate::project::CharacterShotSpec],
                         prior: &[String],
                         c_idx: usize,
                         c_total: usize,
                         server: &ManagedServer|
     -> Result<Vec<TailoredShotPatch>, ExpansionFailure> {
        let (system_msg, user_msg) = build_tailor_character_shots_messages(
            theme,
            domain,
            keep_signature_outfit,
            class_token,
            identity_summary,
            concept_tags,
            sub_chunk,
            prior,
            c_idx,
            c_total,
        );
        let rf = Some(tailor_shots_response_format());
        let resp_text = post_chat_completion_with_limits(
            port,
            cfg,
            system_msg.clone(),
            user_msg.clone(),
            rf,
            0.45,
            cfg.max_tokens.max(2048),
            server,
            cancel,
        )?;
        let parsed: super::guides::ChatResponse =
            serde_json::from_str(&resp_text).map_err(|e| ExpansionFailure {
                summary: format!("Invalid JSON response from llama-server: {e}"),
                details: server.stderr_tail(),
                exit_code: None,
            })?;
        let content = parsed
            .choices
            .into_iter()
            .next()
            .and_then(|c| c.message.content)
            .unwrap_or_default();
        match parse_tailored_shots_json(&content) {
            Ok(p) => Ok(p),
            Err(first_err) if !cancel.load(Ordering::Relaxed) => {
                // Retry once unconstrained if GBNF grammar clashed with the model's chat template.
                let retry_ok = post_chat_completion_with_limits(
                    port,
                    cfg,
                    system_msg,
                    user_msg,
                    None,
                    0.45,
                    cfg.max_tokens.max(2048),
                    server,
                    cancel,
                )
                .ok()
                .and_then(|body| serde_json::from_str::<super::guides::ChatResponse>(&body).ok())
                .and_then(|chat| {
                    chat.choices
                        .into_iter()
                        .next()
                        .and_then(|c| c.message.content)
                })
                .and_then(|c| parse_tailored_shots_json(&c).ok());
                retry_ok.ok_or_else(|| ExpansionFailure {
                    summary: format!("Could not parse tailored shot list: {first_err}"),
                    details: format!("Raw output:\n{content}\n\n{}", server.stderr_tail()),
                    exit_code: None,
                })
            }
            Err(err) => Err(ExpansionFailure {
                summary: format!("Could not parse tailored shot list: {err}"),
                details: format!("Raw output:\n{content}\n\n{}", server.stderr_tail()),
                exit_code: None,
            }),
        }
    };

    const TAILOR_CHUNK_SIZE: usize = 8;
    let total_chunks = shots.len().div_ceil(TAILOR_CHUNK_SIZE).max(1);
    let mut all_patches: Vec<TailoredShotPatch> = Vec::with_capacity(shots.len());
    let mut prior_labels: Vec<String> = Vec::new();

    for (chunk_idx, chunk) in shots.chunks(TAILOR_CHUNK_SIZE).enumerate() {
        if cancel.load(Ordering::Relaxed) {
            server.shutdown();
            return Err(ExpansionFailure {
                summary: "Shot rewrite cancelled".to_owned(),
                details: String::new(),
                exit_code: None,
            });
        }
        let mut chunk_patches =
            match request_chunk(chunk, &prior_labels, chunk_idx, total_chunks, &server) {
                Ok(p) => p,
                Err(err) => {
                    server.shutdown();
                    return Err(err);
                }
            };
        // If the LLM omitted any slot IDs in this chunk, retry ONLY those missing slots once
        // so we never silently fall back to generic defaults.
        let received_ids: std::collections::HashSet<String> =
            chunk_patches.iter().map(|p| p.id.clone()).collect();
        let missing: Vec<crate::project::CharacterShotSpec> = chunk
            .iter()
            .filter(|s| !received_ids.contains(&s.id))
            .cloned()
            .collect();
        if !missing.is_empty() && !cancel.load(Ordering::Relaxed) {
            let extra_prior: Vec<String> = prior_labels
                .iter()
                .cloned()
                .chain(
                    chunk_patches
                        .iter()
                        .map(|p| p.label.trim().to_owned())
                        .filter(|l| !l.is_empty()),
                )
                .collect();
            if let Ok(recovered) =
                request_chunk(&missing, &extra_prior, chunk_idx, total_chunks, &server)
            {
                chunk_patches.extend(recovered);
            }
        }
        for p in &chunk_patches {
            if !p.label.trim().is_empty() {
                prior_labels.push(p.label.trim().to_owned());
            }
        }
        all_patches.extend(chunk_patches);
    }

    server.shutdown();

    // Guarantee every planned slot received a tailored LLM shot (zero silent generic fallbacks).
    let got_ids: std::collections::HashSet<&str> =
        all_patches.iter().map(|p| p.id.as_str()).collect();
    let still_missing: Vec<&str> = shots
        .iter()
        .map(|s| s.id.as_str())
        .filter(|id| !got_ids.contains(id))
        .collect();
    if !still_missing.is_empty() {
        return Err(ExpansionFailure {
            summary: format!(
                "Local LLM omitted {} shot slot(s) after retry ({})",
                still_missing.len(),
                still_missing.join(", ")
            ),
            details: "Try raising Local LLM Max Tokens in System Config or re-running Rewrite All Shots so every slot is uniquely authored without generic defaults.".to_owned(),
            exit_code: None,
        });
    }

    Ok(all_patches)
}
