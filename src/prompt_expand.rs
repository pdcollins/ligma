//! Local LLM prompt expansion via `llama-server` with embedded model prompt guides.
//! Always run `expand_batch_prompts` off the Rune UI thread.

use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::hf::cache::resolve_cached_gguf_path;
use crate::project::{LocalLlmConfig, ModelAdapter, PromptFormat, WorkItem};
use crate::queue::PlannedStep;

/// Embedded prompt-engineering guides packaged directly into the `ligma` binary so
/// prompt expansion works anywhere without relying on external repo files.
pub const GUIDE_GENERAL: &str = include_str!("../docs/context/prompt-engineering.md");
pub const GUIDE_IDEOGRAM_JSON: &str = include_str!("../docs/context/ideogram-4.6-json.md");
pub const GUIDE_WAN22: &str = include_str!("../docs/context/wan22-prompting.md");

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpandedPromptResult {
    pub prompt: String,
    pub negative_prompt: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpansionFailure {
    pub summary: String,
    pub details: String,
    pub exit_code: Option<i32>,
}

/// Builds the `(system_prompt, user_message)` pair sent to `llama-server` for a work item,
/// embedding the exact model-specific prompting guide packaged into `ligma`.
pub fn build_expansion_messages(item: &WorkItem) -> (String, String) {
    let inputs_desc = if item.inputs.is_empty() {
        "None (text-only generation)".to_owned()
    } else {
        item.inputs
            .iter()
            .map(|inp| match inp {
                crate::project::WorkInput::AssetFile { path, role } => {
                    format!("asset `{path}` ({})", role.label())
                }
                crate::project::WorkInput::WorkItemOutput { work_item_id, role } => {
                    format!("upstream work item `{work_item_id}` ({})", role.label())
                }
                crate::project::WorkInput::OutputRef { output_id, role } => {
                    format!("prior output `{output_id}` ({})", role.label())
                }
            })
            .collect::<Vec<_>>()
            .join(", ")
    };

    let (guide_block, output_contract) = match item.adapter {
        ModelAdapter::Flux2KleinKv => (
            GUIDE_GENERAL,
            "Target model: FLUX.2-klein (image generation / multi-reference editing).\n\
             Follow the FLUX.2-klein rules in the guide: crisp natural prose describing subject, \
             action, lighting, materials, camera framing, and reference consistency. Never include \
             negative prompts, tag spam, or weights like (word:1.3). Preserve all user intent.\n\
             Output ONLY the final expanded prompt text, with no markdown fences, commentary, or preamble.",
        ),
        ModelAdapter::QwenImageEdit => {
            if item.expand_negative_prompt {
                (
                    GUIDE_GENERAL,
                    "Target model: Qwen-Image-Edit-2511 (instruction-driven image editing).\n\
                     Follow the Qwen-Image-Edit rules in the guide: state explicitly what changes and what \
                     must remain unchanged (pose, identity, background, lighting consistency).\n\
                     Also craft a concise negative prompt targeting artifacts to avoid for this edit.\n\
                     Output ONLY a valid JSON object with exactly two string fields: \
                     {\"prompt\": \"...\", \"negative_prompt\": \"...\"} (no markdown fences or commentary).",
                )
            } else {
                (
                    GUIDE_GENERAL,
                    "Target model: Qwen-Image-Edit-2511 (instruction-driven image editing).\n\
                     Follow the Qwen-Image-Edit rules in the guide: state explicitly what changes and what \
                     must remain unchanged (pose, identity, background, lighting consistency).\n\
                     Output ONLY the final expanded edit prompt text, with no markdown fences or preamble.",
                )
            }
        }
        ModelAdapter::Ideogram46 => match item.prompt_format {
            PromptFormat::IdeogramJson => (
                GUIDE_IDEOGRAM_JSON,
                "Target model: Ideogram 4.6 in strict JSON prompt mode.\n\
                 Convert and enrich the user prompt into a valid Ideogram 4.6 JSON object matching \
                 the schema in the guide (0..1000 bbox grid, concrete visual details, exact quoted \
                 typography when text is requested).\n\
                 Output ONLY a single valid JSON object with no markdown code fences or extra text.",
            ),
            PromptFormat::Plain => (
                GUIDE_GENERAL,
                "Target model: Ideogram 4.6 (natural language mode).\n\
                 Follow the Ideogram 4.6 guidance: clean composition, exact quoted text if typography \
                 is requested, vivid lighting and style without keyword spam.\n\
                 Output ONLY the final expanded prompt text, with no markdown fences or preamble.",
            ),
        },
        ModelAdapter::Wan22 => {
            if item.expand_negative_prompt {
                (
                    GUIDE_WAN22,
                    "Target model: Wan 2.2 (video generation: TI2V / I2V / FLF2V).\n\
                     Follow the 4-layer Wan 2.2 prompting formula in the guide: (1) Subject + natural action, \
                     (2) Scene + physics/environment, (3) Camera behavior + lighting, (4) Continuity.\n\
                     Respect locked-off/static camera constraints if the user mentions them.\n\
                     Also craft a focused negative prompt tailored to the desired video prompt.\n\
                     Output ONLY a valid JSON object with exactly two string fields: \
                     {\"prompt\": \"...\", \"negative_prompt\": \"...\"} (no markdown fences or commentary).",
                )
            } else {
                (
                    GUIDE_WAN22,
                    "Target model: Wan 2.2 (video generation: TI2V / I2V / FLF2V).\n\
                     Follow the 4-layer Wan 2.2 prompting formula in the guide: (1) Subject + natural action, \
                     (2) Scene + physics/environment, (3) Camera behavior + lighting, (4) Continuity.\n\
                     Respect locked-off/static camera constraints if the user mentions them.\n\
                     Output ONLY the final expanded positive prompt text, with no markdown fences or commentary.",
                )
            }
        }
        ModelAdapter::VideoConcat | ModelAdapter::Mock => (
            GUIDE_GENERAL,
            "Refine and clarify the user's prompt concisely while preserving all original intent.\n\
             Output ONLY the expanded prompt text with no markdown fences or commentary.",
        ),
    };

    let system = format!(
        "You are ligma's local prompt refinement assistant. Your job is to review, refine, and \
         expand the user's prompt for the specific target model while faithfully preserving their \
         intent, subjects, and constraints.\n\n\
         {output_contract}\n\n\
         === MODEL PROMPTING GUIDE ===\n\
         {guide_block}"
    );

    let composite = item.composite_prompt();
    let mut user = format!(
        "Target model ID: {}\nResolution: {}x{}\nInputs: {}\n\nUser prompt:\n{}",
        item.model_id, item.tuning.width, item.tuning.height, inputs_desc, composite
    );
    if !item.negative_prompt.trim().is_empty() {
        user.push_str("\n\nUser negative prompt:\n");
        user.push_str(item.negative_prompt.trim());
    }
    if !item.description.trim().is_empty() {
        user.push_str("\n\nWork item notes:\n");
        user.push_str(item.description.trim());
    }

    (system, user)
}

/// Strips `<think>...</think>` reasoning blocks emitted by thinking LLMs (e.g., Qwen3/Qwen4)
/// and surrounding markdown code fences so the final prompt is clean.
pub fn clean_llm_output(raw: &str) -> String {
    let mut text = raw.trim().to_owned();

    // Strip all `<think>...</think>` segments (case-insensitive).
    loop {
        let lower = text.to_ascii_lowercase();
        let Some(start) = lower.find("<think>") else {
            break;
        };
        if let Some(rel_end) = lower[start..].find("</think>") {
            let end = start + rel_end + "</think>".len();
            text.replace_range(start..end, "");
        } else {
            // Unclosed think block — drop everything from `<think>` onward if prefix exists,
            // otherwise remove only the tag itself.
            if start > 0 {
                text.truncate(start);
            } else {
                text.replace_range(start..start + "<think>".len(), "");
            }
            break;
        }
    }

    let trimmed = text.trim();
    // Strip wrapping markdown ```json ... ``` or ``` ... ``` fences if present.
    if let Some(rest) = trimmed.strip_prefix("```") {
        let body = match rest.find('\n') {
            Some(nl) => &rest[nl + 1..],
            None => rest,
        };
        if let Some(inner) = body.strip_suffix("```") {
            return inner.trim().to_owned();
        }
    }

    trimmed.to_owned()
}

/// Finds the first balanced `{ ... }` JSON object substring inside `text`,
/// respecting JSON string literals and backslash escapes.
pub fn extract_first_json_object(text: &str) -> Option<&str> {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'{' {
            let start = i;
            let mut depth = 0usize;
            let mut in_string = false;
            let mut escape = false;
            let mut j = i;
            while j < bytes.len() {
                let b = bytes[j];
                if in_string {
                    if escape {
                        escape = false;
                    } else if b == b'\\' {
                        escape = true;
                    } else if b == b'"' {
                        in_string = false;
                    }
                } else {
                    match b {
                        b'"' => in_string = true,
                        b'{' => depth += 1,
                        b'}' => {
                            depth = depth.saturating_sub(1);
                            if depth == 0 {
                                return Some(&text[start..=j]);
                            }
                        }
                        _ => {}
                    }
                }
                j += 1;
            }
            return None;
        }
        i += 1;
    }
    None
}

/// Parses and validates the cleaned LLM response for a work item.
pub fn parse_expansion_response(
    item: &WorkItem,
    raw_content: &str,
) -> Result<ExpandedPromptResult, String> {
    let cleaned = clean_llm_output(raw_content);
    if cleaned.is_empty() {
        return Err("local LLM returned an empty prompt expansion".to_owned());
    }

    match item.adapter {
        ModelAdapter::Ideogram46 if item.prompt_format == PromptFormat::IdeogramJson => {
            let json_candidate = extract_first_json_object(&cleaned).unwrap_or(&cleaned);
            let parsed: serde_json::Value = serde_json::from_str(json_candidate).map_err(|e| {
                format!("LLM returned invalid Ideogram 4.6 JSON: {e}\nOutput:\n{cleaned}")
            })?;
            if !parsed.is_object() {
                return Err("LLM returned JSON that is not an object for Ideogram 4.6".to_owned());
            }
            let pretty = serde_json::to_string_pretty(&parsed).unwrap_or(cleaned);
            Ok(ExpandedPromptResult {
                prompt: pretty,
                negative_prompt: None,
            })
        }
        ModelAdapter::Wan22 | ModelAdapter::QwenImageEdit if item.expand_negative_prompt => {
            let json_candidate = extract_first_json_object(&cleaned).unwrap_or(&cleaned);
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(json_candidate)
                && let Some(obj) = val.as_object()
                && let Some(p) = obj.get("prompt").and_then(|v| v.as_str())
                && !p.trim().is_empty()
            {
                let neg = obj
                    .get("negative_prompt")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned);
                return Ok(ExpandedPromptResult {
                    prompt: p.trim().to_owned(),
                    negative_prompt: neg,
                });
            }
            // Fallback: if the model returned plain prose instead of JSON, accept it cleanly.
            Ok(ExpandedPromptResult {
                prompt: cleaned,
                negative_prompt: None,
            })
        }
        _ => Ok(ExpandedPromptResult {
            prompt: cleaned,
            negative_prompt: None,
        }),
    }
}

/// RAII wrapper around a spawned `llama-server` (or supervisor) child process.
/// Guarantees the process is killed and reaped on drop so GPU VRAM is always freed.
struct ManagedServer {
    child: Child,
    stderr_log: Arc<Mutex<Vec<String>>>,
}

impl ManagedServer {
    fn stderr_tail(&self) -> String {
        let Ok(lines) = self.stderr_log.lock() else {
            return String::new();
        };
        let start = lines.len().saturating_sub(40);
        lines[start..].join("\n")
    }

    fn shutdown(&mut self) {
        // Closing stdin notifies `worker/supervise.py` immediately to terminate the child group.
        drop(self.child.stdin.take());
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if let Ok(Some(_)) = self.child.try_wait() {
                return;
            }
            std::thread::sleep(Duration::from_millis(60));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for ManagedServer {
    fn drop(&mut self) {
        self.shutdown();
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
        }
    }
    None
}

fn pick_free_loopback_port() -> Result<u16, String> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .map_err(|e| format!("failed to allocate loopback port for llama-server: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("failed reading allocated port: {e}"))?
        .port();
    Ok(port)
}

fn spawn_llama_server(
    cfg: &LocalLlmConfig,
    hf_hub_dir: &Path,
    hf_token: Option<&str>,
    port: u16,
) -> Result<ManagedServer, ExpansionFailure> {
    let server_bin = if cfg.server_bin.trim().is_empty() {
        "llama-server"
    } else {
        cfg.server_bin.trim()
    };

    let mut llama_args: Vec<String> = Vec::new();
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
                details: "Open System Config -> Local LLM and select an installed GGUF model (such as Qwen4) before enabling prompt expansion.".to_owned(),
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
            "all".to_owned()
        } else {
            cfg.gpu_layers.trim().to_owned()
        },
    ]);
    for extra in &cfg.extra_args {
        if !extra.trim().is_empty() {
            llama_args.push(extra.trim().to_owned());
        }
    }

    // Wrap via `worker/supervise.py` when present so llama-server is guaranteed to exit
    // if `ligma` itself is killed (including SIGKILL).
    let mut cmd = if let Some(sup) = resolve_supervisor_script() {
        let mut c = Command::new("python3");
        c.arg("-u").arg(sup).arg("--").arg(server_bin);
        c.args(&llama_args);
        c
    } else {
        let mut c = Command::new(server_bin);
        c.args(&llama_args);
        c
    };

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

    Ok(ManagedServer { child, stderr_log })
}

fn wait_for_health(
    server: &mut ManagedServer,
    port: u16,
    timeout_secs: u64,
    cancel: &Arc<AtomicBool>,
) -> Result<(), ExpansionFailure> {
    let url = format!("http://127.0.0.1:{port}/health");
    let deadline = Instant::now() + Duration::from_secs(timeout_secs.max(10));
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(2)))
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
        if let Ok(Some(status)) = server.child.try_wait() {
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
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(250));
    }

    Err(ExpansionFailure {
        summary: format!("llama-server did not become ready within {timeout_secs}s"),
        details: server.stderr_tail(),
        exit_code: None,
    })
}

#[derive(Serialize)]
struct ChatRequest {
    model: String,
    temperature: f32,
    max_tokens: u32,
    messages: Vec<ChatMessage>,
}

#[derive(Serialize)]
struct ChatMessage {
    role: &'static str,
    content: String,
}

#[derive(Deserialize)]
struct ChatResponse {
    choices: Vec<ChatChoice>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatChoiceMessage,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct ChatChoiceMessage {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    reasoning_content: Option<String>,
}

/// Parses an OpenAI-compatible `/v1/chat/completions` JSON response from `llama-server`,
/// handling thinking models that emit `reasoning_content` alongside or instead of `content`.
pub fn parse_chat_completion_body(
    item: &WorkItem,
    resp_text: &str,
) -> Result<ExpandedPromptResult, String> {
    let parsed: ChatResponse = serde_json::from_str(resp_text)
        .map_err(|e| format!("Failed parsing llama-server JSON response: {e}"))?;

    let Some(choice) = parsed.choices.into_iter().next() else {
        return Err("llama-server returned no completion choices".to_owned());
    };

    let finish_reason = choice.finish_reason.as_deref().unwrap_or("");
    let content = choice.message.content.unwrap_or_default();
    let reasoning = choice.message.reasoning_content.unwrap_or_default();

    if !clean_llm_output(&content).is_empty() {
        return parse_expansion_response(item, &content);
    }

    // Some thinking models (e.g. Qwen3/Qwen4 on llama-server) emit their JSON or answer
    // inside `reasoning_content` or exhaust `max_tokens` before closing reasoning.
    if !reasoning.trim().is_empty() {
        if let Some(json_obj) = extract_first_json_object(&reasoning)
            && let Ok(res) = parse_expansion_response(item, json_obj)
        {
            return Ok(res);
        }
        if finish_reason == "length" {
            return Err(
                "local LLM exhausted max_tokens during reasoning before producing a final prompt. \
                 Increase Local LLM Max Tokens (e.g. 2048–4096) or Context Size in System Config."
                    .to_owned(),
            );
        }
        if let Ok(res) = parse_expansion_response(item, &reasoning) {
            return Ok(res);
        }
    }

    if finish_reason == "length" {
        Err(
            "local LLM hit max_tokens limit and returned an empty response. \
             Increase Local LLM Max Tokens or Context Size in System Config."
                .to_owned(),
        )
    } else {
        Err("local LLM returned an empty prompt expansion".to_owned())
    }
}

fn request_chat_expansion(
    port: u16,
    cfg: &LocalLlmConfig,
    item: &WorkItem,
    server: &ManagedServer,
) -> Result<ExpandedPromptResult, ExpansionFailure> {
    let (system_prompt, user_prompt) = build_expansion_messages(item);
    let req_body = ChatRequest {
        model: "local".to_owned(),
        temperature: cfg.temperature,
        max_tokens: cfg.max_tokens.max(64),
        messages: vec![
            ChatMessage {
                role: "system",
                content: system_prompt,
            },
            ChatMessage {
                role: "user",
                content: user_prompt,
            },
        ],
    };

    let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(cfg.request_timeout_secs.max(15))))
        .build()
        .new_agent();

    let req_json = serde_json::to_string(&req_body).map_err(|e| ExpansionFailure {
        summary: format!("Failed serializing llama-server chat request: {e}"),
        details: String::new(),
        exit_code: None,
    })?;

    let mut resp = agent
        .post(&url)
        .header("Content-Type", "application/json")
        .send(req_json)
        .map_err(|e| ExpansionFailure {
            summary: format!("llama-server completion request failed: {e}"),
            details: server.stderr_tail(),
            exit_code: None,
        })?;

    let resp_text = resp
        .body_mut()
        .read_to_string()
        .map_err(|e| ExpansionFailure {
            summary: format!("Failed reading llama-server response body: {e}"),
            details: server.stderr_tail(),
            exit_code: None,
        })?;

    parse_chat_completion_body(item, &resp_text).map_err(|msg| ExpansionFailure {
        summary: msg,
        details: format!(
            "Response body:\n{resp_text}\n\nllama-server stderr:\n{}",
            server.stderr_tail()
        ),
        exit_code: None,
    })
}

/// Callback events produced during the Phase 1 local LLM prompt expansion pass.
pub enum ExpansionEvent {
    Status {
        work_item_id: String,
        message: String,
    },
    Expanded {
        work_item_id: String,
        result: ExpandedPromptResult,
    },
    Failed {
        work_item_id: String,
        failure: ExpansionFailure,
    },
}

/// Runs Phase 1 prompt expansion for all steps in `steps` where `item.expand_prompt` is true:
/// 1. Starts `llama-server` once on loopback.
/// 2. Expands each opted-in work item using the packaged model-specific prompt guide.
/// 3. Immediately shuts down `llama-server` (via RAII Drop) so 100% of GPU VRAM is freed
///    before Phase 2 (image/video generation) starts.
///
/// Returns the IDs of any items whose expansion failed so Phase 2 can skip them (and their
/// dependents) while still executing all other independent items.
pub fn expand_batch_prompts<F>(
    cfg: &LocalLlmConfig,
    hf_hub_dir: &Path,
    hf_token: Option<&str>,
    steps: &mut [PlannedStep],
    cancel: &Arc<AtomicBool>,
    mut on_event: F,
) -> Vec<String>
where
    F: FnMut(ExpansionEvent),
{
    let target_indices: Vec<usize> = steps
        .iter()
        .enumerate()
        .filter(|(_, s)| {
            s.skip_unchanged_output.is_none()
                && s.item.needs_prompt_expansion(&cfg.model_id)
                && s.item.adapter.capabilities(&s.item.model_id).uses_prompt
                && !s.item.composite_prompt().is_empty()
        })
        .map(|(i, _)| i)
        .collect();

    if target_indices.is_empty() {
        return Vec::new();
    }

    let mut failed_ids = Vec::new();

    if !cfg.enabled {
        let failure = ExpansionFailure {
            summary: "Prompt expansion is enabled on this work item, but Local LLM is disabled in System Config".to_owned(),
            details: "Open System Config -> Local LLM, toggle Local LLM on, select an installed GGUF model, and re-run the queue (or disable Expand Prompt on this work item).".to_owned(),
            exit_code: None,
        };
        for idx in target_indices {
            let id = steps[idx].item.id.clone();
            failed_ids.push(id.clone());
            on_event(ExpansionEvent::Failed {
                work_item_id: id,
                failure: failure.clone(),
            });
        }
        return failed_ids;
    }

    let port = match pick_free_loopback_port() {
        Ok(p) => p,
        Err(msg) => {
            let failure = ExpansionFailure {
                summary: msg,
                details: String::new(),
                exit_code: None,
            };
            for idx in target_indices {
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

    for &idx in &target_indices {
        on_event(ExpansionEvent::Status {
            work_item_id: steps[idx].item.id.clone(),
            message: format!("Starting llama-server ({})...", cfg.model_id),
        });
    }

    let mut server = match spawn_llama_server(cfg, hf_hub_dir, hf_token, port) {
        Ok(s) => s,
        Err(failure) => {
            for idx in target_indices {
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
        for idx in target_indices {
            let id = steps[idx].item.id.clone();
            failed_ids.push(id.clone());
            on_event(ExpansionEvent::Failed {
                work_item_id: id,
                failure: failure.clone(),
            });
        }
        // `server` drops here and terminates llama-server.
        return failed_ids;
    }

    for idx in target_indices {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let item_id = steps[idx].item.id.clone();
        on_event(ExpansionEvent::Status {
            work_item_id: item_id.clone(),
            message: "Expanding prompt with local LLM...".to_owned(),
        });

        match request_chat_expansion(port, cfg, &steps[idx].item, &server) {
            Ok(result) => {
                steps[idx].item.expanded_prompt = Some(result.prompt.clone());
                if let Some(neg) = &result.negative_prompt {
                    steps[idx].item.expanded_negative_prompt = Some(neg.clone());
                }
                steps[idx].item.expanded_source_hash =
                    Some(steps[idx].item.expansion_fingerprint(&cfg.model_id));
                on_event(ExpansionEvent::Expanded {
                    work_item_id: item_id,
                    result,
                });
            }
            Err(failure) => {
                failed_ids.push(item_id.clone());
                on_event(ExpansionEvent::Failed {
                    work_item_id: item_id,
                    failure,
                });
            }
        }
    }

    // Explicitly shut down llama-server before returning so 100% of VRAM is released
    // prior to starting the diffusion worker.
    server.shutdown();
    failed_ids
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::project::WorkItem;

    #[test]
    fn embeds_prompt_guides_and_builds_model_specific_messages() {
        assert!(!GUIDE_GENERAL.is_empty());
        assert!(!GUIDE_IDEOGRAM_JSON.is_empty());
        assert!(!GUIDE_WAN22.is_empty());

        let flux = WorkItem::new_image("wi-flux", "Flux");
        let (sys, user) = build_expansion_messages(&flux);
        assert!(sys.contains("FLUX.2-klein"));
        assert!(user.contains(&flux.prompt));

        let mut ideo = WorkItem::new_image("wi-ideo", "Ideo");
        ideo.adapter = ModelAdapter::Ideogram46;
        ideo.prompt_format = PromptFormat::IdeogramJson;
        let (sys_ideo, _) = build_expansion_messages(&ideo);
        assert!(sys_ideo.contains("Ideogram 4.6"));
        assert!(sys_ideo.contains("bbox"));

        let wan = WorkItem::new_video("wi-wan", "Wan");
        let (sys_wan, _) = build_expansion_messages(&wan);
        assert!(sys_wan.contains("Wan 2.2"));
    }

    #[test]
    fn cleans_think_tags_and_code_fences() {
        let raw = "<think>let me reason about lighting...</think>\n```json\n{\"prompt\": \"rainy alley\", \"negative_prompt\": \"blurry\"}\n```";
        assert_eq!(
            clean_llm_output(raw),
            "{\"prompt\": \"rainy alley\", \"negative_prompt\": \"blurry\"}"
        );

        let wan = WorkItem::new_video("wi-wan", "Wan");
        let parsed = parse_expansion_response(&wan, raw).unwrap();
        assert_eq!(parsed.prompt, "rainy alley");
        assert_eq!(parsed.negative_prompt.as_deref(), Some("blurry"));
    }

    #[test]
    fn validates_ideogram_json_output() {
        let mut ideo = WorkItem::new_image("wi-ideo", "Ideo");
        ideo.adapter = ModelAdapter::Ideogram46;
        ideo.prompt_format = PromptFormat::IdeogramJson;

        assert!(parse_expansion_response(&ideo, "not valid json").is_err());
        let ok = parse_expansion_response(&ideo, r#"{"scene": "neon diner"}"#).unwrap();
        assert!(ok.prompt.contains("\"scene\""));

        // JSON embedded inside prose should also extract cleanly.
        let prose = "Here is the JSON:\n{\"scene\": \"neon diner\"}\nEnjoy!";
        let ok2 = parse_expansion_response(&ideo, prose).unwrap();
        assert!(ok2.prompt.contains("\"scene\""));
    }

    #[test]
    fn extracts_wan22_json_from_prose_and_reasoning_content() {
        let wan = WorkItem::new_video("wi-wan", "Wan");

        // Prose-wrapped JSON in normal content.
        let body = r#"{
            "choices": [{
                "finish_reason": "stop",
                "message": {
                    "content": "Sure! Here is your Wan 2.2 prompt:\n{\"prompt\": \"Gentle breeze moves hair, locked-off tripod.\", \"negative_prompt\": \"pan, zoom, jitter\"}\n"
                }
            }]
        }"#;
        let parsed = parse_chat_completion_body(&wan, body).unwrap();
        assert_eq!(
            parsed.prompt,
            "Gentle breeze moves hair, locked-off tripod."
        );
        assert_eq!(parsed.negative_prompt.as_deref(), Some("pan, zoom, jitter"));

        // Thinking model puts JSON in `reasoning_content` with empty `content`.
        let reasoning_body = r#"{
            "choices": [{
                "finish_reason": "stop",
                "message": {
                    "content": "",
                    "reasoning_content": "Let me craft the JSON: {\"prompt\": \"Ocean waves crash slowly\", \"negative_prompt\": \"blurry, warp\"}"
                }
            }]
        }"#;
        let parsed2 = parse_chat_completion_body(&wan, reasoning_body).unwrap();
        assert_eq!(parsed2.prompt, "Ocean waves crash slowly");
        assert_eq!(parsed2.negative_prompt.as_deref(), Some("blurry, warp"));

        // Truncated thinking without final output reports actionable max_tokens error.
        let truncated_body = r#"{
            "choices": [{
                "finish_reason": "length",
                "message": {
                    "content": "",
                    "reasoning_content": "Thinking about camera motion and physics..."
                }
            }]
        }"#;
        let err = parse_chat_completion_body(&wan, truncated_body).unwrap_err();
        assert!(err.contains("max_tokens"));
    }
}
