//! Vision LLM (Image-to-Text via `llama-server --mmproj`) reference captioning,
//! recursive multimodal projector discovery, and Phase 0 batch execution.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::hf::cache::resolve_cached_gguf_path;
use crate::project::{ModelAdapter, VisionLlmConfig, WorkItem};
use crate::queue::PlannedStep;

use super::guides::{ChatResponse, clean_llm_output};
use super::server::{
    ManagedServer, PostError, pick_free_loopback_port, post_json_cancellable, spawn_llama_server,
    wait_for_health,
};
use super::{ExpansionFailure, VisionDescribeEvent};

fn collect_mmproj_recursive(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > 4 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_mmproj_recursive(&p, depth + 1, out);
        } else if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
            let lower = name.to_ascii_lowercase();
            if lower.contains("mmproj") && lower.ends_with(".gguf") {
                out.push(p);
            }
        }
    }
}

/// Locates a multimodal projector (`*mmproj*.gguf`) for a Vision GGUF model, recursively
/// scanning Hugging Face cache snapshots and nested subdirectories.
pub fn resolve_cached_mmproj_path(
    hf_hub_dir: &Path,
    model_id: &str,
    explicit: Option<&str>,
) -> Option<PathBuf> {
    let trimmed = model_id.trim();
    let explicit_trimmed = explicit.map(str::trim).filter(|s| !s.is_empty());
    if let Some(raw) = explicit_trimmed {
        let p = PathBuf::from(raw);
        if p.is_absolute() && p.is_file() {
            return Some(p);
        }
    }
    if trimmed.is_empty() {
        return None;
    }
    let direct = Path::new(trimmed);
    let mut search_dirs: Vec<PathBuf> = Vec::new();
    if direct.is_file() {
        if let Some(parent) = direct.parent() {
            search_dirs.push(parent.to_path_buf());
        }
    } else if direct.is_dir() {
        search_dirs.push(direct.to_path_buf());
    } else {
        let folder = crate::hf::cache::repo_cache_dir_name(trimmed).ok()?;
        let snapshots = hf_hub_dir.join(folder).join("snapshots");
        if let Ok(entries) = std::fs::read_dir(&snapshots) {
            for entry in entries.flatten() {
                if entry.path().is_dir() {
                    search_dirs.push(entry.path());
                }
            }
        }
    }

    // Check snapshot-relative explicit `mmproj_file` safely inside each search directory.
    if let Some(raw) = explicit_trimmed
        && let Ok(rel) = crate::bundle::validate_bundle_rel_path(raw)
    {
        for dir in &search_dirs {
            let candidate = dir.join(&rel);
            if candidate.is_file()
                && let (Ok(dc), Ok(cc)) = (
                    std::fs::canonicalize(dir),
                    std::fs::canonicalize(&candidate),
                )
                && cc.starts_with(&dc)
            {
                return Some(candidate);
            }
        }
    }

    let mut candidates: Vec<PathBuf> = Vec::new();
    for dir in search_dirs {
        collect_mmproj_recursive(&dir, 0, &mut candidates);
    }
    candidates.sort_by_key(|p| {
        let lower = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if lower.contains("bf16") {
            0
        } else if lower.contains("f16") {
            1
        } else if lower.contains("q8") {
            2
        } else {
            3
        }
    });
    candidates.into_iter().next()
}

pub(crate) fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 63) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 63) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

pub(crate) fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf: u32 = 0;
    let mut bits: u8 = 0;
    for b in input.bytes() {
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' | b'\n' | b'\r' | b' ' | b'\t' => continue,
            _ => return Err("invalid base64 character".to_owned()),
        };
        buf = (buf << 6) | (val as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
        }
    }
    Ok(out)
}

fn image_file_to_data_uri(path: &Path) -> Result<String, ExpansionFailure> {
    let bytes = std::fs::read(path).map_err(|e| ExpansionFailure {
        summary: format!("Failed to read reference image `{}`: {e}", path.display()),
        details: String::new(),
        exit_code: None,
    })?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("png")
        .to_ascii_lowercase();
    let mime = match ext.as_str() {
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        _ => "image/png",
    };
    Ok(format!("data:{mime};base64,{}", encode_base64(&bytes)))
}

fn vision_anchor_label(
    adapter: ModelAdapter,
    model_id: &str,
    ref_idx: usize,
    role_label: &str,
) -> String {
    let role_lower = role_label.to_ascii_lowercase();
    if role_lower.contains("first") {
        return "First Frame".to_owned();
    }
    if role_lower.contains("last") {
        return "Last Frame".to_owned();
    }
    let model_lower = model_id.to_ascii_lowercase();
    match adapter {
        ModelAdapter::QwenImageEdit => format!("Picture {}", ref_idx + 1),
        ModelAdapter::QwenImage if model_lower.contains("2.1") || model_lower.contains("2_1") => {
            format!("<image{}>", ref_idx + 1)
        }
        ModelAdapter::Flux3Klein | ModelAdapter::Ideogram46 => format!("image {}", ref_idx + 1),
        ModelAdapter::MiniMaxH3 => format!("<Picture {}>", ref_idx + 1),
        _ => format!("Reference {}", ref_idx + 1),
    }
}

/// Builds distilled, target-model-specific & role-aware system + user instructions for the
/// Vision I2T model so generated reference descriptions integrate cleanly downstream.
pub fn build_vision_describe_messages(
    adapter: ModelAdapter,
    model_id: &str,
    ref_idx: usize,
    role_label: &str,
) -> (String, String) {
    let anchor = vision_anchor_label(adapter, model_id, ref_idx, role_label);
    let lower = model_id.to_ascii_lowercase();
    let model_guidance = match adapter {
        ModelAdapter::Flux3Klein => {
            "Target model: FLUX.3 Image Klein (5.6B DiT + Qwen3-VL-4B, full-scene captions & up to 10-ref editing). Describe concrete visual identity in the generative voice: subject appearance, ethnicity/age/hair/clothing, exact materials and colors, pose, lighting direction, spatial layout, and any visible text verbatim in quotes. Avoid buzzwords like 'masterpiece' or '8k'. Keep to 2–3 crisp sentences."
        }
        ModelAdapter::Flux2KleinKv => {
            "Target model: FLUX.2-klein (fast natural-language prose & KV-cached multi-reference editing). Describe concise visual identity: subject appearance, face/hair/fur, exact clothing or materials, pose, colors, lighting quality, and key props. Avoid buzzwords like 'masterpiece' or '8k'. Keep to 1–2 crisp sentences."
        }
        ModelAdapter::Flux2Dev => {
            "Target model: FLUX.2-dev (flagship 32B DiT + Mistral 3 encoder). Describe rich, literal visual identity: subject appearance, face/hair/clothing textures, spatial foreground/background layout, light direction and falloff, colors, and any visible text in quotes. Avoid buzzwords like 'masterpiece' or '8k'. Keep to 2–3 concrete sentences."
        }
        ModelAdapter::Flux1 => {
            "Target model: FLUX.1 / FLUX.1-Kontext (natural-language photographic/artistic prose & surgical editing). Describe concrete visual identity: subject appearance, face/hair/fur/coat, exact clothing or materials, pose, colors, lighting quality, and notable props. Avoid buzzwords like 'masterpiece' or '8k'. Keep to 1–3 crisp sentences."
        }
        ModelAdapter::Ideogram46 => {
            "Target model: Ideogram 4.6 (high-precision layout, styling, and typography). Describe exact subject identity, color palette, surface materials, spatial framing, and transcribe any visible text or logos verbatim in quotes. Keep to 1–3 clear sentences."
        }
        ModelAdapter::QwenImageEdit => {
            "Target model: Qwen-Image-Edit (instruction-driven multi-reference editing). Clearly identify the primary subject(s), distinct clothing/colors/attributes, background elements, visible text, and spatial layout so downstream `Picture N` instructions can anchor unambiguously. Keep to 1–3 concise sentences."
        }
        ModelAdapter::QwenImage if lower.contains("2.1") || lower.contains("2_1") => {
            "Target model: Qwen-Image-2.1 (7B unified synthesis & `<imageN>` multi-reference editing). Clearly identify the primary subject(s), distinct clothing/colors/attributes, background elements, visible text in quotes, and spatial layout so downstream `<imageN>` instructions anchor cleanly. Keep to 1–3 concise sentences."
        }
        ModelAdapter::QwenImage => {
            "Target model: Qwen-Image / Qwen-Image-2512 (20B photoreal synthesis & typography). Describe primary subject(s), surface textures, colors, lighting, spatial layout, and visible text in quotes concisely (1–3 sentences)."
        }
        ModelAdapter::ZImage | ModelAdapter::Sd35 | ModelAdapter::HiDreamI1 => {
            "Target model: modern DiT image synthesis (Z-Image / SD 3.5 / HiDream-I1). Describe the main subject, materials, color palette, lighting direction, framing, and any visible text in crisp, literal natural prose (1–3 sentences)."
        }
        ModelAdapter::Sdxl | ModelAdapter::Sd15 => {
            "Target model: Stable Diffusion (SDXL / SD 1.5, strict CLIP 77-token budget). Front-load subject, medium/style, clothing/colors, and lighting in 1 ultra-compact descriptive sentence (<= 25 words) without tag-soup buzzwords."
        }
        ModelAdapter::Wan22 if lower.contains("a14b") || lower.contains("14b") => {
            "Target model: Wan 2.2 I2V-A14B (27B MoE video synthesis). Describe the subject, exact wardrobe/accessories, tactile textures, environment depth, lighting direction, and camera framing/angle concisely so downstream I2V/FLF2V motion preserves identity and secondary physics accurately. Keep to 2–3 focused sentences."
        }
        ModelAdapter::Wan22 => {
            "Target model: Wan 2.2 video synthesis (4-layer scene/subject/lighting/camera formula). Describe the subject, attire/appearance, environment, lighting mood, and camera framing/angle concisely so downstream I2V motion animates naturally from this keyframe. Keep to 1–2 focused sentences."
        }
        ModelAdapter::HunyuanVideo | ModelAdapter::CogVideoX => {
            "Target model: cinematic video synthesis (HunyuanVideo / CogVideoX). Describe the subject, attire/appearance, environment, lighting mood, and initial camera framing concisely so downstream motion continues naturally from this frame. Keep to 1–2 focused sentences."
        }
        ModelAdapter::MiniMaxH3 => {
            "Target model: MiniMaxAI/MiniMax-H3 (omni-modal video + 32 kHz stereo audio across I2VA/FL2VA/L2VA/Ref2VA). Describe visual style (e.g., live-action cinematic, 3D CG, 2D-animated), initial framing/composition, subject identity (age, hair, clothing, pose, position in frame), key props, environment/lighting, any visible text verbatim in quotes, and implied ambient/Foley acoustic cues in concrete present-tense prose (2–3 sentences) so downstream keyframe alignment or `<Subject N>` definitions stay exact."
        }
        ModelAdapter::LtxVideo => {
            "Target model: Lightricks LTX-2 / LTX-Video. Describe the subject, visible materials, setting, lighting, and camera framing concisely (1–2 sentences) in present-tense visual prose so downstream motion builds naturally from this starting frame."
        }
        ModelAdapter::Bark => {
            "Target model: Suno Bark (expressive speech & narration). Briefly describe the visible speaker/character, mood, and setting in 1–2 sentences to guide spoken narration tone."
        }
        ModelAdapter::MlxAudio
            if lower.contains("music")
                || lower.contains("musicgen")
                || lower.contains("stable-audio")
                || lower.contains("sfx") =>
        {
            "Target model: MLX Audio (Apple Silicon native music & SFX synthesis). Describe the visual scene's implied mood, pacing, acoustic environment, and sound-producing actions in 1–2 concise sentences to guide downstream audio generation."
        }
        ModelAdapter::MlxAudio => {
            "Target model: MLX Audio (Apple Silicon native speech/TTS via Kokoro / Qwen3-TTS / Dia / Chatterbox). Briefly describe the visible speaker/character, mood, and setting in 1–2 sentences to guide natural spoken narration."
        }
        ModelAdapter::StableAudio
        | ModelAdapter::AudioLdm2
        | ModelAdapter::MusicGen
        | ModelAdapter::MmAudio
        | ModelAdapter::HunyuanFoley
        | ModelAdapter::TangoFlux => {
            "Target model: video-aligned audio generation. Describe the visual scene's implied acoustic environment, materials, surfaces, weather, and visible sound-producing actions in 1–2 concise sentences so downstream audio synthesis matches the scene."
        }
        ModelAdapter::VideoConcat
        | ModelAdapter::VideoPostProcess
        | ModelAdapter::LoraTrain
        | ModelAdapter::Story
        | ModelAdapter::Mock => {
            "Describe the main subject, appearance, colors, lighting, and setting in 1–3 clear, concrete sentences."
        }
    };

    let system = format!(
        "You are a precision visual reference captioner for a local AI image/video studio.\n\
         Your job is to inspect a {role_label} image and write a compact visual description used as context for the downstream prompt.\n\
         {model_guidance}\n\
         Rules:\n\
         - Output ONLY the plain description text (no headings, no bullet lists, no markdown fences, no preamble like 'This image shows').\n\
         - Prefix cleanly with `{anchor}: ` followed immediately by concrete visible details.\n\
         - Be faithful strictly to what is visible in the image; do not invent unseen details."
    );
    let user = format!(
        "Analyze this {role_label} image (Reference #{}, label `{anchor}`) and generate the optimal visual description.",
        ref_idx + 1
    );
    (system, user)
}

/// Builds preset-aware Vision LLM captioning messages for a `WorkItemKind::LoraTrain` dataset image.
/// Follows the LoRA captioning rule: describe everything that should remain controllable, while
/// omitting immutable traits bound to the trigger token so the adapter absorbs them cleanly.
pub fn build_lora_caption_messages(lora_cfg: &crate::project::LoraTrainConfig) -> (String, String) {
    use crate::project::LoraTrainPreset;
    let phrase = lora_cfg.effective_trigger_phrase();
    let trigger_ref = if phrase.is_empty() {
        "the subject".to_owned()
    } else {
        phrase.clone()
    };

    let preset_rules = match lora_cfg.preset {
        LoraTrainPreset::Character => format!(
            "Goal: Character / Person LoRA dataset caption.\n\
             - Refer to the person strictly as `{trigger_ref}`.\n\
             - Describe pose, camera framing/angle, facial expression, clothing, accessories, lighting direction/mood, and background setting in 1–2 natural sentences.\n\
             - DO NOT describe immutable facial/body traits (eye color, nose/jaw/face shape, skin tone, natural hair color/texture, freckles, scars, age) so those identity traits bind cleanly to `{trigger_ref}`."
        ),
        LoraTrainPreset::Style => format!(
            "Goal: Art Style / Aesthetic LoRA dataset caption.\n\
             - Describe every literal subject, action, object, setting, and composition in 1–2 concrete sentences.\n\
             - Append `, in {trigger_ref}` cleanly at the end.\n\
             - DO NOT describe the artistic medium, brushwork, color palette, shading technique, or art style name so the entire aesthetic binds cleanly to `{trigger_ref}`."
        ),
        LoraTrainPreset::Object => format!(
            "Goal: Object / Product LoRA dataset caption.\n\
             - Refer to the target item strictly as `{trigger_ref}`.\n\
             - Describe its placement, camera angle, surrounding surfaces, lighting, and background in 1–2 sentences.\n\
             - Omit permanent design/logo details of `{trigger_ref}` so the adapter learns them directly."
        ),
        LoraTrainPreset::Clothing => format!(
            "Goal: Clothing / Outfit LoRA dataset caption.\n\
             - Refer to the target garment strictly as `{trigger_ref}`.\n\
             - Thoroughly describe the wearer's appearance, pose, other clothing items, lighting, and setting in 1–2 sentences.\n\
             - Omit the garment's specific cut, pattern, and fabric details so only `{trigger_ref}` binds to the adapter."
        ),
        LoraTrainPreset::Concept | LoraTrainPreset::Custom => format!(
            "Goal: General LoRA dataset caption.\n\
             - Include `{trigger_ref}` naturally and describe the visible scene, subjects, framing, and details in 1–2 concise natural sentences."
        ),
    };

    let system = format!(
        "You are an expert diffusion LoRA dataset captioner.\n\
         {preset_rules}\n\
         Rules:\n\
         - Output ONLY the plain caption text (no markdown, no quotes around the trigger word, no bullet lists, no 'Reference 1:' prefix, no preamble).\n\
         - Be strictly faithful to what is visible in the image; keep under 55 words."
    );
    let user = "Write the optimal LoRA training caption for this dataset image.".to_owned();
    (system, user)
}

fn ensure_mmproj_for_local_vision(
    cfg: &VisionLlmConfig,
    hf_hub_dir: &Path,
    mmproj: Option<&Path>,
) -> Result<(), ExpansionFailure> {
    if mmproj.is_some() {
        return Ok(());
    }
    let llm_cfg = cfg.as_local_llm_config();
    if resolve_cached_gguf_path(hf_hub_dir, &llm_cfg.model_id, llm_cfg.gguf_file.as_deref())
        .is_some()
    {
        return Err(ExpansionFailure {
            summary: format!(
                "No multimodal projector (*mmproj*.gguf) found for Vision model `{}`",
                cfg.model_id
            ),
            details: "Vision Image-to-Text requires a vision-capable GGUF repo containing a matching `*mmproj*.gguf` projector (e.g., Qwen2.5-VL or Qwen3-VL GGUF), or an explicit `mmproj_file` path in System Config.".to_owned(),
            exit_code: None,
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn request_vision_description(
    port: u16,
    cfg: &VisionLlmConfig,
    image_path: &Path,
    adapter: ModelAdapter,
    model_id: &str,
    ref_idx: usize,
    role_label: &str,
    lora_cfg: Option<&crate::project::LoraTrainConfig>,
    server: &ManagedServer,
    cancel: &Arc<AtomicBool>,
) -> Result<String, ExpansionFailure> {
    let data_uri = image_file_to_data_uri(image_path)?;
    let (system_msg, user_msg) = if let Some(lt) = lora_cfg {
        build_lora_caption_messages(lt)
    } else {
        build_vision_describe_messages(adapter, model_id, ref_idx, role_label)
    };
    let body = serde_json::json!({
        "model": if cfg.model_id.trim().is_empty() { "local-vision-llm" } else { cfg.model_id.trim() },
        "temperature": cfg.temperature,
        "top_p": 0.9,
        "min_p": 0.05,
        "repeat_penalty": 1.05,
        "max_tokens": cfg.max_tokens.max(64),
        "chat_template_kwargs": { "enable_thinking": false },
        "messages": [
            { "role": "system", "content": system_msg },
            {
                "role": "user",
                "content": [
                    { "type": "text", "text": user_msg },
                    { "type": "image_url", "image_url": { "url": data_uri } }
                ]
            }
        ]
    });

    let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
    let req_json = serde_json::to_string(&body).map_err(|e| ExpansionFailure {
        summary: format!("Failed serializing Vision LLM request: {e}"),
        details: String::new(),
        exit_code: None,
    })?;
    let (status, resp_text) = post_json_cancellable(
        url.clone(),
        req_json,
        cfg.request_timeout_secs.max(30),
        cancel,
    )
    .map_err(|e| match e {
        PostError::Cancelled => ExpansionFailure {
            summary: "Reference image description cancelled".to_owned(),
            details: String::new(),
            exit_code: None,
        },
        PostError::Transport(msg) => ExpansionFailure {
            summary: format!("Vision LLM request failed: {msg}"),
            details: format!(
                "URL: {url}\nImage: {}\nError: {msg}\n\nllama-server stderr:\n{}",
                image_path.display(),
                server.stderr_tail()
            ),
            exit_code: None,
        },
    })?;
    if !(200..300).contains(&status) {
        return Err(ExpansionFailure {
            summary: format!("Vision llama-server returned HTTP {status}"),
            details: format!(
                "Response body:\n{resp_text}\n\nllama-server stderr:\n{}",
                server.stderr_tail()
            ),
            exit_code: None,
        });
    }
    let parsed: ChatResponse = serde_json::from_str(&resp_text).map_err(|e| ExpansionFailure {
        summary: format!("Invalid JSON response from Vision llama-server: {e}"),
        details: server.stderr_tail(),
        exit_code: None,
    })?;

    let Some(choice) = parsed.choices.into_iter().next() else {
        return Err(ExpansionFailure {
            summary: "Vision llama-server returned no completion choices".to_owned(),
            details: server.stderr_tail(),
            exit_code: None,
        });
    };
    let finish_reason = choice.finish_reason.as_deref().unwrap_or("");
    let raw_content = choice.message.content.as_deref().unwrap_or("").trim();
    let cleaned = clean_llm_output(raw_content);

    if cleaned.trim().is_empty() {
        let summary = if finish_reason == "length" {
            "Vision LLM exhausted max_tokens during reasoning before producing a description. Increase Vision LLM Max Tokens (e.g. 1024) in System Config.".to_owned()
        } else {
            "Vision LLM returned an empty description".to_owned()
        };
        return Err(ExpansionFailure {
            summary,
            details: format!(
                "Make sure your selected model is a vision-capable GGUF with a matching mmproj file.\n\nllama-server stderr:\n{}",
                server.stderr_tail()
            ),
            exit_code: None,
        });
    }
    Ok(cleaned.trim().to_owned())
}

/// Runs Vision I2T `llama-server` on a single reference image on-demand and shuts it down
/// immediately to free 100% of VRAM. Always run off the UI thread.
#[allow(clippy::too_many_arguments)]
pub fn describe_single_reference_image(
    cfg: &VisionLlmConfig,
    hf_hub_dir: &Path,
    hf_token: Option<&str>,
    image_path: &Path,
    adapter: ModelAdapter,
    model_id: &str,
    ref_idx: usize,
    role_label: &str,
    cancel: &Arc<AtomicBool>,
) -> Result<String, ExpansionFailure> {
    if !cfg.enabled || cfg.model_id.trim().is_empty() {
        return Err(ExpansionFailure {
            summary: "Vision LLM (Image-to-Text) is not enabled or no model is selected".to_owned(),
            details: "Open System Config -> Vision LLM (Image-to-Text), enable it, and select a vision-capable GGUF model.".to_owned(),
            exit_code: None,
        });
    }
    let mmproj = resolve_cached_mmproj_path(hf_hub_dir, &cfg.model_id, cfg.mmproj_file.as_deref());
    ensure_mmproj_for_local_vision(cfg, hf_hub_dir, mmproj.as_deref())?;
    let port = pick_free_loopback_port().map_err(|msg| ExpansionFailure {
        summary: msg,
        details: String::new(),
        exit_code: None,
    })?;
    if cancel.load(Ordering::Relaxed) {
        return Err(ExpansionFailure {
            summary: "Reference image description cancelled".to_owned(),
            details: String::new(),
            exit_code: None,
        });
    }
    let llm_cfg = cfg.as_local_llm_config();
    let mut server = spawn_llama_server(
        &llm_cfg,
        hf_hub_dir,
        hf_token,
        port,
        mmproj.as_deref(),
        cancel,
    )?;
    wait_for_health(&mut server, port, cfg.startup_timeout_secs, cancel)?;
    if cancel.load(Ordering::Relaxed) {
        server.shutdown();
        return Err(ExpansionFailure {
            summary: "Reference image description cancelled".to_owned(),
            details: String::new(),
            exit_code: None,
        });
    }
    let res = request_vision_description(
        port, cfg, image_path, adapter, model_id, ref_idx, role_label, None, &server, cancel,
    );
    server.shutdown();
    res
}

/// Runs Vision I2T `llama-server` on a single LoRA training image using preset-aware
/// captioning instructions (Character, Style, Object, Clothing, Concept, Custom).
#[allow(clippy::too_many_arguments)]
pub fn describe_single_lora_training_image(
    cfg: &VisionLlmConfig,
    hf_hub_dir: &Path,
    hf_token: Option<&str>,
    image_path: &Path,
    lora_cfg: &crate::project::LoraTrainConfig,
    cancel: &Arc<AtomicBool>,
) -> Result<String, ExpansionFailure> {
    if !cfg.enabled || cfg.model_id.trim().is_empty() {
        return Err(ExpansionFailure {
            summary: "Vision LLM (Image-to-Text) is not enabled or no model is selected".to_owned(),
            details: "Open System Config -> Vision LLM (Image-to-Text), enable it, and select a vision-capable GGUF model.".to_owned(),
            exit_code: None,
        });
    }
    let mmproj = resolve_cached_mmproj_path(hf_hub_dir, &cfg.model_id, cfg.mmproj_file.as_deref());
    ensure_mmproj_for_local_vision(cfg, hf_hub_dir, mmproj.as_deref())?;
    let port = pick_free_loopback_port().map_err(|msg| ExpansionFailure {
        summary: msg,
        details: String::new(),
        exit_code: None,
    })?;
    if cancel.load(Ordering::Relaxed) {
        return Err(ExpansionFailure {
            summary: "LoRA dataset captioning cancelled".to_owned(),
            details: String::new(),
            exit_code: None,
        });
    }
    let llm_cfg = cfg.as_local_llm_config();
    let mut server = spawn_llama_server(
        &llm_cfg,
        hf_hub_dir,
        hf_token,
        port,
        mmproj.as_deref(),
        cancel,
    )?;
    wait_for_health(&mut server, port, cfg.startup_timeout_secs, cancel)?;
    if cancel.load(Ordering::Relaxed) {
        server.shutdown();
        return Err(ExpansionFailure {
            summary: "LoRA dataset captioning cancelled".to_owned(),
            details: String::new(),
            exit_code: None,
        });
    }
    let res = request_vision_description(
        port,
        cfg,
        image_path,
        ModelAdapter::LoraTrain,
        "",
        0,
        "Training Image",
        Some(lora_cfg),
        &server,
        cancel,
    );
    server.shutdown();
    res
}

/// Phase 0 of queue execution: if Vision LLM is enabled with `auto_generate_on_queue`,
/// boots Vision `llama-server` once, generates descriptions for any queued item's image
/// references whose description is empty or changed, and shuts `llama-server` down before
/// Phase 1 (prompt expansion) and Phase 2 (diffusion) begin.
#[allow(clippy::too_many_arguments)]
pub fn describe_batch_references<F>(
    cfg: &VisionLlmConfig,
    hf_hub_dir: &Path,
    hf_token: Option<&str>,
    project_root: &Path,
    steps: &mut [PlannedStep],
    cancel: &Arc<AtomicBool>,
    mut on_event: F,
) -> Vec<String>
where
    F: FnMut(VisionDescribeEvent),
{
    if !cfg.enabled || !cfg.auto_generate_on_queue {
        return Vec::new();
    }

    let mut regenerating_ids: std::collections::HashSet<&str> = std::collections::HashSet::new();
    for s in steps.iter().filter(|s| s.skip_unchanged_output.is_none()) {
        regenerating_ids.insert(s.item.id.as_str());
        if let Some(src) = s.source_work_item_id.as_deref() {
            regenerating_ids.insert(src);
        }
    }

    let mut targets: Vec<(usize, usize, PathBuf, String, String)> = Vec::new();
    for (s_idx, step) in steps.iter().enumerate() {
        if step.skip_unchanged_output.is_some()
            || step.character_shot_id.is_some()
            || step.item.kind == crate::project::WorkItemKind::CharacterDataset
            || step.item.kind == crate::project::WorkItemKind::Story
        {
            continue;
        }
        if step.item.kind == crate::project::WorkItemKind::LoraTrain
            && !step.item.tuning.lora_train.auto_caption_with_vision
        {
            continue;
        }
        for (i_idx, inp) in step.item.inputs.iter().enumerate() {
            // Do not read a stale upstream output file on disk when that upstream item is
            // about to be regenerated in Phase 2 of this same batch.
            let resolved_from_regenerating = step
                .resolved_inputs
                .get(i_idx)
                .and_then(|r| r.from_work_item.as_deref())
                .is_some_and(|up| regenerating_ids.contains(up));
            if resolved_from_regenerating {
                continue;
            }
            if let crate::project::WorkInput::WorkItemOutput { work_item_id, .. } = inp
                && regenerating_ids.contains(work_item_id.as_str())
            {
                continue;
            }
            let rel_path = step
                .resolved_inputs
                .get(i_idx)
                .map(|r| r.path.as_str())
                .or(match inp {
                    crate::project::WorkInput::AssetFile { path, .. } => Some(path.as_str()),
                    _ => None,
                });
            let Some(rel) = rel_path else {
                continue;
            };
            let lower = rel.to_ascii_lowercase();
            let is_image = lower.ends_with(".png")
                || lower.ends_with(".jpg")
                || lower.ends_with(".jpeg")
                || lower.ends_with(".webp");
            if !is_image {
                continue;
            }
            let abs = project_root.join(rel);
            let Ok(bytes) = std::fs::read(&abs) else {
                continue;
            };
            let role_label = inp.role().label().to_owned();
            let source_hash = WorkItem::reference_description_fingerprint(
                &bytes,
                &role_label,
                step.item.adapter,
                &cfg.model_id,
            );
            if !step.item.needs_reference_description(i_idx, &source_hash) {
                continue;
            }
            targets.push((s_idx, i_idx, abs, role_label, source_hash));
        }
    }

    if targets.is_empty() {
        return Vec::new();
    }

    let mut failed_ids = Vec::new();
    let mmproj = resolve_cached_mmproj_path(hf_hub_dir, &cfg.model_id, cfg.mmproj_file.as_deref());
    if let Err(failure) = ensure_mmproj_for_local_vision(cfg, hf_hub_dir, mmproj.as_deref()) {
        for (s_idx, _, _, _, _) in targets {
            let id = steps[s_idx].item.id.clone();
            if !failed_ids.contains(&id) {
                failed_ids.push(id.clone());
                on_event(VisionDescribeEvent::Failed {
                    work_item_id: id,
                    failure: failure.clone(),
                });
            }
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
            for (s_idx, _, _, _, _) in targets {
                let id = steps[s_idx].item.id.clone();
                if !failed_ids.contains(&id) {
                    failed_ids.push(id.clone());
                    on_event(VisionDescribeEvent::Failed {
                        work_item_id: id,
                        failure: failure.clone(),
                    });
                }
            }
            return failed_ids;
        }
    };

    if cancel.load(Ordering::Relaxed) {
        return Vec::new();
    }

    let first_target_id = steps[targets[0].0].item.id.clone();
    on_event(VisionDescribeEvent::Status {
        work_item_id: first_target_id.clone(),
        message: format!("Starting Vision llama-server ({})...", cfg.model_id),
    });

    let llm_cfg = cfg.as_local_llm_config();
    let mut server = match spawn_llama_server(
        &llm_cfg,
        hf_hub_dir,
        hf_token,
        port,
        mmproj.as_deref(),
        cancel,
    ) {
        Ok(s) => s,
        Err(failure) => {
            for (s_idx, _, _, _, _) in targets {
                let id = steps[s_idx].item.id.clone();
                if !failed_ids.contains(&id) {
                    failed_ids.push(id.clone());
                    on_event(VisionDescribeEvent::Failed {
                        work_item_id: id,
                        failure: failure.clone(),
                    });
                }
            }
            return failed_ids;
        }
    };

    if let Err(failure) = wait_for_health(&mut server, port, cfg.startup_timeout_secs, cancel) {
        if cancel.load(Ordering::Relaxed) {
            server.shutdown();
            return failed_ids;
        }
        for (s_idx, _, _, _, _) in targets {
            let id = steps[s_idx].item.id.clone();
            if !failed_ids.contains(&id) {
                failed_ids.push(id.clone());
                on_event(VisionDescribeEvent::Failed {
                    work_item_id: id,
                    failure: failure.clone(),
                });
            }
        }
        return failed_ids;
    }

    // Cache generated descriptions by `(abs_path, role_label, adapter_id, source_hash)` so
    // seed variations of the same work item only run Vision LLM once per reference image
    // and share identical reference descriptions across the entire batch.
    let mut desc_cache: std::collections::HashMap<(PathBuf, String, &'static str, String), String> =
        std::collections::HashMap::new();
    let mut failed_cache: std::collections::HashMap<
        (PathBuf, String, &'static str, String),
        ExpansionFailure,
    > = std::collections::HashMap::new();

    let mut active_item_id: Option<String> = Some(first_target_id);

    for (s_idx, i_idx, abs_path, role_label, source_hash) in targets {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let item_id = steps[s_idx].item.id.clone();
        let adapter = steps[s_idx].item.adapter;
        let cache_key = (
            abs_path.clone(),
            role_label.clone(),
            adapter.id(),
            source_hash.clone(),
        );
        if let Some(cached_desc) = desc_cache.get(&cache_key) {
            steps[s_idx].item.set_input_description_with_hash(
                i_idx,
                cached_desc.clone(),
                source_hash.clone(),
            );
            if steps[s_idx].variation_of.is_none() {
                on_event(VisionDescribeEvent::Described {
                    work_item_id: item_id,
                    input_idx: i_idx,
                    description: cached_desc.clone(),
                    source_hash: source_hash.clone(),
                });
            }
            continue;
        }
        if let Some(cached_failure) = failed_cache.get(&cache_key) {
            if !failed_ids.contains(&item_id) {
                failed_ids.push(item_id.clone());
                on_event(VisionDescribeEvent::Failed {
                    work_item_id: item_id,
                    failure: cached_failure.clone(),
                });
            }
            continue;
        }
        if active_item_id.as_deref() != Some(item_id.as_str())
            && let Some(prev_id) = active_item_id.take()
            && !failed_ids.contains(&prev_id)
        {
            on_event(VisionDescribeEvent::Queued {
                work_item_id: prev_id,
            });
        }
        active_item_id = Some(item_id.clone());
        on_event(VisionDescribeEvent::Status {
            work_item_id: item_id.clone(),
            message: format!("Describing reference #{} with Vision LLM...", i_idx + 1),
        });
        let lora_cfg_opt = (steps[s_idx].item.kind == crate::project::WorkItemKind::LoraTrain)
            .then(|| steps[s_idx].item.tuning.lora_train.clone());
        let target_model_id = steps[s_idx].item.model_id.clone();
        match request_vision_description(
            port,
            cfg,
            &abs_path,
            adapter,
            &target_model_id,
            i_idx,
            &role_label,
            lora_cfg_opt.as_ref(),
            &server,
            cancel,
        ) {
            Ok(desc) => {
                desc_cache.insert(cache_key, desc.clone());
                steps[s_idx].item.set_input_description_with_hash(
                    i_idx,
                    desc.clone(),
                    source_hash.clone(),
                );
                on_event(VisionDescribeEvent::Described {
                    work_item_id: item_id,
                    input_idx: i_idx,
                    description: desc,
                    source_hash,
                });
            }
            Err(failure) => {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                failed_cache.insert(cache_key, failure.clone());
                if !failed_ids.contains(&item_id) {
                    failed_ids.push(item_id.clone());
                    on_event(VisionDescribeEvent::Failed {
                        work_item_id: item_id,
                        failure,
                    });
                }
                active_item_id = None;
            }
        }
    }

    if let Some(prev_id) = active_item_id.take()
        && !cancel.load(Ordering::Relaxed)
        && !failed_ids.contains(&prev_id)
    {
        on_event(VisionDescribeEvent::Queued {
            work_item_id: prev_id,
        });
    }

    server.shutdown();
    failed_ids
}

/// Structured result extracted by Vision LLM when analyzing a single Hero Character image.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CharacterHeroAnalysis {
    pub identity_summary: String,
    pub removable_traits: String,
    pub suggested_class_token: String,
    pub detected_domain: crate::project::CharacterDomainPreset,
}

/// Parses a Vision LLM JSON (or fallback prose) response for `analyze_character_hero_image`.
pub fn parse_character_hero_analysis(raw: &str) -> CharacterHeroAnalysis {
    let cleaned = clean_llm_output(raw);
    let json_slice = cleaned
        .find('{')
        .and_then(|start| {
            cleaned
                .rfind('}')
                .filter(|&end| end >= start)
                .map(|end| &cleaned[start..=end])
        })
        .unwrap_or(cleaned.trim());
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(json_slice) {
        let identity_summary = val
            .get("identity_summary")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_owned();
        let removable_traits = val
            .get("removable_traits")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_owned();
        let suggested_class_token = val
            .get("suggested_class_token")
            .and_then(|v| v.as_str())
            .unwrap_or("person")
            .trim()
            .to_owned();
        let dom_str = val
            .get("domain")
            .and_then(|v| v.as_str())
            .unwrap_or("photorealistic")
            .to_ascii_lowercase();
        let detected_domain = if dom_str.contains("anime") || dom_str.contains("illustrat") {
            crate::project::CharacterDomainPreset::Anime
        } else if dom_str.contains("3d") || dom_str.contains("styliz") {
            crate::project::CharacterDomainPreset::Stylized3d
        } else if dom_str.contains("cinema") || dom_str.contains("film") {
            crate::project::CharacterDomainPreset::Cinematic
        } else {
            crate::project::CharacterDomainPreset::Photorealistic
        };
        if !identity_summary.is_empty() {
            return CharacterHeroAnalysis {
                identity_summary,
                removable_traits,
                suggested_class_token: if suggested_class_token.is_empty() {
                    "person".to_owned()
                } else {
                    suggested_class_token
                },
                detected_domain,
            };
        }
    }
    CharacterHeroAnalysis {
        identity_summary: cleaned.trim().to_owned(),
        removable_traits: String::new(),
        suggested_class_token: "person".to_owned(),
        detected_domain: crate::project::CharacterDomainPreset::Photorealistic,
    }
}

fn boot_vision_server(
    cfg: &VisionLlmConfig,
    hf_hub_dir: &Path,
    hf_token: Option<&str>,
    cancel: &Arc<AtomicBool>,
    cancel_label: &str,
) -> Result<(u16, ManagedServer), ExpansionFailure> {
    if !cfg.enabled || cfg.model_id.trim().is_empty() {
        return Err(ExpansionFailure {
            summary: "Vision LLM (Image-to-Text) is not enabled or no model is selected".to_owned(),
            details: "Open System Config -> Vision LLM (Image-to-Text), enable it, and select a vision-capable GGUF model.".to_owned(),
            exit_code: None,
        });
    }
    let mmproj = resolve_cached_mmproj_path(hf_hub_dir, &cfg.model_id, cfg.mmproj_file.as_deref());
    ensure_mmproj_for_local_vision(cfg, hf_hub_dir, mmproj.as_deref())?;
    let port = pick_free_loopback_port().map_err(|msg| ExpansionFailure {
        summary: msg,
        details: String::new(),
        exit_code: None,
    })?;
    if cancel.load(Ordering::Relaxed) {
        return Err(ExpansionFailure {
            summary: format!("{cancel_label} cancelled"),
            details: String::new(),
            exit_code: None,
        });
    }
    let llm_cfg = cfg.as_local_llm_config();
    let mut server = spawn_llama_server(
        &llm_cfg,
        hf_hub_dir,
        hf_token,
        port,
        mmproj.as_deref(),
        cancel,
    )?;
    if let Err(err) = wait_for_health(&mut server, port, cfg.startup_timeout_secs, cancel) {
        server.shutdown();
        return Err(err);
    }
    if cancel.load(Ordering::Relaxed) {
        server.shutdown();
        return Err(ExpansionFailure {
            summary: format!("{cancel_label} cancelled"),
            details: String::new(),
            exit_code: None,
        });
    }
    Ok((port, server))
}

/// Analyzes a single Hero character image via Vision LLM to separate immutable identity traits
/// from removable hero-image traits (clothing/background/lighting) for anti-bleed dataset synthesis.
pub fn analyze_character_hero_image(
    cfg: &VisionLlmConfig,
    hf_hub_dir: &Path,
    hf_token: Option<&str>,
    image_path: &Path,
    cancel: &Arc<AtomicBool>,
) -> Result<CharacterHeroAnalysis, ExpansionFailure> {
    let data_uri = image_file_to_data_uri(image_path)?;
    let (port, mut server) =
        boot_vision_server(cfg, hf_hub_dir, hf_token, cancel, "Character analysis")?;
    let system_msg = "You are a character design analyst preparing a single hero reference image for consistent multi-angle synthetic LoRA dataset generation.\n\
Return ONLY a valid compact JSON object with exactly these 4 string keys:\n\
- \"identity_summary\": concise description of IMMUTABLE traits only (apparent age bracket, build, face shape, eyes, brows, nose, lips, skin tone, freckles/scars, natural hair color/length/texture). Max 35 words. Do NOT mention clothing or background.\n\
- \"removable_traits\": concise list of REMOVABLE traits from this hero photo that should change in new scenes (current outfit/accessories, current background setting, current lighting). Max 25 words.\n\
- \"suggested_class_token\": 1-2 word class noun (e.g. \"woman\", \"man\", \"person\", \"girl\", \"boy\", \"character\", \"robot\", \"cat\").\n\
- \"domain\": one of \"photorealistic\", \"cinematic\", \"stylized_3d\", \"anime\".";
    let body = serde_json::json!({
        "model": if cfg.model_id.trim().is_empty() { "local-vision-llm" } else { cfg.model_id.trim() },
        "temperature": 0.2,
        "top_p": 0.9,
        "max_tokens": cfg.max_tokens.max(256),
        "chat_template_kwargs": { "enable_thinking": false },
        "messages": [
            { "role": "system", "content": system_msg },
            {
                "role": "user",
                "content": [
                    { "type": "text", "text": "Analyze this hero character image and return the 4-key JSON object." },
                    { "type": "image_url", "image_url": { "url": data_uri } }
                ]
            }
        ]
    });

    let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
    let req_json = serde_json::to_string(&body).map_err(|e| {
        server.shutdown();
        ExpansionFailure {
            summary: format!("Failed serializing Vision LLM request: {e}"),
            details: String::new(),
            exit_code: None,
        }
    })?;
    let resp = post_json_cancellable(url, req_json, cfg.request_timeout_secs.max(30), cancel);
    let stderr_tail = server.stderr_tail();
    server.shutdown();

    let (status, resp_text) = resp.map_err(|e| match e {
        PostError::Cancelled => ExpansionFailure {
            summary: "Character analysis cancelled".to_owned(),
            details: String::new(),
            exit_code: None,
        },
        PostError::Transport(msg) => ExpansionFailure {
            summary: format!("Vision LLM request failed: {msg}"),
            details: stderr_tail.clone(),
            exit_code: None,
        },
    })?;
    if !(200..300).contains(&status) {
        return Err(ExpansionFailure {
            summary: format!("Vision llama-server returned HTTP {status}"),
            details: format!("{resp_text}\n\n{stderr_tail}"),
            exit_code: None,
        });
    }
    let parsed: ChatResponse = serde_json::from_str(&resp_text).map_err(|e| ExpansionFailure {
        summary: format!("Invalid JSON response from Vision llama-server: {e}"),
        details: stderr_tail.clone(),
        exit_code: None,
    })?;
    let first_choice = parsed.choices.into_iter().next();
    let finish_reason = first_choice
        .as_ref()
        .and_then(|c| c.finish_reason.clone())
        .unwrap_or_default();
    let raw_content = first_choice
        .and_then(|c| c.message.content)
        .unwrap_or_default();
    let analysis = parse_character_hero_analysis(&raw_content);
    if analysis.identity_summary.trim().is_empty() {
        let hint = if finish_reason.eq_ignore_ascii_case("length") {
            "Vision model hit max_tokens before emitting JSON (try raising Vision LLM Max Tokens)."
        } else {
            "Vision model returned an empty character analysis."
        };
        return Err(ExpansionFailure {
            summary: hint.to_owned(),
            details: stderr_tail,
            exit_code: None,
        });
    }
    Ok(analysis)
}

/// One candidate judgment returned by `judge_character_consistency_batch`.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionConsistencyJudgment {
    pub output_id: String,
    pub score: f32,
    pub note: String,
}

/// Parses a Vision LLM consistency judgment JSON (`{"score": 0.85, "note": "..."}`).
pub fn parse_vision_consistency_judgment(raw: &str) -> Option<(f32, String)> {
    let cleaned = clean_llm_output(raw);
    let json_slice = cleaned
        .find('{')
        .and_then(|start| {
            cleaned
                .rfind('}')
                .filter(|&end| end >= start)
                .map(|end| &cleaned[start..=end])
        })
        .unwrap_or(cleaned.trim());
    let val: serde_json::Value = serde_json::from_str(json_slice).ok()?;
    let score_val = val.get("score")?;
    let raw_score_f64 = score_val.as_f64().or_else(|| {
        score_val
            .as_str()
            .and_then(|s| s.trim().parse::<f64>().ok())
    })?;
    if !raw_score_f64.is_finite() {
        return None;
    }
    let raw_score = raw_score_f64 as f32;
    if !raw_score.is_finite() {
        return None;
    }
    let normalized = if raw_score > 1.0 && raw_score <= 10.0 {
        raw_score / 10.0
    } else if raw_score > 10.0 && raw_score <= 100.0 {
        raw_score / 100.0
    } else {
        raw_score
    }
    .clamp(0.0, 1.0);
    let note = val
        .get("note")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_owned();
    Some((normalized, note))
}

/// Boots Vision LLM once and compares `hero_path` against each `(output_id, candidate_path)`
/// to score character identity consistency (works for stylized, anime, and non-human characters).
pub fn judge_character_consistency_batch(
    cfg: &VisionLlmConfig,
    hf_hub_dir: &Path,
    hf_token: Option<&str>,
    hero_path: &Path,
    candidates: &[(String, PathBuf)],
    cancel: &Arc<AtomicBool>,
) -> Result<Vec<VisionConsistencyJudgment>, ExpansionFailure> {
    if candidates.is_empty() {
        return Ok(Vec::new());
    }
    let hero_uri = image_file_to_data_uri(hero_path)?;
    let (port, mut server) = boot_vision_server(
        cfg,
        hf_hub_dir,
        hf_token,
        cancel,
        "Vision consistency scoring",
    )?;

    let system_msg = "You are a strict character consistency evaluator.\n\
Compare Image 1 (the canonical Hero Reference) and Image 2 (a Candidate Shot).\n\
Ignore intentional differences in pose, camera angle, expression, clothing, lighting, and background.\n\
Rate strictly whether Image 2 depicts the EXACT SAME character identity (face geometry, eyes, nose, jawline, hair color/style, age, species/design).\n\
Return ONLY a compact JSON object: {\"score\": <float 0.00 to 1.00>, \"note\": \"<brief <=12 word reason>\"}.";
    let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
    let mut results = Vec::with_capacity(candidates.len());
    let mut last_error: Option<String> = None;

    for (out_id, cand_path) in candidates {
        if cancel.load(Ordering::Relaxed) {
            server.shutdown();
            return Err(ExpansionFailure {
                summary: "Vision consistency scoring cancelled".to_owned(),
                details: String::new(),
                exit_code: None,
            });
        }
        let cand_uri = match image_file_to_data_uri(cand_path) {
            Ok(uri) => uri,
            Err(err) => {
                last_error = Some(err.summary);
                continue;
            }
        };
        let body = serde_json::json!({
            "model": if cfg.model_id.trim().is_empty() { "local-vision-llm" } else { cfg.model_id.trim() },
            "temperature": 0.0,
            "seed": 42,
            "max_tokens": cfg.max_tokens.max(128),
            "chat_template_kwargs": { "enable_thinking": false },
            "messages": [
                { "role": "system", "content": system_msg },
                {
                    "role": "user",
                    "content": [
                        { "type": "text", "text": "Image 1 (Hero) vs Image 2 (Candidate). Score character identity match:" },
                        { "type": "image_url", "image_url": { "url": hero_uri } },
                        { "type": "image_url", "image_url": { "url": cand_uri } }
                    ]
                }
            ]
        });
        let Ok(req_json) = serde_json::to_string(&body) else {
            continue;
        };
        match post_json_cancellable(
            url.clone(),
            req_json,
            cfg.request_timeout_secs.max(30),
            cancel,
        ) {
            Ok((status, resp_text)) => {
                if !(200..300).contains(&status) {
                    last_error = Some(format!(
                        "Vision llama-server returned HTTP {status}: {resp_text}"
                    ));
                    continue;
                }
                match serde_json::from_str::<ChatResponse>(&resp_text) {
                    Ok(parsed) => {
                        if let Some(content) = parsed
                            .choices
                            .into_iter()
                            .next()
                            .and_then(|c| c.message.content)
                        {
                            if let Some((score, note)) = parse_vision_consistency_judgment(&content)
                            {
                                results.push(VisionConsistencyJudgment {
                                    output_id: out_id.clone(),
                                    score,
                                    note,
                                });
                            } else {
                                last_error = Some(
                                    "Vision model response did not contain a valid JSON score"
                                        .to_owned(),
                                );
                            }
                        } else {
                            last_error = Some("Vision model returned empty content".to_owned());
                        }
                    }
                    Err(e) => {
                        last_error = Some(format!("Invalid JSON from Vision llama-server: {e}"));
                    }
                }
            }
            Err(PostError::Cancelled) => {
                server.shutdown();
                return Err(ExpansionFailure {
                    summary: "Vision consistency scoring cancelled".to_owned(),
                    details: String::new(),
                    exit_code: None,
                });
            }
            Err(PostError::Transport(msg)) => {
                last_error = Some(format!("Vision LLM transport error: {msg}"));
            }
        }
    }

    let stderr_tail = server.stderr_tail();
    server.shutdown();
    if results.is_empty()
        && let Some(err) = last_error
    {
        return Err(ExpansionFailure {
            summary: err,
            details: stderr_tail,
            exit_code: None,
        });
    }
    Ok(results)
}
