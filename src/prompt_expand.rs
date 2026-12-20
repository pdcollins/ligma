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
use crate::project::{LocalLlmConfig, ModelAdapter, PromptFormat, VisionLlmConfig, WorkItem};
use crate::queue::PlannedStep;

/// Embedded prompt-engineering guides packaged directly into the `ligma` binary so
/// prompt expansion works anywhere without relying on external repo files.
pub const GUIDE_GENERAL: &str = include_str!("../docs/context/prompt-engineering.md");
pub const GUIDE_IDEOGRAM_JSON: &str = include_str!("../docs/context/ideogram-4.6-json.md");
pub const GUIDE_WAN22: &str = include_str!("../docs/context/wan22-prompting.md");
pub const GUIDE_VIDEO_MULTI: &str = include_str!("../docs/context/video-prompting.md");
pub const GUIDE_AUDIO: &str = include_str!("../docs/context/audio-prompting.md");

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

    let supports_neg = item
        .adapter
        .capabilities(&item.model_id)
        .uses_negative_prompt;
    let expand_neg = supports_neg && item.expand_negative_prompt;
    let lower_model = item.model_id.to_ascii_lowercase();

    let (guide_block, output_contract) = match item.adapter {
        ModelAdapter::Flux2KleinKv => (
            GUIDE_GENERAL,
            "Target model: FLUX.2-klein (image generation / multi-reference editing).\n\
             Follow the FLUX.2-klein rules in the guide: crisp natural prose describing subject, \
             action, lighting, materials, camera framing, and reference consistency. Never include \
             negative prompts, tag spam, or weights like (word:1.3). Preserve all user intent.\n\
             Output ONLY the final expanded prompt text, with no markdown fences, commentary, or preamble.",
        ),
        ModelAdapter::Flux2Dev => (
            GUIDE_GENERAL,
            "Target model: FLUX.2-dev (32B high-fidelity rectified-flow image generation with Mistral 3 encoder).\n\
             Write rich, literal natural prose (2–4 sentences) describing subject, composition, materials, \
             lighting, camera optics, and any quoted literal text. No negative prompts or tag spam.\n\
             Output ONLY the final expanded prompt text, with no markdown fences, commentary, or preamble.",
        ),
        ModelAdapter::Flux1 => {
            if lower_model.contains("kontext") {
                (
                    GUIDE_GENERAL,
                    "Target model: FLUX.1-Kontext-dev (in-context surgical image editing).\n\
                     Write a clear, explicit edit instruction specifying exactly what changes and what \
                     must stay identical (identity, pose, camera framing, lighting, background).\n\
                     Output ONLY the final expanded edit prompt text, with no markdown fences or preamble.",
                )
            } else {
                (
                    GUIDE_GENERAL,
                    "Target model: FLUX.1 (dev / schnell image generation).\n\
                     Write vivid natural prose (1–3 sentences) covering subject, action, setting, lighting, \
                     and camera/medium without tag soup or negative phrasing.\n\
                     Output ONLY the final expanded prompt text, with no markdown fences or preamble.",
                )
            }
        }
        ModelAdapter::QwenImageEdit => {
            if expand_neg {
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
        ModelAdapter::QwenImage => {
            if expand_neg {
                (
                    GUIDE_GENERAL,
                    "Target model: Qwen-Image (T2I with True CFG Scale & negative prompt).\n\
                     Write detailed, literal natural prose covering subject, layout, lighting, textures, \
                     and exact quoted text if typography is requested, plus a concise negative prompt.\n\
                     Output ONLY a valid JSON object with exactly two string fields: \
                     {\"prompt\": \"...\", \"negative_prompt\": \"...\"} (no markdown fences or commentary).",
                )
            } else {
                (
                    GUIDE_GENERAL,
                    "Target model: Qwen-Image / Qwen-Image-2.1 (unified T2I and multi-reference editing).\n\
                     Write clear, descriptive prose (or imperative edit + preservation if references are attached) \
                     with concrete materials, lighting, framing, and exact quoted typography when requested.\n\
                     Output ONLY the final expanded prompt text, with no markdown fences or preamble.",
                )
            }
        }
        ModelAdapter::ZImage => {
            if expand_neg {
                (
                    GUIDE_GENERAL,
                    "Target model: Z-Image (base 6B single-stream DiT with CFG & negative prompt).\n\
                     Write crisp natural prose with vivid textures, lighting, camera optics, and exact quoted \
                     typography when requested, plus a focused negative prompt.\n\
                     Output ONLY a valid JSON object with exactly two string fields: \
                     {\"prompt\": \"...\", \"negative_prompt\": \"...\"} (no markdown fences or commentary).",
                )
            } else {
                (
                    GUIDE_GENERAL,
                    "Target model: Z-Image-Turbo (fast 8-step CFG-free photorealistic DiT).\n\
                     Write concrete, vivid natural prose (1–3 sentences) covering subject, materials, \
                     lighting, framing, and exact quoted typography when needed. No tag spam or negative phrasing.\n\
                     Output ONLY the final expanded prompt text, with no markdown fences or preamble.",
                )
            }
        }
        ModelAdapter::Sdxl | ModelAdapter::Sd15 => {
            let family = if item.adapter == ModelAdapter::Sdxl {
                "Stable Diffusion XL (SDXL)"
            } else {
                "Stable Diffusion 1.5"
            };
            if expand_neg {
                (
                    GUIDE_GENERAL,
                    if family.contains("XL") {
                        "Target model: Stable Diffusion XL (SDXL).\n\
                         Follow the CLIP token-budget rule: front-load subject, style/medium, framing, lighting, \
                         and materials concisely (~35–65 words) without empty buzzwords, and pair with a focused negative prompt.\n\
                         Output ONLY a valid JSON object with exactly two string fields: \
                         {\"prompt\": \"...\", \"negative_prompt\": \"...\"} (no markdown fences or commentary)."
                    } else {
                        "Target model: Stable Diffusion 1.5.\n\
                         Follow the CLIP token-budget rule: front-load subject, medium/style, framing, and lighting \
                         compactly (~25–55 words) without tag soup, and pair with a focused negative prompt.\n\
                         Output ONLY a valid JSON object with exactly two string fields: \
                         {\"prompt\": \"...\", \"negative_prompt\": \"...\"} (no markdown fences or commentary)."
                    },
                )
            } else {
                (
                    GUIDE_GENERAL,
                    "Target model: Stable Diffusion (SDXL / SD 1.5).\n\
                     Front-load subject, medium/style, lighting, and framing concisely within ~60 words without buzzword spam.\n\
                     Output ONLY the final expanded prompt text, with no markdown fences or preamble.",
                )
            }
        }
        ModelAdapter::Sd35 => {
            if expand_neg {
                (
                    GUIDE_GENERAL,
                    "Target model: Stable Diffusion 3.5 (MMDiT-X with CLIP + T5-XXL).\n\
                     Write detailed, concrete prose covering subject, composition, art medium/optics, lighting, \
                     and quoted text if needed, plus a concise negative prompt.\n\
                     Output ONLY a valid JSON object with exactly two string fields: \
                     {\"prompt\": \"...\", \"negative_prompt\": \"...\"} (no markdown fences or commentary).",
                )
            } else {
                (
                    GUIDE_GENERAL,
                    "Target model: Stable Diffusion 3.5 Turbo (fast 4-step MMDiT-X).\n\
                     Write vivid natural prose describing subject, composition, lighting, and style with no negative phrasing.\n\
                     Output ONLY the final expanded prompt text, with no markdown fences or preamble.",
                )
            }
        }
        ModelAdapter::HiDreamI1 => {
            if expand_neg {
                (
                    GUIDE_GENERAL,
                    "Target model: HiDream-I1-Full (17B sparse DiT with Llama-3.1 + T5 + CLIP).\n\
                     Write rich, precise natural prose leveraging long-context prompt adherence, plus a focused negative prompt.\n\
                     Output ONLY a valid JSON object with exactly two string fields: \
                     {\"prompt\": \"...\", \"negative_prompt\": \"...\"} (no markdown fences or commentary).",
                )
            } else {
                (
                    GUIDE_GENERAL,
                    "Target model: HiDream-I1 (Dev / Fast distilled 17B DiT).\n\
                     Write rich, precise natural prose with concrete visual, material, and lighting details.\n\
                     Output ONLY the final expanded prompt text, with no markdown fences or preamble.",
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
            if expand_neg {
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
        ModelAdapter::MiniMaxH3 => (
            GUIDE_VIDEO_MULTI,
            "Target model: MiniMaxAI/MiniMax-H3 (omni-modal synchronized video + 32 kHz stereo audio; guidance-distilled, no negative prompt).\n\
             Write one vivid, cohesive present-tense paragraph covering camera framing/movement, continuous physical \
             action across 5–15 seconds, lighting/setting, and natural stereo audio cues (Foley, ambience, music, or \
             quoted spoken dialogue). Preserve any `<Picture i>` / `<Video k>` / `<Audio j>` reference tags.\n\
             Output ONLY the final expanded prompt text, with no markdown fences or commentary.",
        ),
        ModelAdapter::LtxVideo => {
            let is_ltx2 = lower_model.contains("ltx-2") || lower_model.contains("ltx2");
            if expand_neg {
                (
                    GUIDE_VIDEO_MULTI,
                    if is_ltx2 {
                        "Target model: Lightricks LTX-2 / LTX-2.3 / LTX-2.5 (synchronized video + audio).\n\
                         Follow the LTX-2 rules: write one flowing present-tense cinematographer paragraph describing \
                         camera framing/movement, chronological subject action, lighting/setting, and natural diegetic \
                         audio cues, plus a focused negative prompt.\n\
                         Output ONLY a valid JSON object with exactly two string fields: \
                         {\"prompt\": \"...\", \"negative_prompt\": \"...\"} (no markdown fences or commentary)."
                    } else {
                        "Target model: Lightricks LTX-Video 2B (fast local T2V / I2V).\n\
                         Write a concise single-paragraph present-tense visual description with physically grounded \
                         motion and clear camera behavior (no audio cues), plus a focused negative prompt.\n\
                         Output ONLY a valid JSON object with exactly two string fields: \
                         {\"prompt\": \"...\", \"negative_prompt\": \"...\"} (no markdown fences or commentary)."
                    },
                )
            } else {
                (
                    GUIDE_VIDEO_MULTI,
                    "Target model: Lightricks LTX video generation.\n\
                     Write one flowing present-tense cinematographer paragraph describing camera, action, setting, \
                     and lighting (include realistic ambient audio cues for LTX-2.x).\n\
                     Output ONLY the final expanded prompt text, with no markdown fences or commentary.",
                )
            }
        }
        ModelAdapter::HunyuanVideo => {
            if expand_neg {
                (
                    GUIDE_VIDEO_MULTI,
                    "Target model: Tencent HunyuanVideo-1.5 / HunyuanVideo (T2V & I2V).\n\
                     Follow the HunyuanVideo rules: structured cinematic prose covering subject, natural physical \
                     motion, atmospheric setting, lighting, and camera behavior, plus a focused negative prompt.\n\
                     Output ONLY a valid JSON object with exactly two string fields: \
                     {\"prompt\": \"...\", \"negative_prompt\": \"...\"} (no markdown fences or commentary).",
                )
            } else {
                (
                    GUIDE_VIDEO_MULTI,
                    "Target model: Tencent HunyuanVideo-1.5 / HunyuanVideo.\n\
                     Write structured cinematic prose covering subject, natural motion physics, environment, \
                     lighting, and camera framing.\n\
                     Output ONLY the final expanded prompt text, with no markdown fences or commentary.",
                )
            }
        }
        ModelAdapter::CogVideoX => {
            if expand_neg {
                (
                    GUIDE_VIDEO_MULTI,
                    "Target model: CogVideoX / CogVideoX1.5 (T2V & I2V).\n\
                     Follow the CogVideoX rules: write a detailed single-shot narrative paragraph (40–100 words) \
                     with clear subject, coherent motion trajectory, setting, lighting, and camera movement, plus \
                     a focused negative prompt.\n\
                     Output ONLY a valid JSON object with exactly two string fields: \
                     {\"prompt\": \"...\", \"negative_prompt\": \"...\"} (no markdown fences or commentary).",
                )
            } else {
                (
                    GUIDE_VIDEO_MULTI,
                    "Target model: CogVideoX / CogVideoX1.5.\n\
                     Write a detailed single-shot narrative paragraph (40–100 words) with clear subject, motion, \
                     lighting, and camera behavior.\n\
                     Output ONLY the final expanded prompt text, with no markdown fences or commentary.",
                )
            }
        }
        ModelAdapter::VideoConcat
        | ModelAdapter::Mock
        | ModelAdapter::StableAudio
        | ModelAdapter::AudioLdm2
        | ModelAdapter::MusicGen
        | ModelAdapter::MmAudio
        | ModelAdapter::HunyuanFoley
        | ModelAdapter::TangoFlux
        | ModelAdapter::Bark => (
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

/// Builds the `(system_prompt, user_message)` pair for expanding a video work item's embedded
/// Audio prompt, injecting the packaged audio prompting guide and parent video visual context.
pub fn build_audio_expansion_messages(item: &WorkItem) -> (String, String) {
    let audio = &item.audio;
    let adapter = audio.effective_adapter();
    let supports_neg = adapter.capabilities(&audio.model_id).uses_negative_prompt;
    let expand_neg = supports_neg && audio.expand_negative_prompt;

    let audio_refs_desc = if audio.inputs.is_empty() {
        "None".to_owned()
    } else {
        audio
            .inputs
            .iter()
            .map(|inp| match inp {
                crate::project::WorkInput::AssetFile { path, role } => {
                    format!("asset `{path}` ({})", role.label())
                }
                crate::project::WorkInput::WorkItemOutput { work_item_id, role } => {
                    format!("upstream `{work_item_id}` ({})", role.label())
                }
                crate::project::WorkInput::OutputRef { output_id, role } => {
                    format!("prior output `{output_id}` ({})", role.label())
                }
            })
            .collect::<Vec<_>>()
            .join(", ")
    };

    let output_contract = match adapter {
        ModelAdapter::MiniMaxH3 => {
            "Target model: MiniMaxAI/MiniMax-H3 (`ref2va` video-conditioned 32 kHz stereo audio extraction; guidance-distilled).\n\
             Write a concise, vivid audiovisual soundscape description synchronized to the video's motion: foreground \
             Foley, environmental ambience, acoustic space, and any requested music or quoted multilingual dialogue.\n\
             Output ONLY the final expanded audio prompt text, with no markdown fences or preamble."
        }
        ModelAdapter::LtxVideo => {
            if expand_neg {
                "Target model: Lightricks LTX-2.x (24 kHz stereo audio track extraction).\n\
                 Write a concise scene + diegetic sound description (Foley, ambience, optional brief dialogue) matching \
                 the video, plus a focused audio negative prompt.\n\
                 Output ONLY a valid JSON object with exactly two string fields: \
                 {\"prompt\": \"...\", \"negative_prompt\": \"...\"} (no markdown fences or commentary)."
            } else {
                "Target model: Lightricks LTX-2.x (24 kHz stereo audio track extraction).\n\
                 Write a concise scene + diegetic sound description (Foley, ambience, optional brief dialogue) matching the video.\n\
                 Output ONLY the final expanded audio prompt text, with no markdown fences or preamble."
            }
        }
        ModelAdapter::MmAudio | ModelAdapter::HunyuanFoley => {
            if expand_neg {
                "Target model: Video-to-Audio Foley (MMAudio / HunyuanVideo-Foley).\n\
                 Craft a crisp acoustic description of the on-screen physical actions, surface contacts, \
                 and ambient room tone matching the video (zero visual camera jargon), plus a focused audio negative prompt.\n\
                 Output ONLY a valid JSON object with exactly two string fields: \
                 {\"prompt\": \"...\", \"negative_prompt\": \"...\"} (no markdown fences or commentary)."
            } else {
                "Target model: Video-to-Audio Foley (MMAudio / HunyuanVideo-Foley).\n\
                 Craft a crisp acoustic description of the on-screen physical actions, surface contacts, \
                 and ambient room tone matching the video (zero visual camera jargon).\n\
                 Output ONLY the final expanded audio prompt text, with no markdown fences or preamble."
            }
        }
        ModelAdapter::StableAudio => {
            if expand_neg {
                "Target model: Stability AI Stable Audio Open (44.1 kHz stereo SFX, ambience, or music).\n\
                 Describe foreground sound sources, acoustic space/stereo width, texture, and tempo/BPM/instruments \
                 if musical (zero visual jargon), plus a focused audio negative prompt.\n\
                 Output ONLY a valid JSON object with exactly two string fields: \
                 {\"prompt\": \"...\", \"negative_prompt\": \"...\"} (no markdown fences or commentary)."
            } else {
                "Target model: Stability AI Stable Audio Open (44.1 kHz stereo SFX, ambience, or music).\n\
                 Describe foreground sound sources, acoustic space/stereo width, texture, and tempo/BPM/instruments if musical.\n\
                 Output ONLY the final expanded audio prompt text, with no markdown fences or preamble."
            }
        }
        ModelAdapter::AudioLdm2 => {
            if expand_neg {
                "Target model: AudioLDM 2 / MusicLDM (holistic SFX, ambience, or music).\n\
                 Write 1–2 concrete sentences describing the exact sound events and acoustic environment \
                 (no visual camera words), plus a concise audio negative prompt.\n\
                 Output ONLY a valid JSON object with exactly two string fields: \
                 {\"prompt\": \"...\", \"negative_prompt\": \"...\"} (no markdown fences or commentary)."
            } else {
                "Target model: AudioLDM 2 / MusicLDM.\n\
                 Write 1–2 concrete sentences describing the exact sound events and acoustic environment.\n\
                 Output ONLY the final expanded audio prompt text, with no markdown fences or preamble."
            }
        }
        ModelAdapter::MusicGen => {
            "Target model: Meta MusicGen (instrumental soundtrack & music composition).\n\
             Specify genre, lead & supporting instruments, tempo/BPM, harmonic mood, and production texture \
             tailored to the scene (no visual camera terms or negative prompts).\n\
             Output ONLY the final expanded music prompt text, with no markdown fences or preamble."
        }
        ModelAdapter::TangoFlux => {
            "Target model: TangoFlux (fast 44.1 kHz stereo rectified-flow SFX & ambience).\n\
             Write a direct, event-driven English description of foreground sounds and ambient bed matching the scene.\n\
             Output ONLY the final expanded audio prompt text, with no markdown fences or preamble."
        }
        ModelAdapter::Bark => {
            "Target model: Suno Bark (expressive speech, narration & vocal cues).\n\
             Output ONLY the exact speakable dialogue/narration text (optionally with inline Bark cues like \
             [sighs], [laughs], ... or ♪ when appropriate). Never include stage metadata or formatting commentary."
        }
        _ => {
            "Refine and clarify the audio prompt for the target scene while stripping visual-only jargon.\n\
             Output ONLY the expanded audio prompt text with no markdown fences or commentary."
        }
    };

    let system = format!(
        "You are an expert audio & Foley prompt engineer inside the `ligma` desktop media app.\n\
Your job is to refine and expand the user's audio prompt for the specific audio model below while \
strictly preserving all user intent and aligning naturally with the parent video's visual scene.\n\n\
=== PACKAGED AUDIO PROMPTING GUIDE ===\n\
{GUIDE_AUDIO}\n\
=== END GUIDE ===\n\n\
=== TASK CONTRACT ===\n\
{output_contract}"
    );

    let video_ctx = item
        .expanded_prompt
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| item.composite_prompt());
    let base_audio_prompt = audio.composite_prompt();

    let mut user = format!(
        "Work Item: {}\nAudio Model ID: {}\nAudio Adapter: {}\nAudio References: {}\n\nParent Video Visual Context:\n{}\n\nUser Audio Prompt:\n{}",
        item.name,
        audio.model_id,
        adapter.label(),
        audio_refs_desc,
        if video_ctx.is_empty() {
            "(none)"
        } else {
            &video_ctx
        },
        if base_audio_prompt.is_empty() {
            "(Generate natural, scene-matched ambient/Foley audio for the parent video above.)"
        } else {
            &base_audio_prompt
        },
    );
    if supports_neg && !audio.negative_prompt.trim().is_empty() {
        user.push_str(&format!(
            "\n\nExisting User Audio Negative Prompt:\n{}",
            audio.negative_prompt.trim()
        ));
    }

    (system, user)
}

/// Parses and validates the cleaned LLM response for an audio prompt expansion.
pub fn parse_audio_expansion_response(
    item: &WorkItem,
    raw_content: &str,
) -> Result<ExpandedPromptResult, String> {
    let cleaned = clean_llm_output(raw_content);
    if cleaned.is_empty() {
        return Err("local LLM returned an empty audio prompt expansion".to_owned());
    }
    let audio = &item.audio;
    let adapter = audio.effective_adapter();
    if audio.expand_negative_prompt && adapter.capabilities(&audio.model_id).uses_negative_prompt {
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
    }
    Ok(ExpandedPromptResult {
        prompt: cleaned,
        negative_prompt: None,
    })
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
        _ if item.expand_negative_prompt
            && item
                .adapter
                .capabilities(&item.model_id)
                .uses_negative_prompt =>
        {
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
    mmproj: Option<&Path>,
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
            "auto".to_owned()
        } else {
            cfg.gpu_layers.trim().to_owned()
        },
    ]);
    if let Some(mmproj_path) = mmproj {
        llama_args.push("--mmproj".to_owned());
        llama_args.push(mmproj_path.display().to_string());
    }
    for extra in &cfg.extra_args {
        if !extra.trim().is_empty() {
            llama_args.push(extra.trim().to_owned());
        }
    }

    // Wrap via `worker/supervise.py` when present so llama-server is guaranteed to exit
    // if `ligma` itself is killed (including SIGKILL).
    let mut cmd = if let Some(sup) = resolve_supervisor_script() {
        let py = crate::worker::resolve_python_bin("");
        let mut c = Command::new(py);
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

fn parse_audio_chat_completion_body(
    item: &WorkItem,
    resp_text: &str,
) -> Result<ExpandedPromptResult, String> {
    let parsed: ChatResponse = serde_json::from_str(resp_text)
        .map_err(|e| format!("Invalid llama-server JSON response: {e}"))?;
    let choice = parsed
        .choices
        .into_iter()
        .next()
        .ok_or_else(|| "llama-server returned no completion choices".to_owned())?;
    let finish_reason = choice.finish_reason.as_deref().unwrap_or("");
    let content = choice.message.content.unwrap_or_default();
    let reasoning = choice.message.reasoning_content.unwrap_or_default();

    if !clean_llm_output(&content).is_empty() {
        return parse_audio_expansion_response(item, &content);
    }
    if !reasoning.trim().is_empty() {
        if let Some(json_obj) = extract_first_json_object(&reasoning)
            && let Ok(res) = parse_audio_expansion_response(item, json_obj)
        {
            return Ok(res);
        }
        if finish_reason == "length" {
            return Err(
                "local LLM exhausted max_tokens during reasoning before producing a final audio prompt."
                    .to_owned(),
            );
        }
        if let Ok(res) = parse_audio_expansion_response(item, &reasoning) {
            return Ok(res);
        }
    }
    Err("local LLM returned an empty audio prompt expansion".to_owned())
}

fn request_audio_chat_expansion(
    port: u16,
    cfg: &LocalLlmConfig,
    item: &WorkItem,
    server: &ManagedServer,
) -> Result<ExpandedPromptResult, ExpansionFailure> {
    let (system_prompt, user_prompt) = build_audio_expansion_messages(item);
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
        summary: format!("Failed serializing llama-server audio chat request: {e}"),
        details: String::new(),
        exit_code: None,
    })?;
    let mut resp = agent
        .post(&url)
        .header("Content-Type", "application/json")
        .send(req_json)
        .map_err(|e| ExpansionFailure {
            summary: format!("llama-server audio completion request failed: {e}"),
            details: server.stderr_tail(),
            exit_code: None,
        })?;
    let resp_text = resp
        .body_mut()
        .read_to_string()
        .map_err(|e| ExpansionFailure {
            summary: format!("Failed reading llama-server audio response body: {e}"),
            details: server.stderr_tail(),
            exit_code: None,
        })?;
    parse_audio_chat_completion_body(item, &resp_text).map_err(|msg| ExpansionFailure {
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
    AudioExpanded {
        work_item_id: String,
        result: ExpandedPromptResult,
    },
    Failed {
        work_item_id: String,
        failure: ExpansionFailure,
    },
}

/// Runs Phase 1 prompt expansion for all steps in `steps` where `item.expand_prompt` or
/// `item.audio.expand_prompt` (for video items with audio enabled) is true:
/// 1. Starts `llama-server` once on loopback.
/// 2. Expands each opted-in work item (and its enabled audio prompt) using packaged model guides.
/// 3. Immediately shuts down `llama-server` (via RAII Drop) so 100% of GPU VRAM is freed
///    before Phase 2 (image/video/audio generation) starts.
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
    let primary_indices: Vec<usize> = steps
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

    if !cfg.enabled {
        let failure = ExpansionFailure {
            summary: "Prompt expansion is enabled on this work item, but Local LLM is disabled in System Config".to_owned(),
            details: "Open System Config -> Local LLM, toggle Local LLM on, select an installed GGUF model, and re-run the queue (or disable Expand Prompt on this work item).".to_owned(),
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

    for &idx in &all_target_indices {
        on_event(ExpansionEvent::Status {
            work_item_id: steps[idx].item.id.clone(),
            message: format!("Starting llama-server ({})...", cfg.model_id),
        });
    }

    let mut server = match spawn_llama_server(cfg, hf_hub_dir, hf_token, port, None) {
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

    for idx in primary_indices {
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

    for idx in audio_indices {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let item_id = steps[idx].item.id.clone();
        if failed_ids.contains(&item_id) {
            continue;
        }
        on_event(ExpansionEvent::Status {
            work_item_id: item_id.clone(),
            message: "Expanding audio prompt with local LLM...".to_owned(),
        });

        match request_audio_chat_expansion(port, cfg, &steps[idx].item, &server) {
            Ok(result) => {
                steps[idx].item.audio.expanded_prompt = Some(result.prompt.clone());
                if let Some(neg) = &result.negative_prompt {
                    steps[idx].item.audio.expanded_negative_prompt = Some(neg.clone());
                }
                let video_ctx = steps[idx].item.composite_prompt();
                steps[idx].item.audio.expanded_source_hash = Some(
                    steps[idx]
                        .item
                        .audio
                        .expansion_fingerprint(&video_ctx, &cfg.model_id),
                );
                on_event(ExpansionEvent::AudioExpanded {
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

/// Runs Local LLM prompt expansion on a single video work item's Audio prompt on-demand.
/// Always run off the UI thread.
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
    let port = pick_free_loopback_port().map_err(|msg| ExpansionFailure {
        summary: msg,
        details: String::new(),
        exit_code: None,
    })?;
    let mut server = spawn_llama_server(cfg, hf_hub_dir, hf_token, port, None)?;
    wait_for_health(&mut server, port, cfg.startup_timeout_secs, cancel)?;
    if cancel.load(Ordering::Relaxed) {
        server.shutdown();
        return Err(ExpansionFailure {
            summary: "Audio prompt expansion cancelled".to_owned(),
            details: String::new(),
            exit_code: None,
        });
    }
    let res = request_audio_chat_expansion(port, cfg, item, &server);
    server.shutdown();
    res
}

/// Runs Local LLM prompt expansion on a single work item on-demand (outside of a queue run)
/// so the user can review the expanded prompt before queuing. Always run off the UI thread.
pub fn expand_single_work_item_prompt(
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
    if item.composite_prompt().trim().is_empty() {
        return Err(ExpansionFailure {
            summary: "Prompt is empty".to_owned(),
            details: "Enter a base prompt or reference description before expanding.".to_owned(),
            exit_code: None,
        });
    }
    let port = pick_free_loopback_port().map_err(|msg| ExpansionFailure {
        summary: msg,
        details: String::new(),
        exit_code: None,
    })?;
    let mut server = spawn_llama_server(cfg, hf_hub_dir, hf_token, port, None)?;
    wait_for_health(&mut server, port, cfg.startup_timeout_secs, cancel)?;
    if cancel.load(Ordering::Relaxed) {
        server.shutdown();
        return Err(ExpansionFailure {
            summary: "Prompt expansion cancelled".to_owned(),
            details: String::new(),
            exit_code: None,
        });
    }
    let res = request_chat_expansion(port, cfg, item, &server);
    server.shutdown();
    res
}

/// Locates a multimodal projector (`*mmproj*.gguf`) for a Vision GGUF model.
/// Checks an explicit path first, then scans the model's Hugging Face cache snapshots.
pub fn resolve_cached_mmproj_path(
    hf_hub_dir: &Path,
    model_id: &str,
    explicit: Option<&str>,
) -> Option<PathBuf> {
    if let Some(raw) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        let p = PathBuf::from(raw);
        if p.is_file() {
            return Some(p);
        }
    }
    let trimmed = model_id.trim();
    if trimmed.is_empty() {
        return None;
    }
    // If model_id is a direct local file, check sibling directory for *mmproj*.gguf
    let direct = Path::new(trimmed);
    let mut search_dirs: Vec<PathBuf> = Vec::new();
    if direct.is_file() {
        if let Some(parent) = direct.parent() {
            search_dirs.push(parent.to_path_buf());
        }
    } else if direct.is_dir() {
        search_dirs.push(direct.to_path_buf());
    } else {
        let folder = format!("models--{}", trimmed.replace('/', "--"));
        let snapshots = hf_hub_dir.join(folder).join("snapshots");
        if let Ok(entries) = std::fs::read_dir(&snapshots) {
            for entry in entries.flatten() {
                if entry.path().is_dir() {
                    search_dirs.push(entry.path());
                }
            }
        }
    }

    let mut candidates: Vec<PathBuf> = Vec::new();
    for dir in search_dirs {
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                    let lower = name.to_ascii_lowercase();
                    if lower.contains("mmproj") && lower.ends_with(".gguf") {
                        candidates.push(p);
                    }
                }
            }
        }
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

/// Builds distilled, target-model-specific system + user instructions for the Vision I2T
/// model so the generated reference description integrates optimally with the target model.
pub fn build_vision_describe_messages(
    adapter: ModelAdapter,
    ref_idx: usize,
    role_label: &str,
) -> (String, String) {
    let model_guidance = match adapter {
        ModelAdapter::Flux2KleinKv => {
            "Target model: FLUX.2-klein (natural-language photographic/artistic prose & multi-reference editing). Describe concrete visual identity: subject appearance, face/hair/fur/coat, exact clothing or materials, pose, colors, lighting quality, and notable props. Avoid buzzwords like 'masterpiece' or '8k'. Keep to 1–3 crisp sentences."
        }
        ModelAdapter::Flux2Dev | ModelAdapter::Flux1 => {
            "Target model: FLUX.1 / FLUX.1-Kontext / FLUX.2-dev (natural-language photographic/artistic prose & surgical editing). Describe concrete visual identity: subject appearance, face/hair/fur/coat, exact clothing or materials, pose, colors, lighting quality, and notable props. Avoid buzzwords like 'masterpiece' or '8k'. Keep to 1–3 crisp sentences."
        }
        ModelAdapter::Ideogram46 => {
            "Target model: Ideogram 4.6 (high-precision layout, styling, and typography). Describe exact subject identity, color palette, surface materials, spatial framing, and transcribe any visible text or logos verbatim in quotes. Keep to 1–3 clear sentences."
        }
        ModelAdapter::QwenImageEdit | ModelAdapter::QwenImage => {
            "Target model: Qwen-Image / Qwen-Image-Edit (instruction-driven editing & unified synthesis). Clearly identify the primary subject(s), distinct clothing/colors/attributes, background elements, visible text, and spatial layout so downstream instructions can anchor to specific objects unambiguously. Keep to 1–3 concise sentences."
        }
        ModelAdapter::ZImage | ModelAdapter::Sd35 | ModelAdapter::HiDreamI1 => {
            "Target model: modern DiT image synthesis (Z-Image / SD 3.5 / HiDream-I1). Describe the main subject, materials, color palette, lighting direction, framing, and any visible text in crisp, literal natural prose (1–3 sentences)."
        }
        ModelAdapter::Sdxl | ModelAdapter::Sd15 => {
            "Target model: Stable Diffusion (SDXL / SD 1.5, CLIP token budget). Front-load the subject, medium/style, clothing/colors, lighting, and setting in 1–2 compact descriptive sentences without tag-soup buzzwords."
        }
        ModelAdapter::Wan22 => {
            "Target model: Wan 2.2 video synthesis (4-layer scene/subject/lighting/camera formula). Describe the subject, attire/appearance, environment, lighting mood, and initial camera framing/angle concisely so the video prompt can animate naturally from this frame. Keep to 1–3 focused sentences."
        }
        ModelAdapter::HunyuanVideo | ModelAdapter::CogVideoX => {
            "Target model: cinematic video synthesis (HunyuanVideo / CogVideoX). Describe the subject, attire/appearance, environment, lighting mood, and initial camera framing/angle concisely so the video prompt can animate naturally from this frame. Keep to 1–3 focused sentences."
        }
        ModelAdapter::MiniMaxH3 => {
            "Target model: MiniMaxAI/MiniMax-H3 (omni-modal video + 32 kHz stereo audio). Describe the subject identity, clothing/materials, setting, lighting, and implied acoustic cues in concrete present-tense prose so downstream `fl2va` / `ref2va` generation maintains strict visual & sonic continuity. Keep to 1–3 concise sentences."
        }
        ModelAdapter::LtxVideo => {
            "Target model: Lightricks LTX-2 / LTX-Video (cinematic video & synchronized audio). Describe the subject, visible materials, setting, lighting, and camera framing in present-tense visual prose so downstream motion and ambient sound cues build naturally from this starting frame. Keep to 1–3 focused sentences."
        }
        ModelAdapter::StableAudio
        | ModelAdapter::AudioLdm2
        | ModelAdapter::MusicGen
        | ModelAdapter::MmAudio
        | ModelAdapter::HunyuanFoley
        | ModelAdapter::TangoFlux
        | ModelAdapter::Bark => {
            "Target model: video-aligned audio generation. Describe the visual scene's implied acoustic environment, materials, surfaces, weather, and visible sound-producing actions in 1–2 concise sentences so downstream audio synthesis matches the scene."
        }
        ModelAdapter::VideoConcat | ModelAdapter::Mock => {
            "Describe the main subject, appearance, colors, lighting, and setting in 1–3 clear, concrete sentences."
        }
    };

    let system = format!(
        "You are a precision visual reference captioner for a local AI image/video studio.\n\
Your job is to inspect a reference image and write a compact reference description prompt that will be prepended ahead of the user's main generation prompt.\n\
{model_guidance}\n\
Rules:\n\
- Output ONLY the plain description text (no headings, no bullet lists, no markdown fences, no preamble like 'This image shows').\n\
- Start directly by labeling the reference (e.g., 'Reference {}: ...' or direct concrete subject description) so the user's main prompt can refer to it naturally.\n\
- Be faithful strictly to what is visible in the image; do not invent unseen details.",
        ref_idx + 1
    );
    let user = format!(
        "Analyze this {role_label} image (Reference #{}) and generate the optimal reference description prompt.",
        ref_idx + 1
    );
    (system, user)
}

fn request_vision_description(
    port: u16,
    cfg: &VisionLlmConfig,
    image_path: &Path,
    adapter: ModelAdapter,
    ref_idx: usize,
    role_label: &str,
    server: &ManagedServer,
) -> Result<String, ExpansionFailure> {
    let data_uri = image_file_to_data_uri(image_path)?;
    let (system_msg, user_msg) = build_vision_describe_messages(adapter, ref_idx, role_label);
    let body = serde_json::json!({
        "model": if cfg.model_id.trim().is_empty() { "local-vision-llm" } else { cfg.model_id.trim() },
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens.max(64),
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
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(cfg.request_timeout_secs.max(30))))
        .build()
        .new_agent();
    let req_json = serde_json::to_string(&body).map_err(|e| ExpansionFailure {
        summary: format!("Failed serializing Vision LLM request: {e}"),
        details: String::new(),
        exit_code: None,
    })?;
    let mut resp = agent
        .post(&url)
        .header("Content-Type", "application/json")
        .send(req_json)
        .map_err(|e| ExpansionFailure {
            summary: format!("Vision LLM request failed: {e}"),
            details: format!(
                "URL: {url}\nImage: {}\nError: {e}\n\nllama-server stderr:\n{}",
                image_path.display(),
                server.stderr_tail()
            ),
            exit_code: None,
        })?;

    let resp_text = resp
        .body_mut()
        .read_to_string()
        .map_err(|e| ExpansionFailure {
            summary: format!("Failed reading Vision llama-server response: {e}"),
            details: server.stderr_tail(),
            exit_code: None,
        })?;
    let parsed: ChatResponse = serde_json::from_str(&resp_text).map_err(|e| ExpansionFailure {
        summary: format!("Invalid JSON response from Vision llama-server: {e}"),
        details: server.stderr_tail(),
        exit_code: None,
    })?;

    let msg = parsed.choices.into_iter().next().map(|c| c.message);
    let raw_content = msg
        .as_ref()
        .and_then(|m| m.content.as_deref())
        .unwrap_or("")
        .trim();
    let cleaned = clean_llm_output(raw_content);
    let final_text = if !cleaned.is_empty() {
        cleaned
    } else if let Some(rc) = msg.as_ref().and_then(|m| m.reasoning_content.as_deref()) {
        clean_llm_output(rc)
    } else {
        String::new()
    };

    if final_text.trim().is_empty() {
        return Err(ExpansionFailure {
            summary: "Vision LLM returned an empty description".to_owned(),
            details: format!(
                "Make sure your selected model is a vision-capable GGUF with a matching mmproj file.\n\nllama-server stderr:\n{}",
                server.stderr_tail()
            ),
            exit_code: None,
        });
    }
    Ok(final_text.trim().to_owned())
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
    let port = pick_free_loopback_port().map_err(|msg| ExpansionFailure {
        summary: msg,
        details: String::new(),
        exit_code: None,
    })?;
    let llm_cfg = cfg.as_local_llm_config();
    let mut server = spawn_llama_server(&llm_cfg, hf_hub_dir, hf_token, port, mmproj.as_deref())?;
    wait_for_health(&mut server, port, cfg.startup_timeout_secs, cancel)?;
    if cancel.load(Ordering::Relaxed) {
        server.shutdown();
        return Err(ExpansionFailure {
            summary: "Reference image description cancelled".to_owned(),
            details: String::new(),
            exit_code: None,
        });
    }
    let res =
        request_vision_description(port, cfg, image_path, adapter, ref_idx, role_label, &server);
    server.shutdown();
    res
}

#[derive(Clone, Debug)]
pub enum VisionDescribeEvent {
    Status {
        work_item_id: String,
        message: String,
    },
    Described {
        work_item_id: String,
        input_idx: usize,
        description: String,
        source_hash: String,
    },
    Failed {
        work_item_id: String,
        failure: ExpansionFailure,
    },
}

/// Phase 0 of queue execution: if Vision LLM is enabled with `auto_generate_on_queue`,
/// boots Vision `llama-server` once, generates descriptions for any queued item's image
/// references whose description is currently empty, and shuts `llama-server` down before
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

    // Collect (step_idx, input_idx, abs_image_path, role_label, source_hash) for image
    // references that are empty or whose underlying image/role/model changed.
    let mut targets: Vec<(usize, usize, PathBuf, String, String)> = Vec::new();
    for (s_idx, step) in steps.iter().enumerate() {
        if step.skip_unchanged_output.is_some() {
            continue;
        }
        for (i_idx, inp) in step.item.inputs.iter().enumerate() {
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

    let mmproj = resolve_cached_mmproj_path(hf_hub_dir, &cfg.model_id, cfg.mmproj_file.as_deref());
    let llm_cfg = cfg.as_local_llm_config();
    let mut server =
        match spawn_llama_server(&llm_cfg, hf_hub_dir, hf_token, port, mmproj.as_deref()) {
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

    for (s_idx, i_idx, abs_path, role_label, source_hash) in targets {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let item_id = steps[s_idx].item.id.clone();
        let adapter = steps[s_idx].item.adapter;
        on_event(VisionDescribeEvent::Status {
            work_item_id: item_id.clone(),
            message: format!("Describing reference #{} with Vision LLM...", i_idx + 1),
        });
        match request_vision_description(port, cfg, &abs_path, adapter, i_idx, &role_label, &server)
        {
            Ok(desc) => {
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
                if !failed_ids.contains(&item_id) {
                    failed_ids.push(item_id.clone());
                    on_event(VisionDescribeEvent::Failed {
                        work_item_id: item_id,
                        failure,
                    });
                }
            }
        }
    }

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

    #[test]
    fn vision_describe_messages_base64_and_unchanged_expansion_skip_work() {
        assert_eq!(encode_base64(b"hello"), "aGVsbG8=");
        assert_eq!(encode_base64(b"hi"), "aGk=");
        let (sys_flux, usr_flux) =
            build_vision_describe_messages(ModelAdapter::Flux2KleinKv, 0, "Reference");
        assert!(sys_flux.contains("FLUX.2-klein"));
        assert!(usr_flux.contains("Reference #1"));
        let (sys_wan, _) = build_vision_describe_messages(ModelAdapter::Wan22, 1, "First Frame");
        assert!(sys_wan.contains("Wan 2.2"));

        let mut wi = WorkItem::new_image("wi-skip", "Skip Test");
        wi.expand_prompt = true;
        assert!(wi.needs_prompt_expansion("llm-a"));
        wi.expanded_prompt = Some("Expanded text".to_owned());
        wi.expanded_source_hash = Some(wi.expansion_fingerprint("llm-a"));
        assert!(!wi.needs_prompt_expansion("llm-a"));
        // Changing LLM model or base prompt forces re-expansion.
        assert!(wi.needs_prompt_expansion("llm-b"));
        wi.prompt = "Updated prompt".to_owned();
        assert!(wi.needs_prompt_expansion("llm-a"));

        // Re-sync hash, then verify adding a new reference image invalidates expansion.
        wi.expanded_source_hash = Some(wi.expansion_fingerprint("llm-a"));
        assert!(!wi.needs_prompt_expansion("llm-a"));
        wi.inputs.push(crate::project::WorkInput::AssetFile {
            path: "assets/ref1.png".to_owned(),
            role: crate::project::InputRole::Reference,
        });
        assert!(wi.needs_prompt_expansion("llm-a"));

        // Reference description implicit-skip & content-change invalidation.
        let h1 = WorkItem::reference_description_fingerprint(
            b"png-bytes-v1",
            "Reference",
            ModelAdapter::Flux2KleinKv,
            "vision-a",
        );
        let h2 = WorkItem::reference_description_fingerprint(
            b"png-bytes-v2",
            "Reference",
            ModelAdapter::Flux2KleinKv,
            "vision-a",
        );
        assert!(wi.needs_reference_description(0, &h1));
        wi.set_input_description_with_hash(
            0,
            "Reference 1: woman in red coat".to_owned(),
            h1.clone(),
        );
        assert!(!wi.needs_reference_description(0, &h1));
        assert!(wi.needs_reference_description(0, &h2));

        // Manual reference description (empty hash) is never overwritten automatically.
        wi.set_input_description(0, "Manual custom description".to_owned());
        assert!(!wi.needs_reference_description(0, &h2));

        // Negative prompt expansion on Wan 2.2 regenerates if expanded_negative_prompt is empty.
        let mut wan = WorkItem::new_video("wi-wan", "Wan Test");
        wan.expand_prompt = true;
        wan.expand_negative_prompt = true;
        wan.expanded_prompt = Some("Expanded video prompt".to_owned());
        wan.expanded_source_hash = Some(wan.expansion_fingerprint("llm-a"));
        assert!(wan.needs_prompt_expansion("llm-a"));
        wan.expanded_negative_prompt = Some("blurry, warp".to_owned());
        assert!(!wan.needs_prompt_expansion("llm-a"));
    }

    #[test]
    fn new_adapters_route_prompt_expansion_negative_json_and_vision_i2t() {
        let mut ltx = WorkItem::new_video("wi-ltx", "LTX River");
        ltx.adapter = ModelAdapter::LtxVideo;
        ltx.model_id = "Lightricks/LTX-2.5-Diffusers".to_owned();
        ltx.expand_prompt = true;
        ltx.expand_negative_prompt = true;
        let (sys_ltx, _) = build_expansion_messages(&ltx);
        assert!(sys_ltx.contains("LTX-2"));
        assert!(sys_ltx.contains("audio"));
        let parsed = parse_expansion_response(
            &ltx,
            r#"{"prompt": "Camera tracks a clear mountain river with rushing water audio.", "negative_prompt": "blurry, jittery"}"#,
        )
        .unwrap();
        assert!(parsed.prompt.contains("mountain river"));
        assert_eq!(parsed.negative_prompt.as_deref(), Some("blurry, jittery"));

        let mut sdxl = WorkItem::new_image("wi-sdxl", "SDXL Shot");
        sdxl.adapter = ModelAdapter::Sdxl;
        sdxl.model_id = "stabilityai/stable-diffusion-xl-base-1.0".to_owned();
        sdxl.expand_prompt = true;
        sdxl.expand_negative_prompt = true;
        let (sys_sdxl, _) = build_expansion_messages(&sdxl);
        assert!(sys_sdxl.contains("Stable Diffusion XL"));
        assert!(sdxl.needs_prompt_expansion("llm-a"));

        let (vis_ltx, _) = build_vision_describe_messages(ModelAdapter::LtxVideo, 0, "First Frame");
        assert!(vis_ltx.contains("LTX-2"));
        let (vis_sdxl, _) = build_vision_describe_messages(ModelAdapter::Sdxl, 0, "Reference");
        assert!(vis_sdxl.contains("Stable Diffusion"));
    }

    #[test]
    fn audio_prompt_expansion_injects_video_context_and_parses_negative_json() {
        let mut vid = WorkItem::new_video("vid-fire", "Fireplace Cat");
        vid.prompt = "Orange tabby cat sleeping beside a crackling stone fireplace.".to_owned();
        vid.audio.enabled = true;
        vid.audio
            .select_model("stabilityai/stable-audio-open-1.0".to_owned());
        vid.audio.prompt = "cozy fire sounds".to_owned();
        vid.audio.expand_prompt = true;
        vid.audio.expand_negative_prompt = true;

        let (sys, usr) = build_audio_expansion_messages(&vid);
        assert!(sys.contains("Stable Audio Open"));
        assert!(sys.contains("PACKAGED AUDIO PROMPTING GUIDE"));
        assert!(usr.contains("crackling stone fireplace"));
        assert!(usr.contains("cozy fire sounds"));

        let parsed = parse_audio_expansion_response(
            &vid,
            r#"{"prompt": "Close-miked crackling hearth fire with soft popping embers and quiet warm room tone", "negative_prompt": "music, speech, distortion, clipping"}"#,
        )
        .unwrap();
        assert!(parsed.prompt.contains("hearth fire"));
        assert_eq!(
            parsed.negative_prompt.as_deref(),
            Some("music, speech, distortion, clipping")
        );

        // MusicGen does not use negative prompts.
        vid.audio
            .select_model("facebook/musicgen-stereo-medium".to_owned());
        let (sys_mg, _) = build_audio_expansion_messages(&vid);
        assert!(sys_mg.contains("MusicGen"));
        assert!(!sys_mg.contains("negative_prompt"));
    }
}
