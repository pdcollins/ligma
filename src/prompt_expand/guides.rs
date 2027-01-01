//! Model-specific runtime prompt contracts, distilled guides, output sanitization,
//! and response parsers for local LLM prompt expansion.

use serde::Deserialize;
use std::path::Path;

use crate::project::{InputRole, ModelAdapter, PromptFormat, WorkInput, WorkItem};

use super::ExpandedPromptResult;
use super::ideogram_json::{
    ideogram_edit_response_format, ideogram_t2i_response_format,
    prompt_and_negative_response_format, validate_and_format_edit, validate_and_format_t2i,
};

#[cfg(test)]
pub const GUIDE_GENERAL: &str = include_str!("../../docs/context/prompt-engineering.md");
#[cfg(test)]
pub const GUIDE_IDEOGRAM_JSON: &str = include_str!("../../docs/context/ideogram-4.6-json.md");
#[cfg(test)]
pub const GUIDE_WAN22: &str = include_str!("../../docs/context/wan22-prompting.md");
#[cfg(test)]
pub const GUIDE_MINIMAX_H3: &str = include_str!("../../docs/context/minimax-h3-prompting.md");

const UNIVERSAL_TUNING_RULES: &str = "\
Adaptive Tuning Rules:\n\
- If the user's prompt is a short stub (<15 words), expand it into concrete visual/sonic specifics (materials, lighting, composition, motion) tailored to the target model.\n\
- If the user's prompt is already detailed (>=40 words or structured clauses), act as a conservative prompt tuner: preserve 100% of their subjects, actions, camera specs, colors, and constraints while optimizing phrasing for the model's encoder and removing tag-soup spam (`8k`, `masterpiece`, `best quality`, `unreal engine`) or negative phrasing (`no blur`, `without ...`) inside positive prompts.\n\
- Always preserve any exact double-quoted text literals (signage, titles, logos, spoken dialogue) verbatim.\n\
- Never output markdown fences, headings, labels (`Prompt:`, `Expanded Prompt:`), or conversational preamble.";

const RUNTIME_IDEOGRAM_T2I_RULES: &str = "\
Ideogram 4.6 T2I JSON Schema (keep total compact JSON <= 4,500 chars):\n\
Exact top-level key order:\n\
1. \"high_level_description\" (required string): 1–2 sentence full-scene summary.\n\
2. \"style_description\" (optional object): pick EITHER \"photo\" OR \"art_style\" (never both).\n\
   - Photo key order: \"aesthetics\", \"lighting\", \"photo\", \"medium\", \"color_palette\"\n\
   - Non-photo key order: \"aesthetics\", \"lighting\", \"medium\", \"art_style\", \"color_palette\"\n\
   - \"color_palette\": up to 16 uppercase #RRGGBB hex strings.\n\
3. \"compositional_deconstruction\" (required object):\n\
   - \"background\" (required string): environment/setting only.\n\
   - \"elements\" (required array, most important first):\n\
     - Object: {\"type\": \"obj\", \"bbox\": [y_min, x_min, y_max, x_max], \"desc\": \"...\", \"color_palette\": [...]}\n\
     - Text: {\"type\": \"text\", \"bbox\": [y_min, x_min, y_max, x_max], \"text\": \"EXACT VERBATIM TEXT\", \"desc\": \"...\", \"color_palette\": [...]}\n\
   - \"bbox\" (optional) uses 0..1000 normalized grid with y BEFORE x ([0,0] = top-left; y_min < y_max, x_min < x_max). Element \"color_palette\" accepts up to 5 #RRGGBB hexes.\n\
Do not invent unrequested text overlays.";

const RUNTIME_IDEOGRAM_EDIT_RULES: &str = "\
Ideogram 4.6 Image-Editing JSON Schema (`instruction_caption`, <= 4,500 chars):\n\
CRITICAL: NEVER include `bbox` or numeric coordinates in edit JSON. Refer to inputs strictly as \"image 1\", \"image 2\", etc.\n\
Exact top-level key order:\n\
1. \"high_level_instruction\" (string): one focused sentence relative to \"image 1\" (and \"image 2\", ...).\n\
2. \"content_change_instructions\" (array of {\"type\": \"object_modify\", \"desc\": \"...\"}).\n\
3. \"content_that_stay_the_same\" (array of {\"type\": \"object_reference:object_same\", \"desc\": \"...\"}).\n\
4. \"style_change_instructions\" (array; [] if style stays identical).\n\
5. \"style_that_stay_the_same\" (array of {\"type\": \"style_reference\", \"desc\": \"...\"}).";

const RUNTIME_WAN22_RULES: &str = "\
Wan 2.2 Prompting Rules (UMT5-XXL):\n\
1. Subject & Visual Anchors (front-loaded — early tokens carry highest weight): name subjects and 2–3 distinct visible wardrobe/appearance details.\n\
2. Action & Pacing: qualify motion speed clearly (slowly, gently, steadily, naturally) with concrete physical/ocular micro-mechanics rather than broad labels.\n\
3. Camera & Framing: match the user's requested camera behavior explicitly (use locked-off static tripod phrasing ONLY when a static/fixed shot is requested or implied; if the user requests camera motion such as tracking, panning, dolly, or drone flight, describe one smooth continuous trajectory).\n\
4. Lighting & Live-Action Realism: concrete light direction, natural textures, authentic fabric/skin detail; zero CGI/SD buzzwords (`8k`, `masterpiece`, `hyperrealistic`).\n\
- For I2V: anchor key start-frame traits so clothing/identity do not morph.\n\
- For Multi-Clip Continuity (when Prior Clip Prompt is provided): keep subject/wardrobe/lighting/camera phrasing lexically consistent and advance only the next bridged action beat.\n\
- When CFG <= 1.0 (distilled/Lightning), state key motion/preservation boundaries positively inside the prompt because negative_prompt is bypassed.";

const RUNTIME_MINIMAX_H3_BASE_RULES: &str = "\
MiniMax-H3 Base Mode Structure (T2VA / I2VA / FL2VA / L2VA):\n\
1. Required sections in exact order (separated by blank lines; if a keyframe alignment line is required for this mode, place it on line 1 followed by a blank line):\n\
   integrated_multimodal_description: [Shot 1] <Style>, <initial composition>...\n\
   overall_soundscape: <1–4 English sentences of ambient sound, physical Foley, and non-verbal human sounds across the clip; use N/A only if explicitly silent>\n\
   non_diegetic_music: <1–3 English sentences of audience-only background music specifying instrumentation, tempo, rhythm, and dynamics — NO abstract mood words; use N/A if none>\n\
2. Shots & cuts: `[Shot 1]` has NO timestamp and opens with overall style (`Live-action, cinematic`, `3D CG`, `2D-animated`, `claymation`, `watercolor`, `vintage film`) + initial composition. Later shots open with strictly increasing `[Shot N] At MM:SS.mmm, the camera cuts to ...` within the clip duration; prefer camera motion over cuts for small angle/distance shifts.\n\
3. Camera motion (inline natural English, never tag-stacked): use `Zoom In/Out`, `Push In/Pull Out`, `Pan Left/Right`, `Truck Left/Right`, `Tilt Up/Down`, `Pedestal Up/Down`, `Arc Shot`, `Tracking Shot`, `Static Shot`, `Shake Slightly/Strongly`, `POV`, or `Roll Clockwise/Counterclockwise`, adding `with small/large amplitude` and/or `at slow/fast speed` only when meaningful.\n\
4. Speakers, dialogue & voiceover: assign global stable IDs `(S1)`, `(S2)` (or `(S1,S2)` for group speech; non-speaking subjects get no ID). Put speaker identity, voice timbre/pace, action, and `(Sx)` outside `<d>`, and put ONLY `[Language]` + exact verbatim spoken words inside `<d>[English] ...</d>` (preserve original language; never translate/paraphrase). For voiceover, write `says in an off-screen voiceover: <d>[Language] ...</d> while his/her lips remain completely closed.`. Use `<scenetrans>` when speech crosses a cut (with continuity phrasing) and `<cutoff>` if truncated at clip end.\n\
5. On-screen text & sound layers: quote visible signs/subtitles verbatim in English double quotes (`\"...\"`). Keep dialogue, singing, and diegetic music inside `integrated_multimodal_description` — never repeat them in `overall_soundscape` or `non_diegetic_music`. Write all sections in English (preserving original language only inside `<d>` and quoted visible text).";

const RUNTIME_MINIMAX_H3_REF_RULES: &str = "\
MiniMax-H3 Full-Reference Structure (Ref2VA):\n\
1. Required six sections in exact order (separated by blank lines):\n\
   subject_definitions:\n\
   summary:\n\
   retention_analysis:\n\
   detailed_description:\n\
   overall_soundscape:\n\
   non_diegetic_music:\n\
2. Reference labels (keep identical across every section):\n\
   - `<Subject N>`: reusable visible content abstracted from reference assets (people, objects, scenes, clothing, style, motion); cite source `<Picture i>` / `<Video k>` inside its definition rather than creating a redundant standalone `<Picture i>` line.\n\
   - `<Picture N>`: standalone line ONLY when the image is a concrete first/key/last frame or storyboard anchor.\n\
   - `<Video N>`: whole-video editing source, continuation start, or cut/pacing structure.\n\
   - `<Audio N>`: standalone audio asset or enabled video audio track (numbered independently from `<Video N>`); if bound to a speaker, reuse their global `(Sx)` ID (e.g. `<Audio 1> is the voice-timbre reference for <Subject 1> (S1).`).\n\
3. `summary:` opens with `[task type + ...]` using only active roles (`keyframe completion`, `reference generation`, `video editing`, `video continuation`, `audio reuse`, `audio reference`). Direct video edits open after the prefix with `The target video is an edited version of <Video 1>.`.\n\
4. `retention_analysis:` one line per defined label (NEVER write `(Sx)` here): visible labels use `fully_preserved`, `partially_preserved`, `attribute_transfer`, or `weak_reference`; `<Audio N>` uses `fully_copy`, `partially_copy`, `reference`, or `weak_reference`.\n\
5. `detailed_description:` opens with 1–2 English style sentences BEFORE `[Shot 1]`, then shot-by-shot visuals, actions, camera motion (inline type + optional small/large amplitude + slow/fast speed), sound, and dialogue inserting labels naturally (`[Shot N] At MM:SS.mmm` for cuts). Speaking subjects use `<Subject N> (Sx)` + `<d>[Language] ...</d>` (voiceover adds `while his/her lips remain completely closed`; `<scenetrans>` across cuts, `<cutoff>` at end). Lyrics inside a directly reused BGM track use `<Audio N>` without inventing `(Sx)`.\n\
6. Sound layers: dialogue/singing/diegetic music stay in `detailed_description`; `overall_soundscape:` summarizes ambient/Foley/non-verbal sounds (or `N/A` if silent); `non_diegetic_music:` describes audience-only score by instrumentation, tempo, rhythm, and dynamics without abstract mood words (or `N/A`). Cite `<Audio N>` in whichever layer matches its audio role.";

const RUNTIME_AUDIO_RULES: &str = "\
Audio Prompting Rules:\n\
- Translate visual scene actions into audible sound sources (foreground Foley/events + ambient room tone/weather + acoustic character like close-miked, dry, warm, reverberant).\n\
- Strip all purely visual photography/camera jargon (`50mm lens`, `bokeh`, `4k`, `photorealistic`, `locked-off camera`).\n\
- Never contradict user intent (do not add music to natural Foley, or vocals to instrumental music).";

/// Returns whether Classifier-Free Guidance is actively evaluating `negative_prompt` at runtime.
pub fn effective_supports_negative(item: &WorkItem) -> bool {
    item.effective_supports_negative()
}

/// Returns the optional `response_format` JSON Schema to enforce structured LLM output.
pub fn expansion_response_format(item: &WorkItem) -> Option<serde_json::Value> {
    if item.adapter == ModelAdapter::Ideogram46 && item.prompt_format == PromptFormat::IdeogramJson
    {
        return if item.inputs.is_empty() {
            Some(ideogram_t2i_response_format())
        } else {
            Some(ideogram_edit_response_format())
        };
    }
    if effective_supports_negative(item) && item.expand_negative_prompt {
        return Some(prompt_and_negative_response_format());
    }
    None
}

/// Returns the optional `response_format` JSON Schema for audio prompt expansion.
pub fn audio_expansion_response_format(item: &WorkItem) -> Option<serde_json::Value> {
    let audio = &item.audio;
    if audio.effective_supports_negative() && audio.expand_negative_prompt {
        Some(prompt_and_negative_response_format())
    } else {
        None
    }
}

fn aspect_orientation_label(width: u32, height: u32) -> &'static str {
    if height > width.saturating_mul(11) / 10 {
        "vertical portrait — compose framing vertically; never describe wide horizontal/panoramic framing"
    } else if width > height.saturating_mul(11) / 10 {
        "horizontal landscape"
    } else {
        "square 1:1"
    }
}

fn input_is_audio_path(inp: &WorkInput) -> bool {
    if inp.role() == InputRole::AudioReference {
        return true;
    }
    let path = match inp {
        WorkInput::AssetFile { path, .. } => path.as_str(),
        _ => return false,
    };
    let lower = path.to_ascii_lowercase();
    lower.ends_with(".wav")
        || lower.ends_with(".mp3")
        || lower.ends_with(".flac")
        || lower.ends_with(".ogg")
        || lower.ends_with(".m4a")
        || lower.ends_with(".aac")
}

fn input_is_video_path(inp: &WorkInput) -> bool {
    if inp.role() == InputRole::VideoClip {
        return true;
    }
    let path = match inp {
        WorkInput::AssetFile { path, .. } => path.as_str(),
        _ => return false,
    };
    let lower = path.to_ascii_lowercase();
    lower.ends_with(".mp4")
        || lower.ends_with(".mov")
        || lower.ends_with(".webm")
        || lower.ends_with(".mkv")
}

/// Computes the exact model-native reference label for each attached input.
pub fn reference_tag_for_input(
    adapter: ModelAdapter,
    model_id: &str,
    inputs: &[WorkInput],
    idx: usize,
) -> String {
    let role = inputs
        .get(idx)
        .map(|i| i.role())
        .unwrap_or(InputRole::Reference);
    let lower = model_id.to_ascii_lowercase();
    match role {
        InputRole::FirstFrame => return "First Frame".to_owned(),
        InputRole::LastFrame => return "Last Frame".to_owned(),
        _ => {}
    }
    match adapter {
        ModelAdapter::QwenImageEdit => format!("Picture {}", idx + 1),
        ModelAdapter::QwenImage if lower.contains("2.1") || lower.contains("2_1") => {
            format!("<image{}>", idx + 1)
        }
        ModelAdapter::Flux3Klein | ModelAdapter::Ideogram46 => format!("image {}", idx + 1),
        ModelAdapter::MiniMaxH3 => {
            let mut img_n = 0usize;
            let mut vid_n = 0usize;
            let mut aud_n = 0usize;
            for (i, inp) in inputs.iter().enumerate() {
                if matches!(
                    inp.role(),
                    InputRole::FirstFrame | InputRole::LastFrame | InputRole::Lora
                ) {
                    continue;
                }
                if input_is_audio_path(inp) {
                    aud_n += 1;
                    if i == idx {
                        return format!("<Audio {aud_n}>");
                    }
                } else if input_is_video_path(inp) {
                    vid_n += 1;
                    if i == idx {
                        return format!("<Video {vid_n}>");
                    }
                } else {
                    img_n += 1;
                    if i == idx {
                        return format!("<Picture {img_n}>");
                    }
                }
            }
            format!("<Picture {}>", idx + 1)
        }
        _ => format!("Reference {}", idx + 1),
    }
}

fn format_attached_inputs_section(item: &WorkItem) -> String {
    if item.inputs.is_empty() {
        return "None (text-only generation)".to_owned();
    }
    let mut lines = Vec::with_capacity(item.inputs.len());
    for (idx, inp) in item.inputs.iter().enumerate() {
        let tag = reference_tag_for_input(item.adapter, &item.model_id, &item.inputs, idx);
        let src = match inp {
            WorkInput::AssetFile { path, role } => format!("asset `{path}` ({})", role.label()),
            WorkInput::WorkItemOutput { work_item_id, role } => {
                format!("upstream `{work_item_id}` ({})", role.label())
            }
            WorkInput::OutputRef { output_id, role } => {
                format!("prior output `{output_id}` ({})", role.label())
            }
        };
        let desc = item.input_description(idx).trim();
        if desc.is_empty() {
            lines.push(format!("- {tag} [{src}]"));
        } else {
            lines.push(format!("- {tag} [{src}]: {desc}"));
        }
    }
    lines.join("\n")
}

fn resolve_base_user_prompt(item: &WorkItem, project_root: Option<&Path>) -> String {
    if let Some(root) = project_root
        && let Some(pf) = item
            .prompt_file
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        && crate::project::validate_relative_path("prompt_file", pf).is_ok()
        && let Ok(text) = std::fs::read_to_string(root.join(pf))
        && !text.trim().is_empty()
    {
        return text.trim().to_owned();
    }
    item.prompt.trim().to_owned()
}

fn wrap_output_format(base_contract: &str, expand_neg: bool) -> String {
    if expand_neg {
        format!(
            "{base_contract}\n\
             Also craft a focused negative prompt targeting concrete artifacts to avoid.\n\
             Output ONLY a valid JSON object with exactly two string fields: \
             {{\"prompt\": \"...\", \"negative_prompt\": \"...\"}} (no markdown fences or commentary)."
        )
    } else {
        format!(
            "{base_contract}\n\
             Output ONLY the final expanded prompt text, with no markdown fences, labels, or preamble."
        )
    }
}

/// Builds the `(system_prompt, user_message)` pair sent to `llama-server` for a work item.
#[cfg(test)]
pub fn build_expansion_messages(item: &WorkItem) -> (String, String) {
    build_expansion_messages_with_context(item, None, None)
}

/// Builds the `(system_prompt, user_message)` pair with optional `project_root` (for `prompt_file`)
/// and `upstream_prompt` (for multi-clip video continuity).
pub fn build_expansion_messages_with_context(
    item: &WorkItem,
    project_root: Option<&Path>,
    upstream_prompt: Option<&str>,
) -> (String, String) {
    let caps = item.adapter.capabilities(&item.model_id);
    let supports_neg = effective_supports_negative(item);
    let expand_neg = supports_neg && item.expand_negative_prompt;
    let lower_model = item.model_id.to_ascii_lowercase();
    let has_inputs = !item.inputs.is_empty();
    let has_first = item
        .inputs
        .iter()
        .any(|i| matches!(i.role(), InputRole::FirstFrame | InputRole::Reference));
    let has_last = item.inputs.iter().any(|i| i.role() == InputRole::LastFrame);

    let (guide_block, output_contract): (&str, String) = match item.adapter {
        ModelAdapter::Flux3Klein => {
            let is_base = lower_model.contains("base");
            let tier = if is_base {
                "FLUX.3 Image Klein Base (undistilled 5.6B DiT + Qwen3-VL-4B, 50 steps, CFG 3.5)"
            } else {
                "FLUX.3 Image Klein (step-distilled 5.6B flow-map DiT + Qwen3-VL-4B, 16 steps, CFG-free)"
            };
            let task = if has_inputs {
                format!(
                    "Target model: {tier} — multi-reference image editing & composition (up to 10 references).\n\
                     Write ONE continuous English prose block (~70–160 words) describing either a concrete imperative edit \
                     with explicit end states, knock-on lighting/shadow effects, and a closing preservation clause naming what stays unchanged, \
                     OR a complete target-scene caption combining elements from the attached references by ordinal (e.g. 'the first image', 'the second image', or 'image 1', 'image 2'). \
                     Preserve any double-quoted on-image text verbatim with font/color/placement, attach `#RRGGBB` hex colors directly to objects if requested, \
                     and preserve any user-supplied bounding-box JSON array verbatim at the end if present. State all constraints positively."
                )
            } else {
                format!(
                    "Target model: {tier} — text-to-image (trained on rich full-scene captions).\n\
                     Write ONE continuous, self-contained English prose block (~100–220 words) in the generative voice (never 'this image shows' or 'we can see'). \
                     Open with medium and style (e.g. 'Full-color outdoor photograph, ...', 'Studio photograph, ...'), then scene, lighting, camera framing, \
                     and subjects with concrete colors, materials, pose, clothing, and frame-relative layout ('On the left, ...', 'In the background, ...'). \
                     Transcribe rendered text verbatim in double quotes with typography and placement, tie any `#RRGGBB` hex colors to named objects, \
                     avoid hollow buzzwords ('8k', 'masterpiece'), and state all constraints positively."
                )
            };
            ("", wrap_output_format(&task, is_base && expand_neg))
        }
        ModelAdapter::Flux2KleinKv => {
            let is_base = lower_model.contains("base");
            let is_4b = lower_model.contains("4b") && !lower_model.contains("9b");
            let task = if is_base {
                let (tier, budget) = if is_4b {
                    (
                        "FLUX.2-klein-base-4B (undistilled 4B DiT + Qwen3-4B, ~40–50 steps, true CFG)",
                        "2–3 clear sentences (~35–75 words)",
                    )
                } else {
                    (
                        "FLUX.2-klein-base-9B (undistilled 9B DiT + Qwen3-8B, ~40–50 steps, true CFG)",
                        "2–4 rich sentences (~45–110 words)",
                    )
                };
                if has_inputs {
                    format!(
                        "Target model: {tier} — multi-reference image generation & editing.\n\
                         Write {budget} of vivid natural prose weaving subjects/attributes from the attached references naturally \
                         (do NOT emit literal 'Reference 1:' headers). Specify action, materials, lighting direction, and camera framing."
                    )
                } else {
                    format!(
                        "Target model: {tier} — text-to-image.\n\
                         Write {budget} of vivid natural prose describing subject, composition, setting, materials, lighting direction, and camera framing. \
                         Preserve any double-quoted signage text verbatim."
                    )
                }
            } else {
                let (tier, budget, density_rule) = if is_4b {
                    (
                        "FLUX.2-klein-4B (step-distilled 4–8 step 4B DiT, CFG-free)",
                        "1–2 tight, high-signal sentences (~25–55 words)",
                        "Front-load one clear subject, action, lighting mood, and framing; omit minor secondary background clutter so 4-step convergence stays crisp.",
                    )
                } else {
                    (
                        "FLUX.2-klein 9B (step-distilled 4–8 step 9B DiT + Qwen3-8B, CFG-free)",
                        "1–3 crisp, high-signal sentences (~30–75 words)",
                        "Front-load the primary subject, action, and framing; prioritize 3–4 defining visual details rather than over-packing competing background micro-details that blur in 4 steps. State all constraints positively.",
                    )
                };
                if has_inputs {
                    format!(
                        "Target model: {tier} — fast KV-cached multi-reference editing.\n\
                         Write {budget} of natural prose weaving subjects/attributes from the attached references seamlessly \
                         (do NOT emit literal 'Reference 1:' headers). {density_rule}"
                    )
                } else {
                    format!(
                        "Target model: {tier} — fast text-to-image.\n\
                         Write {budget} of natural prose describing subject, action, setting, materials, lighting, and camera framing. \
                         {density_rule} Preserve any double-quoted signage text verbatim."
                    )
                }
            };
            ("", wrap_output_format(&task, expand_neg))
        }
        ModelAdapter::Flux2Dev => {
            let task = if has_inputs {
                "Target model: FLUX.2-dev (flagship 32B rectified-flow DiT + Mistral 3 encoder, 28–50 steps, guidance-distilled / no negative prompt).\n\
                 Write 2–4 rich, literal sentences (~55–130 words) leveraging Mistral 3's deep spatial and compositional comprehension: \
                 combine attached references seamlessly (no literal 'Reference 1:' headers), define layered foreground/midground/background layout, \
                 surface materials, light direction and falloff, lens/depth-of-field optics, exact color fidelity, and verbatim double-quoted text. \
                 When retuning a detailed prompt, preserve fine spatial and material nuances rather than over-compressing. State all constraints positively."
            } else {
                "Target model: FLUX.2-dev (flagship 32B rectified-flow DiT + Mistral 3 encoder, 28–50 steps, guidance-distilled / no negative prompt).\n\
                 Write 2–4 rich, literal sentences (~55–130 words) leveraging Mistral 3's deep spatial and world comprehension: \
                 specify layered foreground/midground/background composition, subject posture/expression, tactile materials, light direction and falloff, \
                 camera optics/depth of field, exact color palette cues, and verbatim double-quoted typography when requested. \
                 When retuning a detailed prompt, preserve fine compositional details rather than over-compressing. State all constraints positively."
            };
            ("", wrap_output_format(task, false))
        }
        ModelAdapter::Flux1 => {
            let is_kontext = lower_model.contains("kontext");
            let is_schnell = lower_model.contains("schnell");
            let task = if is_kontext && has_inputs {
                "Target model: FLUX.1-Kontext-dev (surgical single-reference image editing, CFG-free).\n\
                 Use Attached Input Analysis only to identify target elements accurately — do NOT dump a static caption. \
                 Write a direct, explicit edit instruction specifying exactly what changes and what must stay identical \
                 (identity, pose, camera framing, lighting, background)."
            } else if is_schnell {
                "Target model: FLUX.1-schnell (4-step T2I/Img2Img; CLIP-L 77-tok pooled + T5 256-tok max).\n\
                 Front-load core subject and medium in the opening clause and keep total length concise (<= 120 words, 1–3 sentences)."
            } else if has_inputs {
                "Target model: FLUX.1-dev Img2Img (strength-guided transformation; CLIP-L + T5-XXL).\n\
                 Describe the desired transformed target image in vivid natural prose (1–3 sentences), front-loading subject & medium."
            } else {
                "Target model: FLUX.1-dev (rectified-flow T2I; CLIP-L 77-tok pooled + T5-XXL 512-tok).\n\
                 Front-load core subject and style in sentence 1, then expand setting, materials, lighting, and lens in 1–3 vivid sentences."
            };
            ("", wrap_output_format(task, false))
        }
        ModelAdapter::Ideogram46 => match item.prompt_format {
            PromptFormat::IdeogramJson => {
                if has_inputs {
                    (
                        RUNTIME_IDEOGRAM_EDIT_RULES,
                        "Target model: Ideogram 4.6 in strict Image-Editing JSON mode (`instruction_caption`).\n\
                         Convert the user's edit request into a valid 5-key `instruction_caption` JSON object referencing \"image 1\" (and \"image 2\", ...).\n\
                         NEVER include `bbox` or numeric coordinates. Output ONLY a single valid JSON object with no markdown fences or extra text."
                            .to_owned(),
                    )
                } else {
                    (
                        RUNTIME_IDEOGRAM_T2I_RULES,
                        "Target model: Ideogram 4.6 in strict T2I JSON layout mode.\n\
                         Convert and enrich the user prompt into a valid Ideogram 4.6 T2I JSON object following exact top-level and nested key order, \
                         valid 0..1000 `[y_min, x_min, y_max, x_max]` bboxes, valid #RRGGBB hexes, and total compact length <= 4,500 chars.\n\
                         Output ONLY a single valid JSON object with no markdown fences or extra text."
                            .to_owned(),
                    )
                }
            }
            PromptFormat::Plain => {
                let task = if has_inputs {
                    "Target model: Ideogram 4.6 (natural-language image editing; 12-step CFG-free).\n\
                     Refer strictly to inputs as \"image 1\", \"image 2\", etc. State one focused edit clearly and explicitly \
                     preserve untouched identity, pose, lighting, and background."
                } else {
                    "Target model: Ideogram 4.6 (natural-language T2I; 12-step CFG-free).\n\
                     Write clean composition prose with exact double-quoted text for any requested signage/typography, concrete lighting, and materials."
                };
                ("", wrap_output_format(task, false))
            }
        },
        ModelAdapter::QwenImageEdit => {
            let cfg_note = if supports_neg {
                "Active True CFG with negative prompt."
            } else {
                "True CFG <= 1.0 (distilled/Lightning mode — negative prompt is inactive; encode all preservation boundaries positively)."
            };
            let task = format!(
                "Target model: Qwen-Image-Edit-2511 (20B instruction-driven multi-reference editing; {cfg_note}).\n\
                 Anchor attached images strictly as `Picture 1`, `Picture 2`, etc. (matching QwenImageEditPlusPipeline's native tokens). \
                 Use Attached Input Analysis only to disambiguate objects — do NOT output a static caption prefix. \
                 Lead with the imperative edit action (Change / Replace / Remove / Add), give concrete material/spatial details, \
                 and finish with an explicit preservation clause (face, pose, lighting, unchanged background)."
            );
            ("", wrap_output_format(&task, expand_neg))
        }
        ModelAdapter::QwenImage => {
            let is_21 = lower_model.contains("2.1") || lower_model.contains("2_1");
            let is_2512 = lower_model.contains("2512");
            let task = if is_21 && has_inputs {
                "Target model: Qwen-Image-2.1 (7B unified multi-reference image editing, up to 10 refs, CFG-free).\n\
                 Anchor references using Qwen-Image-2.1's native `<image1>`, `<image2>`, ... tags. \
                 Write a clear imperative edit + explicit preservation prompt (1–3 sentences) with concrete materials, lighting, and exact quoted typography."
                    .to_owned()
            } else if is_21 {
                "Target model: Qwen-Image-2.1 (7B unified T2I & bilingual typography, CFG-free).\n\
                 Write vivid, literal natural prose (2–3 sentences, ~40–95 words) covering subject, composition, materials, lighting, and exact double-quoted text when requested."
                    .to_owned()
            } else {
                let tier = if is_2512 {
                    "Qwen-Image-2512 (20B photorealism, fine texture & bilingual typography specialist)"
                } else {
                    "Qwen-Image (20B foundational T2I & bilingual typography)"
                };
                let cfg_note = if supports_neg {
                    "True CFG active with negative prompt."
                } else {
                    "True CFG <= 1.0 (negative prompt inactive — state all quality/avoidance rules positively)."
                };
                format!(
                    "Target model: {tier}; {cfg_note}\n\
                     Write rich, literal natural prose (2–4 sentences, ~50–120 words) detailing subject, layout, fine surface textures, lighting, and exact double-quoted typography when requested."
                )
            };
            ("", wrap_output_format(&task, expand_neg))
        }
        ModelAdapter::ZImage => {
            let is_turbo = lower_model.contains("turbo");
            let task = if is_turbo {
                if has_inputs {
                    "Target model: Z-Image-Turbo (8-step CFG-free photorealistic Img2Img).\n\
                     Describe the target transformed image in 1–3 concrete natural sentences (subject, materials, lighting, framing, exact quoted text)."
                } else {
                    "Target model: Z-Image-Turbo (8-step CFG-free photorealistic 6B DiT).\n\
                     Write concrete, vivid natural prose (1–3 sentences) covering subject, materials, lighting, camera framing, and exact quoted typography."
                }
            } else {
                "Target model: Z-Image Base (6B single-stream DiT with CFG & negative prompt).\n\
                 Write crisp natural prose (2–3 sentences) with vivid textures, lighting, camera optics, and exact double-quoted typography when requested."
            };
            ("", wrap_output_format(task, expand_neg))
        }
        ModelAdapter::Sdxl => {
            let is_turbo = lower_model.contains("turbo");
            let task = if is_turbo {
                "Target model: SDXL-Turbo (1–4 step distilled, CFG-free; dual CLIP 77-token HARD limit).\n\
                 STRICT LENGTH BUDGET: 20–35 words total. Front-load subject, medium/style, framing, and lighting directly with positive phrasing only."
            } else {
                "Target model: Stable Diffusion XL (SDXL; dual CLIP 77-token HARD truncation limit).\n\
                 STRICT LENGTH BUDGET: 30–50 words total (<= 70 tokens including commas). \
                 Front-load main subject, medium/style, framing, lighting, and key textures concisely. Never exceed 50 words."
            };
            ("", wrap_output_format(task, expand_neg))
        }
        ModelAdapter::Sd15 => {
            let is_turbo = lower_model.contains("turbo");
            let task = if is_turbo {
                "Target model: Stable Diffusion 1.5 Turbo (distilled, CFG-free; CLIP 77-token HARD limit).\n\
                 STRICT LENGTH BUDGET: 20–35 words total. Front-load subject, style, framing, and lighting directly with positive phrasing only."
            } else {
                "Target model: Stable Diffusion 1.5 (CLIP ViT-L/14 77-token HARD truncation limit).\n\
                 STRICT LENGTH BUDGET: 25–45 words total (<= 65 tokens including commas). \
                 Front-load main subject, medium/style, framing, and lighting compactly. Never exceed 45 words."
            };
            ("", wrap_output_format(task, expand_neg))
        }
        ModelAdapter::Sd35 => {
            let is_turbo = lower_model.contains("turbo");
            let task = if is_turbo {
                "Target model: Stable Diffusion 3.5 Large-Turbo (4-step MMDiT-X, CLIP 77-tok + T5 256-tok, CFG-free).\n\
                 Front-load core subject and style in sentence 1 (<= 45 words for dual CLIP) and keep total prompt 50–120 words."
            } else {
                "Target model: Stable Diffusion 3.5 (MMDiT-X with dual CLIP 77-tok + T5-XXL 256-tok + CFG).\n\
                 Front-load core subject, action, and art medium in sentence 1 (<= 45 words for dual CLIP), \
                 then detail composition, textures, lighting, and exact quoted text within 50–140 words total."
            };
            ("", wrap_output_format(task, expand_neg))
        }
        ModelAdapter::HiDreamI1 => {
            let is_distilled = lower_model.contains("dev") || lower_model.contains("fast");
            let task = if is_distilled {
                "Target model: HiDream-I1 (Dev / Fast distilled 17B DiT, CFG-free; 256-token encoder cap).\n\
                 Front-load subject and medium in sentence 1 (<= 45 words for dual CLIP) and keep total prompt 50–140 words with concrete visual/material/lighting detail."
            } else {
                "Target model: HiDream-I1-Full (17B sparse DiT with Llama-3.1 + T5 + dual CLIP; 256-token cap).\n\
                 Front-load subject and medium in sentence 1 (<= 45 words for dual CLIP) and write rich, precise natural prose (50–140 words)."
            };
            ("", wrap_output_format(task, expand_neg))
        }
        ModelAdapter::Wan22 => {
            let is_a14b = lower_model.contains("a14b") || lower_model.contains("14b");
            let is_13b = lower_model.contains("1.3b");
            let supports_flf2v = is_a14b || lower_model.contains("flf2v");
            let mode_note = if has_first && has_last && supports_flf2v {
                "Mode: First-Last-Frame Video Bridge (FLF2V) — describe a smooth, continuous physical trajectory starting from First Frame and arriving naturally at Last Frame."
            } else if has_first {
                "Mode: Image-to-Video (I2V) — anchor 2–3 key visible traits from First Frame in Layer 1 and direct exact natural motion."
            } else {
                "Mode: Text-to-Video (T2V) — establish subject, environment, motion, lighting, and camera behavior vividly."
            };
            let cfg_note = if !supports_neg {
                " Distilled/Lightning mode (CFG <= 1.0): negative_prompt is bypassed — state key motion stability and wardrobe-preservation boundaries positively in Layer 2."
            } else {
                ""
            };
            let task = if is_a14b {
                format!(
                    "Target model: Wan 2.2 I2V-A14B (flagship 27B MoE: High-Noise macro motion/layout expert + Low-Noise tactile detail expert; UMT5-XXL, 60–110 words).{cfg_note}\n\
                     {mode_note}\n\
                     Follow the 4-layer formula in order: (1) Subject + exact wardrobe/appearance anchors, (2) Primary action, pacing, and realistic secondary physics (hair, fabric, water, atmospheric particles), \
                     (3) Camera behavior & framing (respect requested camera movement OR static tripod), (4) Lighting interaction, fine skin/fabric texture, and live-action realism."
                )
            } else if is_13b {
                format!(
                    "Target model: Wan 2.1 1.3B (compact 1.3B dense video model; UMT5-XXL, 35–60 words).{cfg_note}\n\
                     {mode_note}\n\
                     Follow the 4-layer formula compactly in 2 sentences: one clear subject, simple physically grounded motion, clean background, and straightforward camera/lighting."
                )
            } else {
                format!(
                    "Target model: Wan 2.2 TI2V-5B (5B dense 720p @ 24 fps video model; UMT5-XXL, 45–80 words).{cfg_note}\n\
                     {mode_note}\n\
                     Follow the 4-layer formula in order (2–3 focused sentences): (1) Single clear subject + anchors, (2) One cohesive action beat & pacing, \
                     (3) Camera behavior & framing (respect requested camera movement OR static tripod), (4) Lighting & live-action realism. Avoid over-choreographing multiple competing subjects."
                )
            };
            (RUNTIME_WAN22_RULES, wrap_output_format(&task, expand_neg))
        }
        ModelAdapter::MiniMaxH3 => {
            let frames = item.tuning.num_frames.unwrap_or(124);
            let dur_s = frames as f32 / 24.0;
            let dur_exact = format!("{dur_s:.2}");
            let h3_has_first = item
                .inputs
                .iter()
                .any(|i| i.role() == InputRole::FirstFrame);
            let h3_has_last = item.inputs.iter().any(|i| i.role() == InputRole::LastFrame);
            let h3_has_other_refs = item.inputs.iter().any(|i| {
                !matches!(
                    i.role(),
                    InputRole::FirstFrame | InputRole::LastFrame | InputRole::Lora
                )
            });

            if h3_has_other_refs {
                let extra_kf = if h3_has_first || h3_has_last {
                    " Any attached First/Last Frame also acts as a concrete frame anchor (`keyframe completion`) in `subject_definitions` and `retention_analysis`."
                } else {
                    ""
                };
                let task = format!(
                    "Target model: MiniMaxAI/MiniMax-H3 — Mode: `Ref2VA` (omni-reference synchronized video + 32 kHz stereo audio, {dur_exact}s @ 24 fps, guidance-distilled / no negative prompt).\n\
                     Use the exact attached `<Picture i>`, `<Video k>`, and `<Audio j>` reference tags shown below to define reusable `<Subject N>` entries and reference relationships.{extra_kf}\n\
                     Follow the six-section `Ref2VA` format in exact order (`subject_definitions:`, `summary:`, `retention_analysis:`, `detailed_description:`, `overall_soundscape:`, `non_diegetic_music:`) paced cleanly to {dur_exact}s.\n\
                     Output ONLY the final MiniMax-H3 structured prompt with its exact required section fields (no markdown fences, no `Prompt:` wrapper, and no conversational preamble)."
                );
                (RUNTIME_MINIMAX_H3_REF_RULES, task)
            } else {
                let (mode_name, alignment_instruction, path_rule) = if h3_has_first && h3_has_last {
                    (
                        "FL2VA (First Frame -> Last Frame bridge)",
                        format!(
                            "Line 1 MUST be the exact alignment header (with `N` set to the final shot number, usually `1`), followed by one blank line:\n\
                             How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot N) aligns with the {dur_exact}-second mark of the target video."
                        ),
                        "Picture 1 is First Frame and Picture 2 is Last Frame. Favor a single continuous shot unless cuts are explicitly requested: first-frame state -> observable intermediate changes -> progressively narrowing differences -> last-frame state reached by the end of `[Shot N]`.",
                    )
                } else if h3_has_first {
                    (
                        "I2VA (First Frame forward development)",
                        "Line 1 MUST be the exact alignment header, followed by one blank line:\n\
                         For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.".to_owned(),
                        "<Picture 1> is First Frame at 0.00s in `[Shot 1]`. Anchor its style, subjects, wardrobe, props, and layout, then develop forward: first-frame anchor -> action onset -> continuous development -> result or reaction.",
                    )
                } else if h3_has_last {
                    (
                        "L2VA (Last Frame convergence)",
                        format!(
                            "Line 1 MUST be the exact alignment header (with `N` set to the final shot number), followed by one blank line:\n\
                             How the reference pictures align with the target video — <Picture 1> (from [Shot N]) aligns with the {dur_exact}-second mark of the target video."
                        ),
                        "<Picture 1> is Last Frame at `[Shot N]`. Infer a plausible earlier opening state, then converge smoothly: plausible preceding state -> explicit action/transition path -> gradual convergence -> exact last-frame landing on `<Picture 1>`.",
                    )
                } else {
                    (
                        "T2VA (Text-to-Video+Audio)",
                        "Do NOT emit a keyframe alignment header — start directly with `integrated_multimodal_description:`.".to_owned(),
                        "Build a complete audiovisual timeline paced cleanly to the requested duration with concrete visuals, camera motion, and synchronized sound.",
                    )
                };
                let task = format!(
                    "Target model: MiniMaxAI/MiniMax-H3 — Mode: `{mode_name}` (synchronized video + 32 kHz stereo audio, {dur_exact}s @ 24 fps, guidance-distilled / no negative prompt).\n\
                     {alignment_instruction}\n\
                     {path_rule}\n\
                     Follow the three-section base format in exact order (`integrated_multimodal_description:`, `overall_soundscape:`, `non_diegetic_music:`) paced cleanly to {dur_exact}s.\n\
                     Output ONLY the final MiniMax-H3 structured prompt with its exact required section fields (no markdown fences, no `Prompt:` wrapper, and no conversational preamble)."
                );
                (RUNTIME_MINIMAX_H3_BASE_RULES, task)
            }
        }
        ModelAdapter::LtxVideo => {
            let is_ltx2 = lower_model.contains("ltx-2")
                || lower_model.contains("ltx2")
                || lower_model.contains("ltx_2");
            let fps = item.tuning.fps.unwrap_or(24).max(1);
            let frames = item.tuning.num_frames.unwrap_or(121);
            let dur_s = frames as f32 / fps as f32;
            let i2v_note = if has_inputs {
                "For I2V: anchor briefly to First Frame and focus primarily on chronological motion evolving FROM the starting frame."
            } else {
                "For T2V: establish shot framing, chronological subject motion, setting, and lighting."
            };
            let task = if is_ltx2 {
                format!(
                    "Target model: Lightricks LTX-2 / LTX-2.3 / LTX-2.5 (synchronized video + stereo audio, ~{dur_s:.1}s @ {fps} fps; 1024-token Gemma encoder).\n\
                     {i2v_note}\n\
                     Write one flowing present-tense cinematographer paragraph (60–150 words) covering camera movement, continuous chronological action paced cleanly for ~{dur_s:.1}s, \
                     lighting/textures, and realistic diegetic audio cues."
                )
            } else {
                format!(
                    "Target model: Lightricks LTX-Video 2B (video-only T2V/I2V, ~{dur_s:.1}s; STRICT 128-token T5 encoder cap!).\n\
                     {i2v_note}\n\
                     STRICT LENGTH BUDGET: 45–80 words in one concise present-tense visual paragraph with simple, physically grounded motion and clear camera behavior. \
                     Include ZERO audio or sound cues (this model has no audio decoder)."
                )
            };
            ("", wrap_output_format(&task, expand_neg))
        }
        ModelAdapter::HunyuanVideo => {
            let is_15 = lower_model.contains("1.5") || lower_model.contains("1_5");
            let i2v_note = if has_inputs {
                "For I2V: preserve the starting frame's subject/lighting and specify natural continuation motion and camera behavior."
            } else {
                "For T2V: structure as Subject -> Natural Motion Physics -> Atmospheric Setting -> Camera & Lighting."
            };
            let task = if is_15 {
                format!(
                    "Target model: Tencent HunyuanVideo-1.5 (cinematic video synthesis with negative prompt).\n\
                     {i2v_note}\n\
                     Write structured cinematic prose (50–120 words) with concrete motion speed, physical textures, and lighting."
                )
            } else {
                format!(
                    "Target model: Tencent HunyuanVideo v1 (256-token Llama + 77-token CLIP encoder; no negative prompt).\n\
                     {i2v_note}\n\
                     Front-load subject and medium in sentence 1 and write structured cinematic prose (50–110 words)."
                )
            };
            ("", wrap_output_format(&task, expand_neg))
        }
        ModelAdapter::CogVideoX => {
            let is_2b = lower_model.contains("2b");
            let i2v_note = if has_inputs {
                "For I2V: focus on coherent single-shot motion continuing naturally from First Frame."
            } else {
                "For T2V: describe one cohesive single-shot scene without jump cuts."
            };
            let task = if is_2b {
                format!(
                    "Target model: CogVideoX-2B (compact 2B video model; 226-token T5-XXL encoder).\n\
                     {i2v_note}\n\
                     Write one concise single-shot paragraph (40–70 words) with a single subject, simple coherent motion, setting, lighting, and steady camera."
                )
            } else {
                format!(
                    "Target model: CogVideoX-5B / CogVideoX1.5-5B (5B video model; 226-token T5-XXL encoder).\n\
                     {i2v_note}\n\
                     Write a detailed single-shot narrative paragraph (50–100 words) with clear subject, coherent motion trajectory, setting, lighting, and camera behavior."
                )
            };
            ("", wrap_output_format(&task, expand_neg))
        }
        ModelAdapter::StableAudio
        | ModelAdapter::AudioLdm2
        | ModelAdapter::MusicGen
        | ModelAdapter::MmAudio
        | ModelAdapter::HunyuanFoley
        | ModelAdapter::TangoFlux
        | ModelAdapter::Bark
        | ModelAdapter::MlxAudio => {
            let target_dur = item.tuning.duration_s.unwrap_or(10.0);
            let contract =
                audio_adapter_contract(item.adapter, &item.model_id, expand_neg, target_dur);
            (RUNTIME_AUDIO_RULES, contract)
        }
        ModelAdapter::VideoConcat
        | ModelAdapter::VideoPostProcess
        | ModelAdapter::LoraTrain
        | ModelAdapter::Story
        | ModelAdapter::Mock => (
            "",
            wrap_output_format(
                "Refine and clarify the user's prompt concisely while preserving all original intent.",
                false,
            ),
        ),
    };

    let mut system = format!(
        "You are ligma's local prompt refinement assistant. Review, refine, and expand the user's \
         prompt for the exact target model while faithfully preserving their intent, subjects, and constraints.\n\n\
         {UNIVERSAL_TUNING_RULES}\n\n\
         === TARGET MODEL CONTRACT ===\n\
         {output_contract}"
    );
    let base_prompt = resolve_base_user_prompt(item, project_root);
    let prompt_for_triggers = if base_prompt.is_empty() {
        item.composite_prompt()
    } else {
        base_prompt.clone()
    };
    let lora_triggers = item
        .tuning
        .preserved_lora_triggers_for_prompt(&prompt_for_triggers);
    if !lora_triggers.is_empty() {
        system.push_str(
            "\n\n=== ACTIVE LORA TRIGGER PRESERVATION ===\n\
             - Active LoRA trigger phrase(s) are required activation tokens for loaded LoRA weights.\n\
             - Keep every active LoRA trigger phrase verbatim and UNQUOTED in your final prompt.\n\
             - Do NOT paraphrase, translate, drop, or wrap LoRA trigger tokens in double quotes (double quotes are reserved strictly for literal visible signage/text).",
        );
    }
    if !guide_block.is_empty() {
        system.push_str("\n\n=== MODEL REFERENCE RULES ===\n");
        system.push_str(guide_block);
    }

    let orientation = aspect_orientation_label(item.tuning.width, item.tuning.height);
    let inputs_section = format_attached_inputs_section(item);

    let mut user = if item.kind == crate::project::WorkItemKind::AudioGenerate {
        let dur_s = item.tuning.duration_s.unwrap_or(10.0);
        format!(
            "Target model ID: {}\nTarget Audio Duration: ~{dur_s:.1}s",
            item.model_id
        )
    } else {
        format!(
            "Target model ID: {}\nResolution: {}x{} ({orientation})",
            item.model_id, item.tuning.width, item.tuning.height
        )
    };
    if item.kind == crate::project::WorkItemKind::VideoGenerate {
        let timing = crate::workspace::video_timing_spec_for_model(item.adapter, &item.model_id);
        let fps = item.tuning.fps.unwrap_or(timing.default_fps).max(1);
        let frames = item.tuning.num_frames.unwrap_or(timing.default_frames);
        let dur_s = frames as f32 / fps as f32;
        user.push_str(&format!(
            "\nVideo Timing: {frames} frames @ {fps} fps (~{dur_s:.1}s)"
        ));
    }
    if caps.uses_steps && item.tuning.steps > 0 {
        user.push_str(&format!("\nInference Steps: {}", item.tuning.steps));
    }
    if has_inputs && let Some(strength) = item.tuning.strength {
        user.push_str(&format!("\nImg2Img Strength: {strength:.2}"));
    }
    if caps.uses_guidance_scale
        && let Some(cfg) = item.tuning.guidance_scale
    {
        user.push_str(&format!("\nGuidance Scale (CFG): {cfg:.1}"));
    }
    if caps.uses_guidance_scale_2
        && let Some(cfg2) = item.tuning.guidance_scale_2
    {
        user.push_str(&format!("\nLow-Noise Guidance Scale (CFG 2): {cfg2:.1}"));
    }
    if caps.uses_true_cfg_scale
        && let Some(tcfg) = item.tuning.true_cfg_scale
    {
        user.push_str(&format!("\nTrue CFG Scale: {tcfg:.1}"));
    }
    if caps.uses_negative_prompt && !supports_neg {
        user.push_str(
            "\nNegative Prompt: inactive (CFG <= 1.0 — state all avoidance and preservation boundaries positively inside the prompt)",
        );
    }
    if !lora_triggers.is_empty() {
        user.push_str(&format!(
            "\nActive LoRA Trigger Phrase(s) (keep verbatim & unquoted): {}",
            lora_triggers.join(", ")
        ));
    }
    user.push_str(&format!(
        "\n\nAttached Input Analysis:\n{inputs_section}\n\nUser Prompt / Instruction:\n{}",
        if base_prompt.is_empty() {
            item.composite_prompt()
        } else {
            base_prompt
        }
    ));
    if let Some(prev) = upstream_prompt.map(str::trim).filter(|s| !s.is_empty()) {
        user.push_str("\n\nPrior Clip Prompt (maintain lexical continuity for subject, wardrobe, lighting, and camera):\n");
        user.push_str(prev);
    }
    if supports_neg && !item.negative_prompt.trim().is_empty() {
        user.push_str("\n\nExisting User Negative Prompt:\n");
        user.push_str(item.negative_prompt.trim());
    }
    if !item.description.trim().is_empty() {
        user.push_str("\n\nWork item notes:\n");
        user.push_str(item.description.trim());
    }

    (system, user)
}

fn audio_adapter_contract(
    adapter: ModelAdapter,
    model_id: &str,
    expand_neg: bool,
    target_duration_s: f32,
) -> String {
    let lower = model_id.to_ascii_lowercase();
    match adapter {
        ModelAdapter::MiniMaxH3 => format!(
            "Target model: MiniMaxAI/MiniMax-H3 (`ref2va` video-conditioned 32 kHz stereo audio extraction, ~{target_duration_s:.2}s; guidance-distilled / no negative prompt).\n\
             The rendered parent video is supplied as `<Video 1>` (and any attached audio references as `<Audio 1>`, ...).\n\
             Write the concise six-section `Ref2VA` prompt in exact order (`subject_definitions:`, `summary:`, `retention_analysis:`, `detailed_description:`, `overall_soundscape:`, `non_diegetic_music:`):\n\
             - Mark `<Video 1>` as `fully_preserved` in `retention_analysis:` and open `summary:` with `[video editing + audio reference]` (or `[video editing + audio reuse]` if copying an `<Audio N>`, or `[video editing + reference generation]` if no audio ref is attached) followed by `The target video is an edited version of <Video 1>.`.\n\
             - In `detailed_description:`, anchor synchronized diegetic sound effects and any verbatim speech (`(S1) ... <d>[Language] ...</d>`, voiceover `while his/her lips remain completely closed`) to `<Video 1>`'s visible actions over ~{target_duration_s:.2}s.\n\
             - Place ambient sound, physical Foley, and non-verbal human sounds in `overall_soundscape:` (1–4 sentences, or `N/A` if silent) and audience-only score in `non_diegetic_music:` (instrumentation, tempo, rhythm, dynamics — no abstract mood words, or `N/A`).\n\
             Output ONLY the final MiniMax-H3 structured prompt with its exact required section fields (no markdown fences, no `Prompt:` wrapper, and no conversational preamble)."
        ),
        ModelAdapter::LtxVideo => wrap_output_format(
            "Target model: Lightricks LTX-2.x (24 kHz stereo audio track extraction).\n\
             Write one concise present-tense scene + diegetic sound description (Foley, ambience, optional brief dialogue) matching the video.",
            expand_neg,
        ),
        ModelAdapter::MmAudio => wrap_output_format(
            "Target model: MMAudio (Video-to-Audio Foley; OpenCLIP 77-token hard limit).\n\
             STRICT LENGTH BUDGET: 10–30 words. Describe ONLY the audible physical actions, surface contacts, \
             and ambient room tone matching the on-screen video (zero visual camera jargon).",
            expand_neg,
        ),
        ModelAdapter::HunyuanFoley => wrap_output_format(
            "Target model: HunyuanVideo-Foley (48 kHz Video-to-Audio Foley).\n\
             Craft a crisp 15–35 word acoustic description of on-screen physical actions, surface impacts, \
             and ambient room tone (zero visual camera jargon).",
            expand_neg,
        ),
        ModelAdapter::StableAudio => {
            let max_note = if lower.contains("small") {
                "max 11s"
            } else {
                "max 47s"
            };
            wrap_output_format(
                &format!(
                    "Target model: Stability AI Stable Audio Open (44.1 kHz stereo SFX, ambience, or music; {max_note}).\n\
                     Describe foreground sound sources, acoustic space/stereo width, texture, and tempo/BPM/instruments if musical (15–50 words, zero visual jargon)."
                ),
                expand_neg,
            )
        }
        ModelAdapter::AudioLdm2 => {
            if lower.contains("musicldm") || lower.contains("music") {
                wrap_output_format(
                    "Target model: MusicLDM / AudioLDM 2 Music.\n\
                     Write 1–2 concrete sentences describing genre, lead/supporting instruments, tempo/mood, and acoustic mix (zero visual camera words).",
                    expand_neg,
                )
            } else {
                wrap_output_format(
                    "Target model: AudioLDM 2 (holistic SFX, Foley & ambience).\n\
                     Write 1–2 concrete sentences (15–45 words) naming the exact sound emitters and acoustic environment (zero visual camera words).",
                    expand_neg,
                )
            }
        }
        ModelAdapter::MusicGen => {
            let melody_note = if lower.contains("melody") {
                " An optional melody audio reference may guide melodic contour; focus on style, instrumentation, arrangement, and production."
            } else {
                ""
            };
            let stereo_note = if lower.contains("stereo") || lower.contains("large") {
                " Include stereo width, spatial mix placement, and rich dynamic phrasing."
            } else {
                ""
            };
            wrap_output_format(
                &format!(
                    "Target model: Meta MusicGen (32 kHz instrumental soundtrack & music composition; no negative prompt).\n\
                     Specify genre, lead & supporting instruments, tempo/BPM, harmonic mood, and production texture tailored to the scene (15–45 words, zero visual camera terms).{stereo_note}{melody_note}"
                ),
                false,
            )
        }
        ModelAdapter::TangoFlux => wrap_output_format(
            "Target model: TangoFlux (44.1 kHz stereo rectified-flow SFX & ambience; no negative prompt).\n\
             Write a direct, event-driven English description (15–45 words) of foreground sounds and ambient bed matching the scene.",
            false,
        ),
        ModelAdapter::Bark => {
            let max_words = ((target_duration_s * 2.2).round() as u32).clamp(6, 30);
            format!(
                "Target model: Suno Bark (24 kHz expressive speech, narration & vocal cues; audio hard-trims to ~{target_duration_s:.1}s).\n\
                 STRICT LENGTH BUDGET: <= {max_words} spoken words total so speech completes naturally before {target_duration_s:.1}s.\n\
                 Allowed inline non-speech cues ONLY: [laughs], [laughter], [sighs], [gasps], [clears throat], [music], [MAN], [WOMAN], ..., ♪.\n\
                 NEVER invent arbitrary stage directions like [calmly], [whispering], or [wind] (Bark reads unknown bracket text aloud!).\n\
                 Output ONLY the exact speakable dialogue/narration text with no quotes around the whole line, metadata, or commentary."
            )
        }
        ModelAdapter::MlxAudio => {
            if lower.contains("music") || lower.contains("musicgen") {
                wrap_output_format(
                    "Target model: MLX Audio Music (Apple Silicon native music synthesis via MiniMax-Music / MusicGen MLX).\n\
                     Specify genre, lead & supporting instruments, tempo/BPM, harmonic mood, stereo mix, and production texture (15–50 words, zero visual camera jargon).",
                    false,
                )
            } else if lower.contains("stable-audio") || lower.contains("sfx") {
                wrap_output_format(
                    "Target model: MLX Audio SFX & Ambience (Apple Silicon native Stable Audio MLX).\n\
                     Describe foreground sound sources, physical materials, acoustic space, and ambient bed clearly (15–45 words, zero visual camera jargon).",
                    false,
                )
            } else {
                let max_words = ((target_duration_s * 2.4).round() as u32).clamp(6, 40);
                format!(
                    "Target model: MLX Audio (Apple Silicon native speech/TTS via Kokoro / Qwen3-TTS / Dia / Chatterbox / F5-TTS).\n\
                     STRICT LENGTH BUDGET: <= {max_words} spoken words total so speech fits naturally within ~{target_duration_s:.1}s.\n\
                     Write clean, natural, well-punctuated spoken dialogue or narration with realistic cadence.\n\
                     Output ONLY the speakable text without outer quotation marks, stage directions, or commentary."
                )
            }
        }
        _ => wrap_output_format(
            "Refine and clarify the audio prompt for the target scene while stripping visual-only jargon.",
            false,
        ),
    }
}

/// Builds the `(system_prompt, user_message)` pair for expanding a video work item's embedded
/// Audio prompt, injecting target duration, adapter-specific rules, and parent video visual context.
pub fn build_audio_expansion_messages(item: &WorkItem) -> (String, String) {
    let audio = &item.audio;
    let adapter = audio.effective_adapter();
    let supports_neg = audio.effective_supports_negative();
    let expand_neg = supports_neg && audio.expand_negative_prompt;

    let timing = crate::workspace::video_timing_spec_for_model(item.adapter, &item.model_id);
    let fps = item.tuning.fps.unwrap_or(timing.default_fps).max(1) as f32;
    let frames = item.tuning.num_frames.unwrap_or(timing.default_frames) as f32;
    let inferred_dur = (frames / fps).max(0.5);
    let target_dur = audio
        .tuning
        .duration_override_s
        .filter(|&d| d > 0.2)
        .unwrap_or(inferred_dur);

    let audio_refs_desc = if audio.inputs.is_empty() {
        "None".to_owned()
    } else {
        audio
            .inputs
            .iter()
            .enumerate()
            .map(|(idx, inp)| {
                let src = match inp {
                    WorkInput::AssetFile { path, role } => {
                        format!("asset `{path}` ({})", role.label())
                    }
                    WorkInput::WorkItemOutput { work_item_id, role } => {
                        format!("upstream `{work_item_id}` ({})", role.label())
                    }
                    WorkInput::OutputRef { output_id, role } => {
                        format!("prior output `{output_id}` ({})", role.label())
                    }
                };
                let desc = audio.input_description(idx).trim();
                if desc.is_empty() {
                    format!("<Audio {}> [{src}]", idx + 1)
                } else {
                    format!("<Audio {}> [{src}]: {desc}", idx + 1)
                }
            })
            .collect::<Vec<_>>()
            .join("\n")
    };

    let output_contract = audio_adapter_contract(adapter, &audio.model_id, expand_neg, target_dur);
    let audio_rules = if adapter == ModelAdapter::MiniMaxH3 {
        RUNTIME_MINIMAX_H3_REF_RULES
    } else {
        RUNTIME_AUDIO_RULES
    };
    let system = format!(
        "You are an expert audio, music, speech & Foley prompt engineer inside the `ligma` desktop media app.\n\
         Refine and expand the user's audio prompt for the specific audio model below while \
         strictly preserving user intent and aligning naturally with the parent video's visual scene.\n\n\
         {audio_rules}\n\n\
         === TARGET AUDIO MODEL CONTRACT ===\n\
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

    let lower_audio_model = audio.model_id.to_ascii_lowercase();
    let blank_fallback = match adapter {
        ModelAdapter::MusicGen => {
            "(Compose an instrumental musical score matching the mood, pacing, and atmosphere of the parent video above.)".to_owned()
        }
        ModelAdapter::AudioLdm2
            if lower_audio_model.contains("musicldm") || lower_audio_model.contains("music") =>
        {
            "(Compose a musical cue matching the mood and pacing of the parent video above.)"
                .to_owned()
        }
        ModelAdapter::MlxAudio
            if lower_audio_model.contains("music") || lower_audio_model.contains("musicgen") =>
        {
            "(Compose an instrumental musical score matching the mood, pacing, and atmosphere of the parent video above.)".to_owned()
        }
        ModelAdapter::MlxAudio
            if lower_audio_model.contains("stable-audio") || lower_audio_model.contains("sfx") =>
        {
            "(Generate natural, scene-matched foreground Foley and ambient audio for the parent video above.)".to_owned()
        }
        ModelAdapter::Bark | ModelAdapter::MlxAudio => format!(
            "(Write brief, natural spoken narration or dialogue fitting comfortably within ~{target_dur:.1}s that matches the parent video above.)"
        ),
        _ => {
            "(Generate natural, scene-matched foreground Foley and ambient audio for the parent video above.)".to_owned()
        }
    };

    let mut user = format!(
        "Work Item: {}\nAudio Model ID: {}\nAudio Adapter: {}\nTarget Audio Duration: ~{target_dur:.1}s\nMix Mode: {}\nAudio References:\n{}",
        item.name,
        audio.model_id,
        adapter.label(),
        audio.tuning.mix_mode.label(),
        audio_refs_desc,
    );
    if let Some(vp) = audio
        .tuning
        .voice_preset
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        user.push_str(&format!("\nVoice Preset: {vp}"));
    }
    user.push_str(&format!(
        "\n\nParent Video Visual Context:\n{}\n\nUser Audio Prompt:\n{}",
        if video_ctx.is_empty() {
            "(none)"
        } else {
            &video_ctx
        },
        if base_audio_prompt.is_empty() {
            &blank_fallback
        } else {
            &base_audio_prompt
        },
    ));
    if supports_neg && !audio.negative_prompt.trim().is_empty() {
        user.push_str(&format!(
            "\n\nExisting User Audio Negative Prompt:\n{}",
            audio.negative_prompt.trim()
        ));
    }

    (system, user)
}

fn strip_reasoning_tag_pair(text: &mut String, open_tag: &str, close_tag: &str) {
    loop {
        let lower = text.to_ascii_lowercase();
        let Some(start) = lower.find(open_tag) else {
            break;
        };
        if let Some(rel_end) = lower[start..].find(close_tag) {
            let end = start + rel_end + close_tag.len();
            text.replace_range(start..end, "");
        } else {
            // Unclosed reasoning block — ALWAYS truncate from `start` (including `start == 0`)
            // so unfinished Chain-of-Thought monologue can never leak as a diffusion prompt!
            text.truncate(start);
            break;
        }
    }
    // Handle orphaned closing tags when the model template prefilled the opening tag.
    loop {
        let lower = text.to_ascii_lowercase();
        let Some(end_idx) = lower.find(close_tag) else {
            break;
        };
        text.replace_range(0..end_idx + close_tag.len(), "");
    }
}

/// Strips `<think>...</think>` & `<thought>...</thought>` reasoning blocks (including unclosed
/// or orphaned closing tags), markdown code fences (even after a 1-line preamble), common LLM
/// label prefixes, and redundant outer quote wrappers.
pub fn clean_llm_output(raw: &str) -> String {
    let mut text = raw.trim().to_owned();
    strip_reasoning_tag_pair(&mut text, "<think>", "</think>");
    strip_reasoning_tag_pair(&mut text, "<thought>", "</thought>");

    let mut trimmed = text.trim();
    // Extract inner fenced code block if the whole body or post-preamble body is fenced.
    if let Some(fence_start) = trimmed.find("```") {
        let prefix = trimmed[..fence_start].trim();
        let prefix_is_preamble = prefix.is_empty()
            || (!prefix.contains('\n') && prefix.len() <= 96 && !prefix.starts_with('{'));
        if prefix_is_preamble {
            let after_open = &trimmed[fence_start + 3..];
            let body = match after_open.find('\n') {
                Some(nl) => &after_open[nl + 1..],
                None => after_open,
            };
            if let Some(close_idx) = body.rfind("```") {
                trimmed = body[..close_idx].trim();
            }
        }
    }

    // Strip common conversational label prefixes on plain-text outputs.
    for prefix in [
        "expanded prompt:",
        "positive prompt:",
        "audio prompt:",
        "refined prompt:",
        "final prompt:",
        "prompt:",
    ] {
        let lower = trimmed.to_ascii_lowercase();
        if lower.starts_with(prefix) {
            trimmed = trimmed[prefix.len()..].trim();
            break;
        }
    }

    // Unwrap matching outer double-quotes ONLY when no internal unescaped double-quote exists
    // (preserving prompts that begin or end with quoted signage literals like `"OPEN" neon sign`).
    if trimmed.len() >= 2
        && trimmed.starts_with('"')
        && trimmed.ends_with('"')
        && !trimmed[1..trimmed.len() - 1].contains('"')
    {
        trimmed = trimmed[1..trimmed.len() - 1].trim();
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

/// Repairs common local-LLM JSON formatting glitches: raw unescaped control chars (`\n`, `\r`,
/// `\t`) inside quoted string literals and trailing commas before `}` or `]`.
fn sanitize_llm_json(raw: &str) -> String {
    let mut escaped = String::with_capacity(raw.len() + 16);
    let mut in_string = false;
    let mut after_backslash = false;

    for ch in raw.chars() {
        if in_string {
            if after_backslash {
                after_backslash = false;
                escaped.push(ch);
            } else if ch == '\\' {
                after_backslash = true;
                escaped.push(ch);
            } else if ch == '"' {
                in_string = false;
                escaped.push(ch);
            } else if ch == '\n' {
                escaped.push_str("\\n");
            } else if ch == '\r' {
                escaped.push_str("\\r");
            } else if ch == '\t' {
                escaped.push_str("\\t");
            } else if (ch as u32) < 0x20 {
                escaped.push(' ');
            } else {
                escaped.push(ch);
            }
        } else {
            if ch == '"' {
                in_string = true;
            }
            escaped.push(ch);
        }
    }

    // Strip trailing commas immediately before `}` or `]` outside string literals.
    let chars: Vec<char> = escaped.chars().collect();
    let mut out = String::with_capacity(escaped.len());
    in_string = false;
    after_backslash = false;
    for (idx, &ch) in chars.iter().enumerate() {
        if in_string {
            if after_backslash {
                after_backslash = false;
            } else if ch == '\\' {
                after_backslash = true;
            } else if ch == '"' {
                in_string = false;
            }
            out.push(ch);
        } else {
            if ch == '"' {
                in_string = true;
                out.push(ch);
                continue;
            }
            if ch == ',' {
                let mut look = idx + 1;
                while look < chars.len() && chars[look].is_whitespace() {
                    look += 1;
                }
                if look < chars.len() && matches!(chars[look], '}' | ']') {
                    continue;
                }
            }
            out.push(ch);
        }
    }

    out
}

fn value_as_prompt_string(v: &serde_json::Value) -> Option<String> {
    match v {
        serde_json::Value::String(s) => {
            let trimmed = s.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        }
        serde_json::Value::Array(arr) => {
            let parts: Vec<&str> = arr
                .iter()
                .filter_map(|el| el.as_str().map(str::trim).filter(|s| !s.is_empty()))
                .collect();
            (!parts.is_empty()).then(|| parts.join(", "))
        }
        _ => None,
    }
}

fn extract_prompt_result_from_json_value(val: &serde_json::Value) -> Option<ExpandedPromptResult> {
    let obj = val.as_object()?;
    let prompt = obj
        .get("prompt")
        .or_else(|| obj.get("positive_prompt"))
        .or_else(|| obj.get("audio_prompt"))
        .or_else(|| obj.get("expanded_prompt"))
        .and_then(value_as_prompt_string)?;
    let negative_prompt = obj
        .get("negative_prompt")
        .or_else(|| obj.get("negative"))
        .and_then(value_as_prompt_string);
    Some(ExpandedPromptResult {
        prompt,
        negative_prompt,
    })
}

fn unescape_loose_json_string(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some('/') => out.push('/'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => {}
            }
        } else {
            out.push(ch);
        }
    }
    out.trim().to_owned()
}

/// Recovers `prompt` and optional `negative_prompt` from slightly malformed `{ ... }` JSON
/// (e.g., unescaped inner double quotes or truncated closing brace/quote) by locating key
/// boundaries directly.
fn extract_prompt_and_negative_fields_loosely(text: &str) -> Option<ExpandedPromptResult> {
    fn find_key_value_start(haystack: &str, keys: &[&str]) -> Option<(usize, usize)> {
        for key in keys {
            let needle = format!("\"{key}\"");
            if let Some(pos) = haystack.find(&needle) {
                let mut rest_idx = pos + needle.len();
                let bytes = haystack.as_bytes();
                while rest_idx < bytes.len() && bytes[rest_idx].is_ascii_whitespace() {
                    rest_idx += 1;
                }
                if rest_idx < bytes.len() && bytes[rest_idx] == b':' {
                    rest_idx += 1;
                    while rest_idx < bytes.len() && bytes[rest_idx].is_ascii_whitespace() {
                        rest_idx += 1;
                    }
                    if rest_idx < bytes.len() && bytes[rest_idx] == b'"' {
                        return Some((pos, rest_idx + 1));
                    }
                }
            }
        }
        None
    }

    fn trim_field_slice(mut slice: &str) -> String {
        slice = slice.trim();
        slice = slice.trim_end_matches('}').trim();
        slice = slice.trim_end_matches(',').trim();
        if let Some(stripped) = slice.strip_suffix('"') {
            slice = stripped;
        }
        unescape_loose_json_string(slice)
    }

    let (p_key_pos, p_val_start) = find_key_value_start(
        text,
        &[
            "prompt",
            "positive_prompt",
            "audio_prompt",
            "expanded_prompt",
        ],
    )?;
    let neg_match = find_key_value_start(text, &["negative_prompt", "negative"]);

    let (prompt_raw, neg_raw) = match neg_match {
        Some((n_key_pos, n_val_start)) if p_key_pos < n_key_pos && p_val_start <= n_key_pos => {
            (text.get(p_val_start..n_key_pos)?, text.get(n_val_start..))
        }
        Some((_, n_val_start)) if n_val_start <= p_key_pos => {
            (text.get(p_val_start..)?, text.get(n_val_start..p_key_pos))
        }
        _ => (text.get(p_val_start..)?, None),
    };

    let prompt = trim_field_slice(prompt_raw);
    if prompt.is_empty() {
        return None;
    }
    let negative_prompt = neg_raw.map(trim_field_slice).filter(|s| !s.is_empty());
    Some(ExpandedPromptResult {
        prompt,
        negative_prompt,
    })
}

fn compact_snippet(s: &str, max_chars: usize) -> String {
    let single_line: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out: String = single_line.chars().take(max_chars).collect();
    if single_line.chars().count() > max_chars {
        out.push_str("...");
    }
    out
}

fn parse_prompt_and_negative_json_or_prose(cleaned: &str) -> Result<ExpandedPromptResult, String> {
    let json_candidate = extract_first_json_object(cleaned).unwrap_or(cleaned);

    // 1. Strict JSON parse.
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(json_candidate) {
        if let Some(res) = extract_prompt_result_from_json_value(&val) {
            return Ok(res);
        }
        if val.is_object() {
            let preview = compact_snippet(json_candidate, 140);
            return Err(format!(
                "local LLM returned JSON with an empty or missing `prompt` field ({preview})"
            ));
        }
    }

    // 2. Sanitized JSON parse (fixes unescaped newlines/tabs in strings & trailing commas).
    let sanitized = sanitize_llm_json(json_candidate);
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(&sanitized) {
        if let Some(res) = extract_prompt_result_from_json_value(&val) {
            return Ok(res);
        }
        if val.is_object() {
            let preview = compact_snippet(&sanitized, 140);
            return Err(format!(
                "local LLM returned JSON with an empty or missing `prompt` field ({preview})"
            ));
        }
    }

    // 3. Key-boundary recovery (fixes unescaped inner quotes or truncated closing `}`).
    if (cleaned.starts_with('{') || cleaned.contains("\"prompt\""))
        && let Some(res) = extract_prompt_and_negative_fields_loosely(cleaned)
    {
        return Ok(res);
    }

    // Reject unrecoverable JSON objects instead of silently feeding raw broken JSON
    // (including negative terms!) as the positive diffusion prompt.
    if cleaned.starts_with('{')
        && (cleaned.contains("\"negative_prompt\"") || cleaned.contains("\"prompt\""))
    {
        let preview = compact_snippet(cleaned, 140);
        return Err(format!(
            "local LLM returned malformed JSON for prompt + negative_prompt ({preview})"
        ));
    }
    Ok(ExpandedPromptResult {
        prompt: cleaned.to_owned(),
        negative_prompt: None,
    })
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
    if audio.expand_negative_prompt && audio.effective_supports_negative() {
        return parse_prompt_and_negative_json_or_prose(&cleaned);
    }
    Ok(ExpandedPromptResult {
        prompt: cleaned,
        negative_prompt: None,
    })
}

/// Deterministic safety net: ensures every active unquoted LoRA trigger phrase is present
/// in `prompt` (case-insensitive check) without wrapping it in quotes or breaking Ideogram JSON.
pub fn ensure_lora_triggers_in_prompt(
    prompt: &str,
    triggers: &[String],
    is_ideogram_json: bool,
    has_inputs: bool,
) -> String {
    if triggers.is_empty() {
        return prompt.to_owned();
    }
    let lower_prompt = prompt.to_ascii_lowercase();
    let missing: Vec<&str> = triggers
        .iter()
        .map(|s| s.trim())
        .filter(|t| !t.is_empty() && !lower_prompt.contains(&t.to_ascii_lowercase()))
        .collect();
    if missing.is_empty() {
        return prompt.to_owned();
    }
    let prefix = missing.join(", ");

    if is_ideogram_json
        && let Ok(mut val) = serde_json::from_str::<serde_json::Value>(prompt)
        && let Some(obj) = val.as_object_mut()
    {
        let target_key = if obj.contains_key("high_level_instruction") {
            "high_level_instruction"
        } else {
            "high_level_description"
        };
        if let Some(existing) = obj.get(target_key).and_then(|v| v.as_str()) {
            let trimmed = existing.trim();
            let updated = if trimmed.is_empty() {
                prefix
            } else {
                format!("{prefix}, {trimmed}")
            };
            obj.insert(target_key.to_owned(), serde_json::Value::String(updated));
            if let Ok(raw) = serde_json::to_string(&val) {
                let formatted = if has_inputs {
                    validate_and_format_edit(&raw)
                } else {
                    validate_and_format_t2i(&raw)
                };
                if let Ok(ok_json) = formatted {
                    return ok_json;
                }
            }
            // If prepending triggers exceeded the Ideogram JSON character limit, preserve the
            // validated original prompt rather than emitting unvalidated/reordered JSON.
            return prompt.to_owned();
        }
        return prompt.to_owned();
    }

    let trimmed = prompt.trim();
    if trimmed.is_empty() {
        prefix
    } else {
        format!("{prefix}, {trimmed}")
    }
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

    let triggers = item
        .tuning
        .preserved_lora_triggers_for_prompt(&item.composite_prompt());
    let is_ideogram_json = item.adapter == ModelAdapter::Ideogram46
        && item.prompt_format == PromptFormat::IdeogramJson;

    let mut res = match item.adapter {
        ModelAdapter::Ideogram46 if item.prompt_format == PromptFormat::IdeogramJson => {
            let json_candidate = extract_first_json_object(&cleaned).unwrap_or(&cleaned);
            let formatted = if item.inputs.is_empty() {
                validate_and_format_t2i(json_candidate)?
            } else {
                validate_and_format_edit(json_candidate)?
            };
            ExpandedPromptResult {
                prompt: formatted,
                negative_prompt: None,
            }
        }
        _ if item.expand_negative_prompt && effective_supports_negative(item) => {
            parse_prompt_and_negative_json_or_prose(&cleaned)?
        }
        _ => ExpandedPromptResult {
            prompt: cleaned,
            negative_prompt: None,
        },
    };
    if !triggers.is_empty() {
        res.prompt = ensure_lora_triggers_in_prompt(
            &res.prompt,
            &triggers,
            is_ideogram_json,
            !item.inputs.is_empty(),
        );
    }
    Ok(res)
}

#[derive(Deserialize)]
pub(crate) struct ChatResponse {
    pub(crate) choices: Vec<ChatChoice>,
}

#[derive(Deserialize)]
pub(crate) struct ChatChoice {
    pub(crate) message: ChatChoiceMessage,
    #[serde(default)]
    pub(crate) finish_reason: Option<String>,
}

#[derive(Deserialize)]
pub(crate) struct ChatChoiceMessage {
    #[serde(default)]
    pub(crate) content: Option<String>,
    #[serde(default)]
    pub(crate) reasoning_content: Option<String>,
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
    }

    if finish_reason == "length" {
        Err(
            "local LLM hit max_tokens limit during reasoning before producing a final prompt. \
             Increase Local LLM Max Tokens or Context Size in System Config."
                .to_owned(),
        )
    } else {
        Err("local LLM returned an empty prompt expansion".to_owned())
    }
}

pub(crate) fn parse_audio_chat_completion_body(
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
    }
    if finish_reason == "length" {
        Err(
            "local LLM hit max_tokens limit during reasoning before producing a final audio prompt."
                .to_owned(),
        )
    } else {
        Err("local LLM returned an empty audio prompt expansion".to_owned())
    }
}
