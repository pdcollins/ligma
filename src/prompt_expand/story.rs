//! Two-pass Local LLM Story -> Character synthesis pipeline with deterministic gap fallbacks.
//!
//! Boots `llama-server` **once** per synthesis run:
//! 1. **Pass 1 (Story Bible Extraction)**: Extracts character metadata, genre/mood-weighted
//!    expression palette, environments, outfits, lighting moods, props/actions, immutable
//!    physical traits (only when stated), and an editable Hero portrait prompt.
//! 2. **Pass 2 (Chunked Shot Synthesis)**: Rewrites all 12 / 20 / 32 Stage 2 shots in chunks
//!    of 8 while strictly preserving framing scales, 3D yaw orientations, aspect ratios,
//!    `{outfit}` / `{trigger}` anti-bleed tokens, and falling back cleanly to canonical
//!    blueprints for any gap or omitted shot.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::project::character_presets::build_default_shots_with_count;
use crate::project::{
    CharacterConceptTag, CharacterDomainPreset, CharacterShotSpec, CharacterStage,
    ConceptVisibilityScope, LocalLlmConfig, StoryCharacterProfile, StoryCharacterSynthesis,
    StoryConfig, resolve_story_domain_and_outfit, synthesize_trigger_word,
};

use super::ExpansionFailure;
use super::guides::{ChatResponse, clean_llm_output};
use super::server::{
    ManagedServer, pick_free_loopback_port, post_chat_completion_with_limits, spawn_llama_server,
    wait_for_health,
};

const MAX_PROSE_CHARS: usize = 12_000;
const SHOT_CHUNK_SIZE: usize = 8;

/// Per-shot synthesized patch emitted during Pass 2.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoryShotPatch {
    pub id: String,
    pub label: String,
    pub prompt_body: String,
    pub caption_template: String,
    pub outfit_hint: String,
}

fn truncate_prose(raw: &str, max_chars: usize) -> String {
    let trimmed = raw.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_owned();
    }
    let truncated: String = trimmed.chars().take(max_chars).collect();
    format!("{truncated}...")
}

fn extract_json_object_slice(raw: &str) -> &str {
    let cleaned = raw.trim();
    cleaned
        .find('{')
        .and_then(|start| {
            cleaned
                .rfind('}')
                .filter(|&end| end >= start)
                .map(|end| &cleaned[start..=end])
        })
        .unwrap_or(cleaned)
}

fn extract_json_array_or_object_slice(raw: &str) -> &str {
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

fn parse_domain_str(raw: &str) -> Option<CharacterDomainPreset> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "photorealistic" | "photo" | "realistic" | "live_action" | "live-action" => {
            Some(CharacterDomainPreset::Photorealistic)
        }
        "cinematic" | "cinema" | "film" | "movie" => Some(CharacterDomainPreset::Cinematic),
        "stylized_3d" | "stylized3d" | "3d" | "cgi" | "pixar" | "game" => {
            Some(CharacterDomainPreset::Stylized3d)
        }
        "anime" | "illustration" | "2d" | "manga" | "illustrated" => {
            Some(CharacterDomainPreset::Anime)
        }
        "custom" => Some(CharacterDomainPreset::Custom),
        _ => None,
    }
}

fn json_string(val: &serde_json::Value, key: &str) -> String {
    val.get(key)
        .and_then(|v| v.as_str())
        .map(str::trim)
        .unwrap_or("")
        .to_owned()
}

fn json_string_vec(val: &serde_json::Value, key: &str, limit: usize) -> Vec<String> {
    let Some(arr) = val.get(key).and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in arr {
        let Some(s) = item.as_str() else {
            continue;
        };
        let trimmed = s.trim();
        if trimmed.is_empty() {
            continue;
        }
        if !out
            .iter()
            .any(|existing: &String| existing.eq_ignore_ascii_case(trimmed))
        {
            out.push(trimmed.to_owned());
            if out.len() >= limit {
                break;
            }
        }
    }
    out
}

/// JSON Schema `response_format` for Pass 1 (`StoryCharacterProfile`).
pub fn story_profile_response_format() -> serde_json::Value {
    serde_json::json!({
        "type": "json_schema",
        "json_schema": {
            "name": "story_character_profile",
            "strict": true,
            "schema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "character_name": { "type": "string" },
                    "trigger_word": { "type": "string" },
                    "class_token": { "type": "string" },
                    "inferred_domain": {
                        "type": "string",
                        "enum": ["", "photorealistic", "cinematic", "stylized_3d", "anime", "custom"]
                    },
                    "keep_signature_outfit": { "type": ["boolean", "null"] },
                    "immutable_traits": { "type": "string" },
                    "setting_summary": { "type": "string" },
                    "expression_palette": { "type": "array", "items": { "type": "string" } },
                    "environments": { "type": "array", "items": { "type": "string" } },
                    "outfits": { "type": "array", "items": { "type": "string" } },
                    "lighting_moods": { "type": "array", "items": { "type": "string" } },
                    "props_and_actions": { "type": "array", "items": { "type": "string" } },
                    "signature_concepts": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": false,
                            "properties": {
                                "slug": { "type": "string" },
                                "label": { "type": "string" },
                                "visual_description": { "type": "string" },
                                "scope": {
                                    "type": "string",
                                    "enum": ["full_body", "upper_and_full_body", "head_and_up", "all_shots"]
                                }
                            },
                            "required": ["slug", "label", "visual_description", "scope"]
                        }
                    },
                    "hero_portrait_prompt": { "type": "string" }
                },
                "required": [
                    "character_name",
                    "trigger_word",
                    "class_token",
                    "inferred_domain",
                    "keep_signature_outfit",
                    "immutable_traits",
                    "setting_summary",
                    "expression_palette",
                    "environments",
                    "outfits",
                    "lighting_moods",
                    "props_and_actions",
                    "signature_concepts",
                    "hero_portrait_prompt"
                ]
            }
        }
    })
}

/// JSON Schema `response_format` for Pass 2 (chunk of Stage 2 shots).
pub fn story_shots_response_format() -> serde_json::Value {
    serde_json::json!({
        "type": "json_schema",
        "json_schema": {
            "name": "story_shot_patches",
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

/// Builds Pass 1 `(system, user)` messages for Story Bible extraction.
pub fn build_story_profile_messages(
    story: &StoryConfig,
    story_work_item_name: &str,
) -> (String, String) {
    let domain_hint = match story.domain_choice.as_override() {
        Some(d) => format!("User explicitly chose visual style: `{}`.", d.id()),
        None => "User left visual style on `Auto` — infer the best match from the story (`photorealistic`, `cinematic`, `stylized_3d`, `anime`, or `custom`), or leave empty if unclear.".to_owned(),
    };
    let outfit_hint = match story.outfit_policy.as_override() {
        Some(true) => "User explicitly set Outfit Policy to `Keep Signature Outfit` (`keep_signature_outfit: true`).".to_owned(),
        Some(false) => "User explicitly set Outfit Policy to `Vary Outfits` (`keep_signature_outfit: false`).".to_owned(),
        None => "User left Outfit Policy on `Auto` — set `keep_signature_outfit: true` ONLY if the character wears one iconic uniform/costume/wedding attire throughout, `false` if varied story-appropriate outfits fit better, or `null` if unclear.".to_owned(),
    };

    let system = format!(
        "You are a film director and LoRA character dataset planner.\n\
Read the user's story prose and extract a structured Story Character Bible as a single raw JSON object with exact keys:\n\
- `character_name`: Main character's name if stated in the story, else `\"\"`.\n\
- `trigger_word`: Short unique lowercase token (e.g. `elena9k`) derived from the character's name, or `\"\"` if unnamed.\n\
- `class_token`: Concise class noun (`woman`, `man`, `person`, `bride`, `detective`, `executive`, `knight`, etc.).\n\
- `inferred_domain`: One of `\"photorealistic\"`, `\"cinematic\"`, `\"stylized_3d\"`, `\"anime\"`, `\"custom\"`, or `\"\"`.\n\
- `keep_signature_outfit`: `true`, `false`, or `null`.\n\
- `immutable_traits`: ONLY immutable physical appearance explicitly mentioned in the prose (age, face structure, eyes, hair color/style, scars, build). NEVER invent physical features that are not written in the story — leave `\"\"` if physical appearance is omitted.\n\
- `setting_summary`: Concise 1-sentence genre, era, setting, and mood summary.\n\
- `expression_palette`: 6–10 concrete facial expressions heavily weighted to the story's genre and emotional tone (e.g. horror -> wide-eyed shock, startled fear, tense dread, fierce defensive anger, uneasy vigilance; wedding -> radiant open laughter, joyful smile, happy tears, warm affection; corporate -> composed executive focus, confident presentation smile, serious scrutiny, concentrated listening) PLUS 1–2 calm/composed baseline expressions for resting-face stability.\n\
- `environments`: 6–10 concrete locations grounded in the story's world (extrapolate coherently within the described setting; leave empty `[]` if the prose gives no setting cues at all).\n\
- `outfits`: 5–10 story-authentic outfit phrases starting with `wearing ...` (or 1 detailed signature outfit if `keep_signature_outfit` is true; leave empty `[]` if no wardrobe cues can be inferred).\n\
- `lighting_moods`: 5–8 lighting setups matching the story's atmosphere.\n\
- `props_and_actions`: 4–8 grounded narrative props or actions natural to the character.\n\
- `signature_concepts`: ONLY when the prose explicitly emphasizes a recurring signature accessory or garment the character is known for (e.g., an iconic pair of leather boots, heirloom pendant, or signature coat), extract up to 2 objects with `slug` (short lowercase word like `boots` or `pendant`), `label`, concrete `visual_description`, and `scope` (`full_body`, `upper_and_full_body`, `head_and_up`, or `all_shots`). Leave empty `[]` if no iconic recurring accessory is emphasized.\n\
- `hero_portrait_prompt`: A clean 35–80 word neutral-expression head-and-shoulders studio portrait prompt describing the character (using any written physical traits, baseline outfit, and visual style) suitable for generating a Hero reference image.\n\
\n\
Constraints:\n\
- {domain_hint}\n\
- {outfit_hint}\n\
- Output ONLY the raw JSON object (no markdown fences, no commentary)."
    );

    let prose = truncate_prose(&story.prose, MAX_PROSE_CHARS);
    let user = format!(
        "Story Title: {}\nTarget Dataset Size: {} Stage 2 shots\n\n=== STORY PROSE ===\n{prose}",
        story_work_item_name.trim(),
        story.target_stage2_shot_count()
    );
    (system, user)
}

/// Parses Pass 1 Story Bible JSON, tolerating markdown fences, `<think>` blocks, and partial fields.
pub fn parse_story_profile_json(raw: &str) -> Result<StoryCharacterProfile, String> {
    let cleaned = clean_llm_output(raw);
    let slice = extract_json_object_slice(&cleaned);
    let val: serde_json::Value = serde_json::from_str(slice)
        .map_err(|e| format!("Invalid Story Bible JSON from Local LLM: {e}"))?;
    if !val.is_object() {
        return Err("Expected a JSON object for Story Bible".to_owned());
    }
    let inferred_domain = parse_domain_str(&json_string(&val, "inferred_domain"));
    let keep_signature_outfit = val.get("keep_signature_outfit").and_then(|v| v.as_bool());
    let char_name = json_string(&val, "character_name");
    let raw_trigger = json_string(&val, "trigger_word");
    let token_prefix = if !raw_trigger.is_empty() {
        raw_trigger.clone()
    } else if !char_name.is_empty() {
        synthesize_trigger_word(&char_name)
    } else {
        "ohwx".to_owned()
    };
    let mut signature_concepts = Vec::new();
    if let Some(arr) = val.get("signature_concepts").and_then(|v| v.as_array()) {
        for (idx, item) in arr.iter().take(3).enumerate() {
            let visual = json_string(item, "visual_description");
            if visual.is_empty() {
                continue;
            }
            let raw_slug = json_string(item, "slug");
            let clean_slug: String = raw_slug
                .chars()
                .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
                .take(16)
                .map(|c| c.to_ascii_lowercase())
                .collect();
            let slug = if clean_slug.is_empty() {
                format!("item{}", idx + 1)
            } else {
                clean_slug
            };
            let trigger_token = format!("{token_prefix}_{slug}");
            let label = {
                let l = json_string(item, "label");
                if l.is_empty() {
                    trigger_token.clone()
                } else {
                    l
                }
            };
            let scope = match json_string(item, "scope").to_ascii_lowercase().as_str() {
                "upper_and_full_body" => ConceptVisibilityScope::UpperAndFullBody,
                "head_and_up" => ConceptVisibilityScope::HeadAndUp,
                "all_shots" => ConceptVisibilityScope::AllShots,
                _ => ConceptVisibilityScope::FullBody,
            };
            signature_concepts.push(CharacterConceptTag {
                id: format!("tag-{}", idx + 1),
                caption_phrase: format!("wearing {trigger_token}"),
                trigger_token,
                label,
                visual_description: visual,
                scope,
                target_coverage: 0.75,
                anchor_in_stage1: true,
                reference_input: None,
                include_ref_in_lora: true,
            });
        }
    }

    Ok(StoryCharacterProfile {
        character_name: char_name,
        trigger_word: raw_trigger,
        class_token: json_string(&val, "class_token"),
        inferred_domain,
        keep_signature_outfit,
        immutable_traits: json_string(&val, "immutable_traits"),
        setting_summary: json_string(&val, "setting_summary"),
        expression_palette: json_string_vec(&val, "expression_palette", 12),
        environments: json_string_vec(&val, "environments", 12),
        outfits: json_string_vec(&val, "outfits", 12),
        lighting_moods: json_string_vec(&val, "lighting_moods", 10),
        props_and_actions: json_string_vec(&val, "props_and_actions", 10),
        signature_concepts,
        hero_portrait_prompt: json_string(&val, "hero_portrait_prompt"),
    })
}

/// Normalizes Pass 1 profile gaps against safe deterministic defaults and reports which fields
/// fell back to defaults so the UI can display transparent diagnostics.
pub fn finalize_profile_with_defaults(
    mut profile: StoryCharacterProfile,
    story: &StoryConfig,
    story_work_item_name: &str,
) -> (StoryCharacterProfile, Vec<String>) {
    let mut defaulted = Vec::new();

    if profile.character_name.trim().is_empty() {
        let fallback = if !story_work_item_name.trim().is_empty() {
            story_work_item_name.trim().to_owned()
        } else {
            "Character 1".to_owned()
        };
        profile.character_name = fallback;
        defaulted.push("Character name (used Story title)".to_owned());
    }

    if profile.trigger_word.trim().is_empty() {
        profile.trigger_word = synthesize_trigger_word(&profile.character_name);
        defaulted.push(format!("Trigger word -> `{}`", profile.trigger_word));
    } else {
        // Keep trigger clean & unquoted.
        let clean_tw = profile
            .trigger_word
            .trim()
            .trim_matches('"')
            .trim_matches('\'')
            .to_owned();
        profile.trigger_word = if clean_tw.is_empty() {
            synthesize_trigger_word(&profile.character_name)
        } else {
            clean_tw
        };
    }

    if profile.class_token.trim().is_empty() {
        profile.class_token = "person".to_owned();
        defaulted.push("Class token -> `person`".to_owned());
    }

    if story.domain_choice.as_override().is_none() && profile.inferred_domain.is_none() {
        profile.inferred_domain = Some(CharacterDomainPreset::Photorealistic);
        defaulted.push("Visual style -> Photorealistic".to_owned());
    }

    if profile.immutable_traits.trim().is_empty() {
        defaulted.push("Physical traits not specified (left blank for Hero image)".to_owned());
    }

    if profile.expression_palette.is_empty() {
        defaulted.push("Expressions (using balanced default range)".to_owned());
    }
    if profile.environments.is_empty() {
        defaulted.push("Environments (using default studio/everyday locations)".to_owned());
    }
    if profile.outfits.is_empty() {
        defaulted.push("Outfits (using default wardrobe hints)".to_owned());
    }

    let (domain, _) = resolve_story_domain_and_outfit(story, &profile);
    if profile.hero_portrait_prompt.trim().is_empty() {
        let traits = if profile.immutable_traits.trim().is_empty() {
            format!("a {}", profile.class_token.trim())
        } else {
            format!(
                "a {} with {}",
                profile.class_token.trim(),
                profile.immutable_traits.trim().trim_end_matches('.')
            )
        };
        let outfit = profile
            .outfits
            .first()
            .map(String::as_str)
            .unwrap_or("wearing a simple fitted neutral top");
        let suffix = domain.style_suffix();
        profile.hero_portrait_prompt = format!(
            "Clean head-and-shoulders studio portrait of {traits}, calm neutral expression facing camera, {outfit}, even softbox lighting against a clean light-gray seamless backdrop, sharp 85mm lens focus. {suffix}"
        )
        .trim()
        .to_owned();
        defaulted.push("Hero portrait prompt (generated default template)".to_owned());
    }

    (profile, defaulted)
}

/// Builds Pass 2 `(system, user)` messages for synthesizing one chunk of Stage 2 shots.
#[allow(clippy::too_many_arguments)]
pub fn build_story_shots_chunk_messages(
    story: &StoryConfig,
    profile: &StoryCharacterProfile,
    domain: CharacterDomainPreset,
    keep_signature_outfit: bool,
    chunk: &[CharacterShotSpec],
    prior_labels: &[String],
    chunk_index: usize,
    total_chunks: usize,
) -> (String, String) {
    let outfit_rule = if keep_signature_outfit {
        "Set `outfit_hint` to `\"\"` because Signature Outfit lock is ON, while still placing literal `{outfit}` inside `prompt_body` and `caption_template`."
    } else {
        "Give each shot a distinct, story-authentic `outfit_hint` starting with `wearing ...` (falling back to natural everyday clothing only if the story gives no wardrobe cues), and include literal `{outfit}` inside `prompt_body` and `caption_template`. NEVER hardcode clothing, footwear, or accessories directly inside `prompt_body` or `caption_template` — keep variable wardrobe inside `outfit_hint`."
    };

    let concept_rule = if profile.signature_concepts.is_empty() {
        String::new()
    } else {
        let items: Vec<String> = profile
            .signature_concepts
            .iter()
            .map(|t| {
                format!(
                    "`{}` ({}, scope: {})",
                    t.display_name(),
                    t.category().label(),
                    t.scope.short_label()
                )
            })
            .collect();
        format!(
            "\n7. Signature Concept Tags ({}) will be automatically injected onto matching shots at generation/training time: NEVER hardcode conflicting items of those categories inside `prompt_body` or `caption_template`, and NEVER leak their physical/visual descriptions into `caption_template`.",
            items.join(", ")
        )
    };

    let system = format!(
        "You are a cinematographer and LoRA dataset designer generating Stage 2 character training shots from a Story Character Bible (visual style: {}).\n\
Return a JSON object `{{\"shots\": [...]}}` where EVERY input shot slot has an entry with exact keys: `id`, `label`, `prompt_body`, `caption_template`, `outfit_hint`.\n\
Strict Rules:\n\
1. Preserve EVERY shot's exact `id`, framing scale (`Close-Up`, `Portrait`, `Waist-Up`, `Full-Body`, `Profile`), and head/camera yaw orientation (`front`, `three_quarter_left`, `three_quarter_right`, `profile_left`, `profile_right`).\n\
2. Match facial expressions strongly to the Story Bible's `expression_palette` and emotional tone (e.g. horror -> surprise, fear, shock, anger, dread; wedding -> joy, radiant laughter, warm emotion; corporate -> focused determination, confident presentation), while keeping ~10–15% of shots calm/composed so the LoRA does not bake one extreme expression into the resting face.\n\
3. Place every shot inside a distinct environment and lighting mood from the Story Bible; vary actions, props, and compositions across shots so no two shots look repetitive. If any aspect is missing from the story, fall back cleanly to the slot's default blueprint.\n\
4. `label` must be a concise 2–5 word title reflecting the story scene and angle (e.g. `Fearful Attic Close-Up`, `Boardroom 3/4 Right`).\n\
5. {outfit_rule}\n\
6. Start `caption_template` with `{{trigger}}, ` and describe ONLY variable scene, framing, yaw/angle, expression, pose, `{{outfit}}`, environment, and lighting details — NEVER include immutable face/eye/hair/skin traits in `caption_template`.{concept_rule}\n\
8. Output ONLY the raw JSON object (no markdown fences, no commentary).",
        domain.label()
    );

    let sig_concepts_json: Vec<serde_json::Value> = profile
        .signature_concepts
        .iter()
        .map(|t| {
            serde_json::json!({
                "trigger_token": t.display_name(),
                "category": t.category().label(),
                "scope": t.scope.short_label(),
            })
        })
        .collect();
    let bible_json = serde_json::json!({
        "character_name": profile.character_name,
        "class_token": profile.class_token,
        "setting_summary": profile.setting_summary,
        "expression_palette": profile.expression_palette,
        "environments": profile.environments,
        "outfits": profile.outfits,
        "lighting_moods": profile.lighting_moods,
        "props_and_actions": profile.props_and_actions,
        "signature_concepts": sig_concepts_json,
    });
    let compact_slots: Vec<serde_json::Value> = chunk
        .iter()
        .map(|s| {
            serde_json::json!({
                "id": s.id,
                "category": s.category.short_label(),
                "expected_yaw": s.expected_yaw,
                "aspect": format!("{}x{}", s.width, s.height),
                "default_label": s.label,
                "default_prompt_body": s.prompt_body,
            })
        })
        .collect();

    let excerpt = truncate_prose(&story.prose, 2_400);
    let avoid_note = if prior_labels.is_empty() {
        String::new()
    } else {
        format!(
            "\nPreviously generated shot titles (avoid repeating these exact scenes/beats): {}\n",
            prior_labels.join(", ")
        )
    };

    let user = format!(
        "Chunk {}/{total_chunks} ({} shots).\n\
Story Bible:\n{}\n\
Story Excerpt:\n{excerpt}\n{avoid_note}\n\
Target Shot Slots (preserve id, category framing scale, and expected_yaw):\n{}",
        chunk_index + 1,
        chunk.len(),
        serde_json::to_string(&bible_json).unwrap_or_default(),
        serde_json::to_string(&compact_slots).unwrap_or_default(),
    );
    (system, user)
}

/// Parses Pass 2 shot synthesis JSON (supporting both `{"shots": [...]}` and bare arrays `[...]`).
pub fn parse_story_shots_json(raw: &str) -> Result<Vec<StoryShotPatch>, String> {
    let cleaned = clean_llm_output(raw);
    let slice = extract_json_array_or_object_slice(&cleaned);
    let val: serde_json::Value = serde_json::from_str(slice)
        .map_err(|e| format!("Invalid shot list JSON from Local LLM: {e}"))?;
    let arr = val
        .as_array()
        .or_else(|| val.get("shots").and_then(|v| v.as_array()))
        .ok_or_else(|| "Expected a JSON object with `shots` array".to_owned())?;
    let mut out = Vec::with_capacity(arr.len());
    for entry in arr {
        let id = json_string(entry, "id");
        if id.is_empty() {
            continue;
        }
        let prompt_body = json_string(entry, "prompt_body");
        if prompt_body.is_empty() {
            continue;
        }
        let label = json_string(entry, "label");
        let caption_template = json_string(entry, "caption_template");
        let outfit_hint = json_string(entry, "outfit_hint");
        out.push(StoryShotPatch {
            id,
            label,
            prompt_body,
            caption_template,
            outfit_hint,
        });
    }
    if out.is_empty() {
        return Err("Local LLM returned zero usable shot patches".to_owned());
    }
    Ok(out)
}

fn ensure_outfit_token(text: &str) -> String {
    let trimmed = text.trim();
    if trimmed.contains("{outfit}") {
        return trimmed.to_owned();
    }
    if let Some(stem) = trimmed.strip_suffix('.') {
        format!("{stem}, {{outfit}}.")
    } else {
        format!("{trimmed}, {{outfit}}.")
    }
}

fn ensure_trigger_and_outfit_caption(raw: &str, fallback: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return fallback.to_owned();
    }
    let with_trigger = if trimmed.contains("{trigger}") {
        trimmed.to_owned()
    } else {
        format!("{{trigger}}, {trimmed}")
    };
    if with_trigger.contains("{outfit}") {
        with_trigger
    } else {
        format!("{with_trigger}, {{outfit}}")
    }
}

/// Merges LLM `StoryShotPatch`es onto canonical Stage 2 blueprints with deterministic gap fallbacks,
/// returning `(merged_shots, synthesized_count, fallback_count)`.
pub fn merge_story_shots_with_fallbacks(
    blueprints: &[CharacterShotSpec],
    patches: &[StoryShotPatch],
    profile: &StoryCharacterProfile,
    keep_signature_outfit: bool,
) -> (Vec<CharacterShotSpec>, usize, usize) {
    let by_id: HashMap<&str, &StoryShotPatch> =
        patches.iter().map(|p| (p.id.as_str(), p)).collect();
    let mut merged = Vec::with_capacity(blueprints.len());
    let mut synthesized = 0usize;
    let mut fallbacks = 0usize;

    for (idx, bp) in blueprints.iter().enumerate() {
        let mut shot = bp.clone();
        let cycled_story_outfit = (!profile.outfits.is_empty())
            .then(|| profile.outfits[idx % profile.outfits.len()].trim())
            .filter(|s| !s.is_empty());

        if let Some(patch) = by_id.get(bp.id.as_str()) {
            let label = patch.label.trim();
            if !label.is_empty() {
                shot.label = if label.chars().count() > 52 {
                    let s: String = label.chars().take(51).collect();
                    format!("{s}…")
                } else {
                    label.to_owned()
                };
            }
            shot.prompt_body = ensure_outfit_token(&patch.prompt_body);
            shot.caption_template =
                ensure_trigger_and_outfit_caption(&patch.caption_template, &bp.caption_template);
            if !keep_signature_outfit {
                let oh = patch.outfit_hint.trim();
                if !oh.is_empty() {
                    shot.outfit_hint = oh.to_owned();
                } else if let Some(story_oh) = cycled_story_outfit {
                    shot.outfit_hint = story_oh.to_owned();
                }
            }
            synthesized += 1;
        } else {
            // Deterministic fallback to canonical blueprint shot (still carrying a story outfit if available).
            if !keep_signature_outfit && let Some(story_oh) = cycled_story_outfit {
                shot.outfit_hint = story_oh.to_owned();
            }
            fallbacks += 1;
        }
        merged.push(shot);
    }

    (merged, synthesized, fallbacks)
}

fn extract_completion_content(
    resp_text: &str,
    server: &ManagedServer,
) -> Result<String, ExpansionFailure> {
    let parsed: ChatResponse = serde_json::from_str(resp_text).map_err(|e| ExpansionFailure {
        summary: format!("Invalid JSON response from llama-server: {e}"),
        details: format!(
            "Response body:\n{resp_text}\n\nllama-server stderr:\n{}",
            server.stderr_tail()
        ),
        exit_code: None,
    })?;
    let content = parsed
        .choices
        .into_iter()
        .next()
        .and_then(|c| c.message.content)
        .unwrap_or_default();
    Ok(content)
}

/// Runs the full 2-pass Story -> Character LLM synthesis in a single `llama-server` boot,
/// shutting `llama-server` down unconditionally on completion, error, or cancellation.
#[allow(clippy::too_many_arguments)]
pub fn synthesize_character_from_story(
    cfg: &LocalLlmConfig,
    hf_hub_dir: &Path,
    hf_token: Option<&str>,
    story: &StoryConfig,
    story_work_item_name: &str,
    cancel: &Arc<AtomicBool>,
) -> Result<StoryCharacterSynthesis, ExpansionFailure> {
    if !cfg.enabled || cfg.model_id.trim().is_empty() {
        return Err(ExpansionFailure {
            summary: "Local LLM is not enabled or no GGUF model is selected".to_owned(),
            details:
                "Open System Config -> Local LLM, enable it, and select an installed GGUF model."
                    .to_owned(),
            exit_code: None,
        });
    }
    if story.prose.trim().is_empty() {
        return Err(ExpansionFailure {
            summary: "Story prose is empty".to_owned(),
            details:
                "Write or paste your story prose (setting, character traits, environments, outfits, and mood) before generating a Character."
                    .to_owned(),
            exit_code: None,
        });
    }
    if cancel.load(Ordering::Relaxed) {
        return Err(ExpansionFailure {
            summary: "Story synthesis cancelled".to_owned(),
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

    // --- Pass 1: Story Bible Extraction ---
    let (p1_sys, p1_user) = build_story_profile_messages(story, story_work_item_name);
    let p1_rf = Some(story_profile_response_format());
    let p1_resp = post_chat_completion_with_limits(
        port,
        cfg,
        p1_sys.clone(),
        p1_user.clone(),
        p1_rf,
        0.35,
        cfg.max_tokens.max(1536),
        &server,
        cancel,
    );
    let p1_body = match p1_resp {
        Ok(b) => b,
        Err(err) => {
            server.shutdown();
            return Err(err);
        }
    };
    let p1_content = match extract_completion_content(&p1_body, &server) {
        Ok(c) => c,
        Err(err) => {
            server.shutdown();
            return Err(err);
        }
    };
    let raw_profile = match parse_story_profile_json(&p1_content) {
        Ok(p) => p,
        Err(first_err) if !cancel.load(Ordering::Relaxed) => {
            // Retry once unconstrained if GBNF grammar clashed with the model's chat template.
            let retry_ok = post_chat_completion_with_limits(
                port,
                cfg,
                p1_sys,
                p1_user,
                None,
                0.35,
                cfg.max_tokens.max(1536),
                &server,
                cancel,
            )
            .ok()
            .and_then(|b| extract_completion_content(&b, &server).ok())
            .and_then(|c| parse_story_profile_json(&c).ok());
            match retry_ok {
                Some(p) => p,
                None => {
                    let tail = server.stderr_tail();
                    server.shutdown();
                    return Err(ExpansionFailure {
                        summary: format!("Could not parse Story Bible from Local LLM: {first_err}"),
                        details: format!(
                            "Raw output:\n{p1_content}\n\nllama-server stderr:\n{tail}"
                        ),
                        exit_code: None,
                    });
                }
            }
        }
        Err(err) => {
            let tail = server.stderr_tail();
            server.shutdown();
            return Err(ExpansionFailure {
                summary: format!("Could not parse Story Bible from Local LLM: {err}"),
                details: format!("Raw output:\n{p1_content}\n\nllama-server stderr:\n{tail}"),
                exit_code: None,
            });
        }
    };

    let (profile, mut defaulted_fields) =
        finalize_profile_with_defaults(raw_profile, story, story_work_item_name);
    let target_s2 = story.target_stage2_shot_count();
    let (domain, keep_signature_outfit) = resolve_story_domain_and_outfit(story, &profile);

    // Build canonical Stage 2 blueprint skeleton (12, 20, 32, or Custom 8..=64 slots).
    let stage2_blueprints: Vec<CharacterShotSpec> =
        build_default_shots_with_count(domain, target_s2, keep_signature_outfit)
            .into_iter()
            .filter(|s| s.stage == CharacterStage::Stage2Dataset)
            .collect();

    // --- Pass 2: Chunked Stage 2 Shot Synthesis ---
    let total_chunks = stage2_blueprints.len().div_ceil(SHOT_CHUNK_SIZE).max(1);
    let mut all_patches: Vec<StoryShotPatch> = Vec::with_capacity(stage2_blueprints.len());
    let mut prior_labels: Vec<String> = Vec::new();
    let mut failed_chunks = 0usize;

    for (chunk_idx, chunk) in stage2_blueprints.chunks(SHOT_CHUNK_SIZE).enumerate() {
        if cancel.load(Ordering::Relaxed) {
            server.shutdown();
            return Err(ExpansionFailure {
                summary: "Story synthesis cancelled".to_owned(),
                details: String::new(),
                exit_code: None,
            });
        }
        let (p2_sys, p2_user) = build_story_shots_chunk_messages(
            story,
            &profile,
            domain,
            keep_signature_outfit,
            chunk,
            &prior_labels,
            chunk_idx,
            total_chunks,
        );
        let p2_rf = Some(story_shots_response_format());
        let chunk_res = post_chat_completion_with_limits(
            port,
            cfg,
            p2_sys.clone(),
            p2_user.clone(),
            p2_rf,
            0.45,
            cfg.max_tokens.max(2048),
            &server,
            cancel,
        );
        let chunk_patches = match chunk_res {
            Ok(body) => {
                let content = extract_completion_content(&body, &server).unwrap_or_default();
                match parse_story_shots_json(&content) {
                    Ok(p) => Some(p),
                    Err(_) if !cancel.load(Ordering::Relaxed) => post_chat_completion_with_limits(
                        port,
                        cfg,
                        p2_sys,
                        p2_user,
                        None,
                        0.45,
                        cfg.max_tokens.max(2048),
                        &server,
                        cancel,
                    )
                    .ok()
                    .and_then(|b| extract_completion_content(&b, &server).ok())
                    .and_then(|c| parse_story_shots_json(&c).ok()),
                    Err(_) => None,
                }
            }
            Err(err) => {
                if cancel.load(Ordering::Relaxed) {
                    server.shutdown();
                    return Err(err);
                }
                None
            }
        };

        if let Some(patches) = chunk_patches {
            for p in &patches {
                if !p.label.trim().is_empty() {
                    prior_labels.push(p.label.trim().to_owned());
                }
            }
            all_patches.extend(patches);
        } else {
            failed_chunks += 1;
        }
    }

    server.shutdown();

    if failed_chunks > 0 {
        defaulted_fields.push(format!(
            "{failed_chunks}/{total_chunks} shot chunk(s) fell back to default blueprints"
        ));
    }

    let (stage2_shots, synthesized_shots, fallback_shots) = merge_story_shots_with_fallbacks(
        &stage2_blueprints,
        &all_patches,
        &profile,
        keep_signature_outfit,
    );

    Ok(StoryCharacterSynthesis {
        profile,
        stage2_shots,
        synthesized_shots,
        fallback_shots,
        defaulted_fields,
    })
}
