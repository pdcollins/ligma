//! Strongly-typed Ideogram 4.6 JSON prompt schemas, canonical-order serialization,
//! strict validation, and `llama-server` `response_format` JSON Schema builders.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Compact character cap ensuring serialized JSON stays safely under `Ideogram46Pipeline`'s
/// hard 2,048-token `max_sequence_length` (`ValueError` threshold).
pub const MAX_IDEOGRAM_JSON_CHARS: usize = 4_500;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdeogramPhotoStyle {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub aesthetics: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lighting: Option<String>,
    pub photo: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub medium: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color_palette: Option<Vec<String>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdeogramArtStyle {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub aesthetics: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lighting: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub medium: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub art_style: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color_palette: Option<Vec<String>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(untagged)]
pub enum IdeogramStyleDescription {
    Photo(IdeogramPhotoStyle),
    Art(IdeogramArtStyle),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(untagged)]
pub enum IdeogramElement {
    Object(IdeogramObjElement),
    Text(IdeogramTextElement),
}

/// Canonical object element key order: `type -> bbox -> desc -> color_palette`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct IdeogramObjElement {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bbox: Option<[u32; 4]>,
    pub desc: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color_palette: Option<Vec<String>>,
}

/// Canonical text element key order: `type -> bbox -> text -> desc -> color_palette`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct IdeogramTextElement {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bbox: Option<[u32; 4]>,
    pub text: String,
    pub desc: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color_palette: Option<Vec<String>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct IdeogramCompositionalDeconstruction {
    pub background: String,
    pub elements: Vec<IdeogramElement>,
}

/// Canonical T2I JSON key order:
/// `high_level_description -> style_description -> compositional_deconstruction`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct IdeogramT2iPrompt {
    pub high_level_description: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub style_description: Option<IdeogramStyleDescription>,
    pub compositional_deconstruction: IdeogramCompositionalDeconstruction,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdeogramInstructionItem {
    #[serde(rename = "type")]
    pub kind: String,
    pub desc: String,
}

/// Canonical Edit (`instruction_caption`) JSON key order (strictly no `bbox`):
/// `high_level_instruction -> content_change_instructions -> content_that_stay_the_same
///  -> style_change_instructions -> style_that_stay_the_same`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdeogramEditPrompt {
    pub high_level_instruction: String,
    pub content_change_instructions: Vec<IdeogramInstructionItem>,
    pub content_that_stay_the_same: Vec<IdeogramInstructionItem>,
    pub style_change_instructions: Vec<IdeogramInstructionItem>,
    pub style_that_stay_the_same: Vec<IdeogramInstructionItem>,
}

pub fn is_valid_hex_color(s: &str) -> bool {
    let bytes = s.as_bytes();
    bytes.len() == 7 && bytes[0] == b'#' && bytes[1..].iter().all(u8::is_ascii_hexdigit)
}

fn parse_palette(
    val: Option<&Value>,
    max_len: usize,
    ctx: &str,
) -> Result<Option<Vec<String>>, String> {
    let Some(v) = val else {
        return Ok(None);
    };
    if v.is_null() {
        return Ok(None);
    }
    let arr = v
        .as_array()
        .ok_or_else(|| format!("{ctx}.color_palette must be an array of #RRGGBB hex strings"))?;
    let mut out = Vec::new();
    for item in arr {
        let s = item
            .as_str()
            .ok_or_else(|| format!("{ctx}.color_palette entries must be strings"))?
            .trim()
            .to_ascii_uppercase();
        if !is_valid_hex_color(&s) {
            return Err(format!("{ctx}.color_palette contains invalid hex `{s}`"));
        }
        if out.len() < max_len {
            out.push(s);
        }
    }
    if out.is_empty() {
        Ok(None)
    } else {
        Ok(Some(out))
    }
}

fn parse_bbox(val: Option<&Value>, ctx: &str) -> Result<Option<[u32; 4]>, String> {
    let Some(v) = val else {
        return Ok(None);
    };
    if v.is_null() {
        return Ok(None);
    }
    let arr = v
        .as_array()
        .ok_or_else(|| format!("{ctx}.bbox must be [y_min, x_min, y_max, x_max]"))?;
    if arr.len() != 4 {
        return Err(format!("{ctx}.bbox must have exactly 4 integers"));
    }
    let mut coords = [0u32; 4];
    for (i, n) in arr.iter().enumerate() {
        let num = n
            .as_u64()
            .ok_or_else(|| format!("{ctx}.bbox coordinates must be integers in 0..=1000"))?;
        if num > 1000 {
            return Err(format!("{ctx}.bbox coordinate {num} exceeds 1000"));
        }
        coords[i] = num as u32;
    }
    if !(coords[0] < coords[2] && coords[1] < coords[3]) {
        return Err(format!(
            "{ctx}.bbox {:?} must satisfy y_min < y_max and x_min < x_max",
            coords
        ));
    }
    Ok(Some(coords))
}

fn opt_non_empty_str(obj: &serde_json::Map<String, Value>, key: &str) -> Option<String> {
    obj.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

fn contains_key_recursive(val: &Value, needle: &str) -> bool {
    match val {
        Value::Object(map) => {
            map.contains_key(needle) || map.values().any(|v| contains_key_recursive(v, needle))
        }
        Value::Array(arr) => arr.iter().any(|v| contains_key_recursive(v, needle)),
        _ => false,
    }
}

/// Validates and canonically serializes an Ideogram 4.6 T2I JSON object (exact trained key order).
pub fn validate_and_format_t2i(raw_json: &str) -> Result<String, String> {
    let val: Value = serde_json::from_str(raw_json)
        .map_err(|e| format!("LLM returned invalid Ideogram 4.6 T2I JSON: {e}"))?;
    let obj = val
        .as_object()
        .ok_or_else(|| "Ideogram 4.6 T2I JSON must be a JSON object".to_owned())?;

    let high_level_description =
        opt_non_empty_str(obj, "high_level_description").ok_or_else(|| {
            "Ideogram 4.6 T2I JSON missing required `high_level_description`".to_owned()
        })?;

    let style_description = if let Some(sv) = obj.get("style_description")
        && !sv.is_null()
    {
        let smap = sv
            .as_object()
            .ok_or_else(|| "`style_description` must be a JSON object".to_owned())?;
        let photo = opt_non_empty_str(smap, "photo");
        let art_style = opt_non_empty_str(smap, "art_style");
        if photo.is_some() && art_style.is_some() {
            return Err(
                "Ideogram 4.6 `style_description` cannot include both `photo` and `art_style`"
                    .to_owned(),
            );
        }
        let aesthetics = opt_non_empty_str(smap, "aesthetics");
        let lighting = opt_non_empty_str(smap, "lighting");
        let medium = opt_non_empty_str(smap, "medium");
        let color_palette = parse_palette(smap.get("color_palette"), 16, "style_description")?;
        if let Some(photo_str) = photo {
            Some(IdeogramStyleDescription::Photo(IdeogramPhotoStyle {
                aesthetics,
                lighting,
                photo: photo_str,
                medium,
                color_palette,
            }))
        } else {
            Some(IdeogramStyleDescription::Art(IdeogramArtStyle {
                aesthetics,
                lighting,
                medium,
                art_style,
                color_palette,
            }))
        }
    } else {
        None
    };

    let comp = obj
        .get("compositional_deconstruction")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            "Ideogram 4.6 T2I JSON missing required `compositional_deconstruction` object"
                .to_owned()
        })?;
    let background = opt_non_empty_str(comp, "background").ok_or_else(|| {
        "Ideogram 4.6 `compositional_deconstruction` missing `background`".to_owned()
    })?;
    let raw_elements = comp
        .get("elements")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            "Ideogram 4.6 `compositional_deconstruction` missing `elements` array".to_owned()
        })?;

    let mut elements = Vec::with_capacity(raw_elements.len());
    for (idx, ev) in raw_elements.iter().enumerate() {
        let ctx = format!("elements[{idx}]");
        let emap = ev
            .as_object()
            .ok_or_else(|| format!("{ctx} must be a JSON object"))?;
        let kind = opt_non_empty_str(emap, "type").unwrap_or_else(|| "obj".to_owned());
        let bbox = parse_bbox(emap.get("bbox"), &ctx)?;
        let desc = opt_non_empty_str(emap, "desc")
            .ok_or_else(|| format!("{ctx} missing required `desc`"))?;
        let color_palette = parse_palette(emap.get("color_palette"), 5, &ctx)?;
        if kind == "text" {
            let text_val = opt_non_empty_str(emap, "text")
                .ok_or_else(|| format!("{ctx} of type `text` missing required `text` field"))?;
            elements.push(IdeogramElement::Text(IdeogramTextElement {
                kind: "text".to_owned(),
                bbox,
                text: text_val,
                desc,
                color_palette,
            }));
        } else {
            elements.push(IdeogramElement::Object(IdeogramObjElement {
                kind: "obj".to_owned(),
                bbox,
                desc,
                color_palette,
            }));
        }
    }

    let canonical = IdeogramT2iPrompt {
        high_level_description,
        style_description,
        compositional_deconstruction: IdeogramCompositionalDeconstruction {
            background,
            elements,
        },
    };

    let compact = serde_json::to_string(&canonical)
        .map_err(|e| format!("Failed serializing canonical Ideogram T2I JSON: {e}"))?;
    if compact.len() > MAX_IDEOGRAM_JSON_CHARS {
        return Err(format!(
            "Ideogram 4.6 T2I JSON exceeds {MAX_IDEOGRAM_JSON_CHARS} chars ({} chars; risk of 2048-token overflow)",
            compact.len()
        ));
    }
    serde_json::to_string_pretty(&canonical).map_err(|e| e.to_string())
}

/// Validates and canonically serializes an Ideogram 4.6 Edit (`instruction_caption`) JSON object.
pub fn validate_and_format_edit(raw_json: &str) -> Result<String, String> {
    let val: Value = serde_json::from_str(raw_json)
        .map_err(|e| format!("LLM returned invalid Ideogram 4.6 edit JSON: {e}"))?;
    let obj = val
        .as_object()
        .ok_or_else(|| "Ideogram 4.6 edit JSON must be a JSON object".to_owned())?;
    if contains_key_recursive(&val, "bbox") {
        return Err(
            "Ideogram 4.6 edit (`instruction_caption`) JSON must not contain `bbox` coordinates"
                .to_owned(),
        );
    }

    let high_level_instruction =
        opt_non_empty_str(obj, "high_level_instruction").ok_or_else(|| {
            "Ideogram 4.6 edit JSON missing required `high_level_instruction`".to_owned()
        })?;

    let parse_items = |key: &str,
                       default_type: &str|
     -> Result<Vec<IdeogramInstructionItem>, String> {
        let Some(v) = obj.get(key) else {
            return Ok(Vec::new());
        };
        let arr = v
            .as_array()
            .ok_or_else(|| format!("Ideogram 4.6 edit JSON `{key}` must be an array"))?;
        let mut out = Vec::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            let map = item
                .as_object()
                .ok_or_else(|| format!("`{key}[{i}]` must be an object"))?;
            let desc = opt_non_empty_str(map, "desc")
                .ok_or_else(|| format!("`{key}[{i}]` missing `desc`"))?;
            let kind = opt_non_empty_str(map, "type").unwrap_or_else(|| default_type.to_owned());
            out.push(IdeogramInstructionItem { kind, desc });
        }
        Ok(out)
    };

    let canonical = IdeogramEditPrompt {
        high_level_instruction,
        content_change_instructions: parse_items("content_change_instructions", "object_modify")?,
        content_that_stay_the_same: parse_items(
            "content_that_stay_the_same",
            "object_reference:object_same",
        )?,
        style_change_instructions: parse_items("style_change_instructions", "style_modify")?,
        style_that_stay_the_same: parse_items("style_that_stay_the_same", "style_reference")?,
    };

    let compact = serde_json::to_string(&canonical)
        .map_err(|e| format!("Failed serializing canonical Ideogram edit JSON: {e}"))?;
    if compact.len() > MAX_IDEOGRAM_JSON_CHARS {
        return Err(format!(
            "Ideogram 4.6 edit JSON exceeds {MAX_IDEOGRAM_JSON_CHARS} chars ({} chars)",
            compact.len()
        ));
    }
    serde_json::to_string_pretty(&canonical).map_err(|e| e.to_string())
}

/// OpenAI-compatible `response_format` JSON Schema for `{prompt, negative_prompt}` expansion.
pub fn prompt_and_negative_response_format() -> Value {
    json!({
        "type": "json_schema",
        "json_schema": {
            "name": "prompt_and_negative",
            "strict": true,
            "schema": {
                "type": "object",
                "properties": {
                    "prompt": { "type": "string", "minLength": 1 },
                    "negative_prompt": { "type": "string" }
                },
                "required": ["prompt", "negative_prompt"],
                "additionalProperties": false
            }
        }
    })
}

/// OpenAI-compatible `response_format` JSON Schema for Ideogram 4.6 T2I JSON prompts.
pub fn ideogram_t2i_response_format() -> Value {
    json!({
        "type": "json_schema",
        "json_schema": {
            "name": "ideogram_t2i_prompt",
            "strict": false,
            "schema": {
                "type": "object",
                "properties": {
                    "high_level_description": { "type": "string" },
                    "style_description": {
                        "type": "object",
                        "properties": {
                            "aesthetics": { "type": "string" },
                            "lighting": { "type": "string" },
                            "photo": { "type": "string" },
                            "medium": { "type": "string" },
                            "art_style": { "type": "string" },
                            "color_palette": { "type": "array", "items": { "type": "string" } }
                        }
                    },
                    "compositional_deconstruction": {
                        "type": "object",
                        "properties": {
                            "background": { "type": "string" },
                            "elements": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "type": { "type": "string", "enum": ["obj", "text"] },
                                        "bbox": {
                                            "type": "array",
                                            "items": { "type": "integer" },
                                            "minItems": 4,
                                            "maxItems": 4
                                        },
                                        "text": { "type": "string" },
                                        "desc": { "type": "string" },
                                        "color_palette": { "type": "array", "items": { "type": "string" } }
                                    },
                                    "required": ["type", "desc"]
                                }
                            }
                        },
                        "required": ["background", "elements"]
                    }
                },
                "required": ["high_level_description", "compositional_deconstruction"]
            }
        }
    })
}

/// OpenAI-compatible `response_format` JSON Schema for Ideogram 4.6 Edit (`instruction_caption`).
pub fn ideogram_edit_response_format() -> Value {
    let item_schema = json!({
        "type": "object",
        "properties": {
            "type": { "type": "string" },
            "desc": { "type": "string" }
        },
        "required": ["type", "desc"]
    });
    json!({
        "type": "json_schema",
        "json_schema": {
            "name": "ideogram_edit_prompt",
            "strict": true,
            "schema": {
                "type": "object",
                "properties": {
                    "high_level_instruction": { "type": "string" },
                    "content_change_instructions": { "type": "array", "items": item_schema },
                    "content_that_stay_the_same": { "type": "array", "items": item_schema },
                    "style_change_instructions": { "type": "array", "items": item_schema },
                    "style_that_stay_the_same": { "type": "array", "items": item_schema }
                },
                "required": [
                    "high_level_instruction",
                    "content_change_instructions",
                    "content_that_stay_the_same",
                    "style_change_instructions",
                    "style_that_stay_the_same"
                ],
                "additionalProperties": false
            }
        }
    })
}
