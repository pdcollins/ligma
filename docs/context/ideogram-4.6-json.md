# Ideogram 4.6 JSON Prompting & Conversion Reference

Exact JSON schemas, validation constraints, and NL→JSON system prompt for `ideogram-ai/Ideogram-4.6-dev` (`Ideogram46Pipeline`; see [ideogram-4.6.md](ideogram-4.6.md)).

## When to Use JSON vs. Plain Text

| Task | Format | Why |
| --- | --- | --- |
| T2I with multiple subjects, typography, or exact hex palette | **T2I JSON** (`high_level_description`) | Prevents dropped objects, locks `#RRGGBB` colors, places items via `bbox` |
| Reusable layout across a batch (posters/cards) | **T2I JSON** | Keep `bbox` + `style_description` fixed while swapping `desc`/`text` |
| Simple single-change image edit | **Plain text** (or `instruction_caption` JSON) | Plain EN/ZH works well; use `instruction_caption` JSON if edits drift |

> **Serialization rule:** Pass compact JSON (`json.dumps(payload, ensure_ascii=False, separators=(",", ":"))`) directly with **no Markdown code fences**, exact canonical key ordering, and total compact length **≤ 4,500 chars** (so `Ideogram46Pipeline`'s hard 2,048-token Qwen3-VL budget never raises `ValueError`). Missing required keys causes the model to fall back to plain-text parsing.

## 1. Text-to-Image JSON Schema

Keep the three top-level keys in exact order:
1. `high_level_description` *(required, `str`)* — 1–2 sentence full-scene summary.
2. `style_description` *(optional, `dict`)* — pick **either** `photo` **or** `art_style` (never both):
   - **Photo key order:** `aesthetics` → `lighting` → `photo` → `medium` → `color_palette`
   - **Non-photo key order:** `aesthetics` → `lighting` → `medium` → `art_style` → `color_palette`
   - `medium`: `"photograph"`, `"illustration"`, `"3D render"`, `"painting"`, `"graphic_design"`.
   - `color_palette`: up to **16** uppercase 6-digit `#RRGGBB` hex strings.
3. `compositional_deconstruction` *(required, `dict`)*:
   - `background` *(required, `str`)* — scene shell, atmosphere, ground/wall (no foreground subjects).
   - `elements` *(required, `list[dict]`)* — **most important first** (trailing items truncate if >10k chars).

Element key orders:
- **Object (`"obj"`):** `type` → `bbox` *(opt)* → `desc` → `color_palette` *(opt, ≤5 `#RRGGBB`)*
- **Text (`"text"`):** `type` → `bbox` *(opt)* → `text` *(exact verbatim string)* → `desc` → `color_palette` *(opt, ≤5 `#RRGGBB`)*

### `bbox` Cheat Sheet (0–1000 Normalized Grid)

- Order is **`[y_min, x_min, y_max, x_max]`** (`[0, 0]` = top-left; **`y` comes before `x`**; aspect-ratio independent).
- Top banner: `[30, 50, 150, 950]` · Centered 9:16 subject: `[180, 120, 880, 880]` · Footer text: `[880, 150, 960, 850]`.
- Omit `bbox` to let the model place an element naturally.

### Complete T2I JSON Example (9:16 Poster)

```json
{
  "high_level_description": "A vertical 9:16 editorial portrait of a fighter in a dark gi standing in a dimly lit dojo with bold golden title typography at the top.",
  "style_description": {
    "aesthetics": "dramatic, gritty, high-contrast athletic editorial",
    "lighting": "overhead warm tungsten spotlight with cool slate rim light",
    "photo": "85mm portrait lens, f/2.0, crisp focus on eyes and fabric weave",
    "medium": "photograph",
    "color_palette": ["#0E1116", "#1F2937", "#D4A843", "#F3EFE6"]
  },
  "compositional_deconstruction": {
    "background": "Dark matte charcoal dojo wall with subtle wood grain and soft atmospheric haze near the floor.",
    "elements": [
      {
        "type": "obj",
        "bbox": [180, 140, 960, 860],
        "desc": "An athletic martial artist standing in a confident three-quarter stance wearing a heavyweight charcoal-black cotton gi and tied black belt, hands taped, calm focused expression.",
        "color_palette": ["#141619", "#E5C19B", "#D4A843"]
      },
      {
        "type": "text",
        "bbox": [40, 60, 150, 940],
        "text": "WINTER OPEN 2026",
        "desc": "Large bold condensed sans-serif headline in brushed metallic gold, centered across the top margin."
      }
    ]
  }
}
```

## 2. Image-Editing JSON Schema (`instruction_caption`)

Rules (different from T2I): **never include `bbox` or numeric coordinates**; refer to inputs as `"image 1"`, `"image 2"`; explicitly state both changes and preserved regions.

Keep the five keys in exact order:
1. `high_level_instruction` (`str`) — one sentence relative to `"image 1"` (and `"image 2"`, ...).
2. `content_change_instructions` (`list`) — items `{"type": "...", "desc": "..."}`.
3. `content_that_stay_the_same` (`list`) — items `{"type": "object_reference:object_same", "desc": "..."}`.
4. `style_change_instructions` (`list`) — `[]` if unchanged.
5. `style_that_stay_the_same` (`list`) — items `{"type": "style_reference", "desc": "..."}`.

```json
{
  "high_level_instruction": "Replace the plain hoodie on the person in image 1 with the tailored navy blazer from image 2 while keeping everything else identical.",
  "content_change_instructions": [
    {"type": "object_modify", "desc": "Replace the grey hoodie on the person in image 1 with the structured navy wool blazer from image 2, fitted naturally to their shoulders and posture."}
  ],
  "content_that_stay_the_same": [
    {"type": "object_reference:object_same", "desc": "The person's face, hairstyle, skin tone, expression, and pose from image 1."},
    {"type": "object_reference:object_same", "desc": "The entire background, framing, and camera angle from image 1."}
  ],
  "style_change_instructions": [],
  "style_that_stay_the_same": [
    {"type": "style_reference", "desc": "The soft natural window lighting, film grain, color grading, and shallow depth of field from image 1."}
  ]
}
```

## 3. Python Validator Helper

```python
import json, re
from typing import Any

HEX_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")

def serialize_t2i_prompt(caption: dict[str, Any]) -> str:
    assert "high_level_description" in caption
    comp = caption.get("compositional_deconstruction", {})
    assert "background" in comp and "elements" in comp
    style = caption.get("style_description", {})
    assert not ("photo" in style and "art_style" in style), "photo and art_style are mutually exclusive"
    assert len(style.get("color_palette", [])) <= 16
    for hx in style.get("color_palette", []):
        assert HEX_RE.match(hx), f"Invalid hex: {hx}"
    for el in comp["elements"]:
        if "bbox" in el:
            y0, x0, y1, x1 = el["bbox"]
            assert 0 <= y0 < y1 <= 1000 and 0 <= x0 < x1 <= 1000, f"Invalid bbox: {el['bbox']}"
        assert len(el.get("color_palette", [])) <= 5
        for hx in el.get("color_palette", []):
            assert HEX_RE.match(hx), f"Invalid element hex: {hx}"
    payload = json.dumps(caption, ensure_ascii=False)
    assert len(payload) <= 10000, f"Prompt exceeds 10000 chars ({len(payload)})"
    return payload
```

## 4. Local LLM System Prompt (NL → Ideogram T2I JSON)

Use with `llama-server` / local prompt expander ([local-llm.md](local-llm.md)):

```text
Convert the user's natural-language image prompt into a single valid JSON object (no Markdown fences, no commentary) using this exact top-level key order:
1. "high_level_description": 1-2 sentences summarizing the whole image.
2. "style_description": optional object with keys in order:
   - For photos: "aesthetics", "lighting", "photo", "medium", "color_palette"
   - For non-photos: "aesthetics", "lighting", "medium", "art_style", "color_palette"
   Never include both "photo" and "art_style". "color_palette" accepts up to 16 six-digit #RRGGBB hex strings.
3. "compositional_deconstruction": object with "background" (string) and "elements" (list, most important first).
   - Object items: {"type": "obj", "bbox": [y_min, x_min, y_max, x_max], "desc": "...", "color_palette": [...]}
   - Text items: {"type": "text", "bbox": [y_min, x_min, y_max, x_max], "text": "EXACT TEXT", "desc": "...", "color_palette": [...]}
   - "bbox" and "color_palette" (max 5 hexes) are optional. Coordinates are 0-1000 with [0, 0] at top-left and y before x.
Do not invent unrequested text overlays. Keep total JSON under 10,000 characters.
```
