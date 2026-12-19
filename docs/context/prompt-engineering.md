# Image Prompt Engineering Guide (FLUX.2-klein vs. Qwen-Image-Edit vs. Ideogram 4.6)

Guide for local LLMs ([local-llm.md](local-llm.md)) and coding agents translating user intent into model-specific prompts and pipeline args for local image generation/editing. For video prompting, see [wan22-prompting.md](wan22-prompting.md).

## 1. Quick Model Routing

| Model | Best Use Cases | Prompt Format | CFG / Negative | Reference Anchoring |
| --- | --- | --- | --- | --- |
| **`FLUX.2-klein-9b-kv`** ([flux2-klein.md](flux2-klein.md)) | Fast 4-step T2I, quick style/pose/scene variations with cached refs | **Rich natural prose** (subject → action → materials → lighting → camera) | **None** (distilled) | Describe refs & how they combine in prose (`image=[...]`) |
| **`Qwen-Image-Edit-2511`** ([qwen-image-edit.md](qwen-image-edit.md)) | Instruction-based retouching, multi-person fusion, material swaps | **Imperative edit + preservation** ("Change X to Y, keep Z unchanged") | **Required:** `true_cfg_scale=4.0` + `negative_prompt=" "` | Anchor by index/position (`image 1`, `image 2`, left/right) |
| **`Ideogram-4.6-dev`** ([ideogram-4.6.md](ideogram-4.6.md)) | Posters, typography, exact `#RRGGBB` palettes, layouts, multi-turn surgical edits | **Structured JSON** ([ideogram-4.6-json.md](ideogram-4.6-json.md)) for T2I; 1-change prose or `instruction_caption` JSON for edits | **None** (12-step CFG-free) | Strictly `"image 1"`, `"image 2"` in `reference_images=[[...]]` |

## 2. Universal Anti-Patterns

- **No SD1.5/SDXL tag-soup:** Never emit `"masterpiece, best quality, 8k, ultra detailed, trending on artstation, photorealistic, sharp focus"`. All three models are VLM-backed (`Qwen3` / `Qwen2.5-VL` / `Qwen3-VL`) and respond to concrete visual descriptions.
- **No negative phrasing in positive prompts:** Avoid `"no blur, no extra fingers, without text, not deformed"` inside `prompt`; CFG-free models can render the negated noun. Describe what *should* appear instead.
- **Quote exact literal text:** Wrap signage/titles in double quotes (`"WINTER OPEN 2026"`), or use Ideogram's `"type": "text"` JSON block.

## 3. Model-Specific Rules

### `FLUX.2-klein-9b-kv` (`Flux2KleinKVPipeline`)

- Write **1–3 crisp sentences** of descriptive prose:
  1. **Shot & subject:** framing, identity, pose, expression, clothing/materials.
  2. **Action & setting:** activity and environment/background.
  3. **Lighting & optics:** light direction/quality (*"warm tungsten key light, cool slate rim light"*) and lens/medium (*"85mm lens, shallow depth of field"* or *"matte gouache illustration"*).
- **Multi-ref (`image=[ref1, ref2]`):** Name each reference by visual content (*"The person from the first reference wearing the navy blazer from the second reference..."*) so KV-cached attention binds attributes cleanly.

### `Qwen-Image-Edit-2511` (`QwenImageEditPlusPipeline`)

- Use **Imperative Edit + Explicit Preservation**:
  1. **Action first:** *"Change the..."*, *"Replace the..."*, *"Place the..."*, *"Remove..."*.
  2. **Spatial & material specifics:** colors, textures, relative positions (*"on the left"*, *"facing each other"*).
  3. **Preservation clause:** state what stays untouched (*"keeping the subject's face, hairstyle, pose, lighting, and background unchanged"*).
- Always pair with `true_cfg_scale=4.0` and `negative_prompt=" "` (omitting `negative_prompt` disables CFG).

### `Ideogram-4.6-dev` (`Ideogram46Pipeline`)

- **T2I / complex layouts → raw JSON (no Markdown fences):** Top-level key order `high_level_description`, `style_description` (`photo` XOR `art_style`, ≤16 `#RRGGBB` hexes), `compositional_deconstruction` (`background` + `elements` with optional `[y_min, x_min, y_max, x_max]` `bbox` on `0–1000` grid). Most important elements first; total ≤10,000 chars. Full schema & validator: [ideogram-4.6-json.md](ideogram-4.6-json.md).
- **Editing → one focused change per pass:** Chain calls for multi-step edits. Refer strictly to `"image 1"`, `"image 2"`, etc. Use concise single-change prose or the 5-key `instruction_caption` JSON (no `bbox`).

## 4. Intent-to-Prompt Examples

### Example A: Vertical Poster with Typography

*Intent:* "Vertical poster for a winter grappling tournament with a fighter in a dark gi and gold text saying WINTER OPEN 2026 at the top."

- **`FLUX.2-klein-9b-kv`:**
  > A dramatic vertical editorial portrait photograph of an athletic martial artist standing in a dimly lit charcoal dojo, wearing a heavyweight black cotton gi with a tied black belt and taped hands. An overhead warm tungsten spotlight illuminates the fighter with a cool slate rim light against matte dark wood walls. At the top of the frame, bold brushed metallic gold sans-serif lettering reads "WINTER OPEN 2026". Shot on an 85mm lens at f/2.0 with crisp fabric detail.
- **`Ideogram-4.6-dev` (optimal for typography/palette):** Use the full T2I JSON structure in [ideogram-4.6-json.md](ideogram-4.6-json.md) with `"type": "obj"` for the fighter (`bbox: [180, 140, 960, 860]`) and `"type": "text"` for `"WINTER OPEN 2026"` (`bbox: [40, 60, 150, 940]`).

### Example B: Multi-Reference Wardrobe Transfer

*Intent:* "Put the jacket from the second photo onto the person in the first photo."

- **`FLUX.2-klein-9b-kv` (`image=[img1, img2]`):**
  > The person from the first reference image wearing the tailored navy wool blazer from the second reference image, fitted naturally over their shoulders, keeping their face, hairstyle, pose, and the soft indoor background consistent.
- **`Qwen-Image-Edit-2511` (`image=[img1, img2]`):**
  > Replace the shirt worn by the person in image 1 with the tailored navy wool blazer from image 2, fitted naturally to their shoulders and arms. Keep the person's face, expression, hairstyle, pose, lighting, and the entire background from image 1 unchanged.
- **`Ideogram-4.6-dev` (`reference_images=[[img1, img2]]`):**
  > Put the tailored navy wool blazer from image 2 onto the person in image 1, fitted naturally to their shoulders, and keep their face, pose, lighting, and background from image 1 identical.

## 5. Pre-Flight Checklist

1. **Format match:** Prose (`FLUX.2`), imperative + preservation (`Qwen`), or raw JSON / 1-change instruction (`Ideogram`).
2. **Clean wording:** Zero tag-soup (`8k`, `masterpiece`) and zero `"no ..."` negation in positive prompts.
3. **Reference alignment:** Indices match input order (`image 1`, `image 2`) and pipeline arg (`image=` vs `reference_images=[[...]]`).
4. **Text & colors:** Exact text quoted verbatim; `#RRGGBB` hex palettes used in Ideogram JSON when color fidelity matters.
5. **Valid Ideogram JSON:** Ordered top-level keys, `photo` XOR `art_style`, `bbox` in `0–1000` (`[y_min, x_min, y_max, x_max]`), ≤10,000 chars, no fences.
