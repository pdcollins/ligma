# Image Prompt Engineering Guide (All Supported Image Models)

Guide for local LLMs ([local-llm.md](local-llm.md)) and coding agents translating user intent into model-specific prompts and pipeline args for local image generation/editing. For video prompting, see [wan22-prompting.md](wan22-prompting.md) and [video-prompting.md](video-prompting.md).

## 1. Quick Model Routing

| Model | Best Use Cases | Prompt Format | CFG / Negative | Reference Anchoring |
| --- | --- | --- | --- | --- |
| **`FLUX.3 Image Klein`** ([flux3-klein.md](flux3-klein.md)) | 16-step unified T2I, multi-ref editing (up to 10 refs), typography & optional `bbox` layout | **Rich self-contained scene caption** (100–350 words T2I; complete target caption or imperative edit + preservation for I2I; optional trailing 0–1000 `bbox` JSON) | Distilled: **None** (16 steps); Base: CFG `3.5` + neg (50 steps) | Up to 10 refs (`the first image`, `the second image`, or `<ref_image_0>` with `bbox`) |
| **`FLUX.2-klein-9b-kv`** ([flux2-klein.md](flux2-klein.md)) | Fast 4-step T2I, quick style/pose/scene variations with cached refs | **Rich natural prose** (subject → action → materials → lighting → camera) | **None** (distilled) | Describe refs & how they combine in prose (`image=[...]`) |
| **`FLUX.1` / `FLUX.1-Kontext` / `FLUX.2-dev`** ([flux1-and-flux2.md](flux1-and-flux2.md)) | High-detail T2I (`FLUX.1-dev`, `schnell`, `FLUX.2-dev`) & surgical single-ref editing (`Kontext`) | **Natural prose** (T2I) or **explicit single-change edit + preservation** (`Kontext`) | Guidance-distilled (no negative prompt) | Single ref (`Kontext` / img2img `strength`) |
| **`Ideogram-4.6-dev`** ([ideogram-4.6.md](ideogram-4.6.md)) | Posters, typography, exact `#RRGGBB` palettes, layouts, multi-turn surgical edits | **Structured JSON** ([ideogram-4.6-json.md](ideogram-4.6-json.md)) for T2I; 1-change prose or `instruction_caption` JSON for edits | **None** (12-step CFG-free) | Strictly `"image 1"`, `"image 2"` in `reference_images=[[...]]` |
| **`Qwen-Image-Edit-2511`** ([qwen-image-edit.md](qwen-image-edit.md)) | Instruction-based retouching, multi-person fusion, material swaps | **Imperative edit + preservation** ("Change X to Y, keep Z unchanged") | **Required:** `true_cfg_scale=4.0` + `negative_prompt=" "` | Anchor with `Picture 1`, `Picture 2` (trained reference tokens) |
| **`Qwen-Image` / `Qwen-Image-2.1`** ([qwen-image.md](qwen-image.md)) | Photoreal T2I, bilingual text rendering, unified multi-ref editing (`2.1`) | **Descriptive natural prose** (T2I) or **imperative edit + preservation** (with refs) | `true_cfg_scale=4.0` + negative prompt (`2512`/base); none on `2.1` | Optional multi-ref (`2.1`, up to 10 refs using `<image1>`, `<image2>`) |
| **`Z-Image` / `Z-Image-Turbo`** ([z-image-and-hidream.md](z-image-and-hidream.md)) | Ultra-fast 8-step photoreal T2I (`Turbo`), bilingual text, I2I | **Concrete natural prose** (subject, materials, lighting, lens, quoted text) | `Turbo`: CFG `0.0` (no neg); `Base`: CFG `~4.5` + neg | Optional I2I ref (`strength`) |
| **`Stable Diffusion 3.5`** ([stable-diffusion.md](stable-diffusion.md)) | Versatile MMDiT-X T2I, varied art styles, typography | **Descriptive prose** (CLIP + T5-XXL friendly, rich visual detail) | CFG `4.5` + negative prompt (`Turbo`: CFG `0.0`) | Optional I2I ref (`strength`) |
| **`SDXL` & `SD 1.5`** ([stable-diffusion.md](stable-diffusion.md)) | Fast low-VRAM T2I/I2I, vast community fine-tune & LoRA ecosystem | **Concise descriptive clauses** (front-load subject/style within 75 CLIP tokens) | CFG `7.0–7.5` + focused negative prompt | Optional I2I ref (`strength`) |
| **`HiDream-I1`** ([z-image-and-hidream.md](z-image-and-hidream.md)) | High-fidelity 17B MIT-licensed T2I with Llama-3.1 + T5 + CLIP | **Detailed natural prose** (long-context prompt adherence) | `Full`: CFG `5.0` + neg; `Dev`/`Fast`: CFG `0.0` | T2I |

## 2. Universal Anti-Patterns

- **No tag-soup spam:** Never emit `"masterpiece, best quality, 8k, ultra detailed, trending on artstation, photorealistic, sharp focus"`. Even for SDXL/SD 1.5, prefer concrete visual specifics (lighting, lens, medium, textures) over hollow buzzwords.
- **No negative phrasing in positive prompts:** Avoid `"no blur, no extra fingers, without text, not deformed"` inside `prompt`. Place exclusions in `negative_prompt` only on models that support CFG + negative prompts; otherwise describe what *should* appear.
- **Quote exact literal text:** Wrap signage/titles in double quotes (`"WINTER OPEN 2026"`), or use Ideogram's `"type": "text"` JSON block.

## 3. Model-Specific Rules

### `FLUX.3 Image Klein` (`flux-3-image-klein` / `flux-3-image-klein-base`)

- **Full scene captions (no terse keywords):** Trained on upsampled captions (up to 8192 Qwen3-VL tokens). Open with medium/style (*"Full-color outdoor photograph, ..."*, *"Studio photograph, ..."*), then scene, lighting, camera framing, subjects (concrete colors, materials, pose, clothing), and frame-relative layout (*"On the left, ..."*, *"In the background, ..."*). Typical length: **100–250 words** for T2I, **50–150 words** for edits.
- **Editing & multi-reference (up to 10 refs):** For single-ref edits, write an explicit imperative instruction naming concrete end states, knock-on lighting/shadow effects, and a closing preservation clause (or describe the full target scene with the edit folded in). For multi-reference composition, identify each source by ordinal (*"the first image"*, *"the second image"*).
- **Typography & colors:** Quote rendered text verbatim in double quotes (`"MORNING GLORY BAKERY"`) with font, color, and placement; attach `#RRGGBB` hex codes directly to named objects.
- **Optional bounding-box layout:** Append a single-line JSON array of `{"id": "...", "bbox": [y_min, x_min, y_max, x_max], "desc": "..."}` (0–1000 grid) after the caption and cite each element in angle brackets (`<id>`).
- **Positive phrasing:** Distilled `flux-3-image-klein` has no CFG or negative prompt — express all constraints positively.

### `FLUX.2-klein-9b-kv`, `FLUX.1` (`dev`/`schnell`/`Kontext`) & `FLUX.2-dev`

- Write **1–3 crisp sentences** of descriptive prose:
  1. **Shot & subject:** framing, identity, pose, expression, clothing/materials.
  2. **Action & setting:** activity and environment/background.
  3. **Lighting & optics:** light direction/quality (*"warm tungsten key light, cool slate rim light"*) and lens/medium (*"85mm lens, shallow depth of field"* or *"matte gouache illustration"*).
- **Multi-ref (`FLUX.2-klein`):** Name each reference by visual content (*"The person from the first reference wearing the navy blazer from the second reference..."*).
- **`FLUX.1-Kontext-dev` editing:** Name the exact change and explicitly preserve identity, pose, camera framing, and lighting (*"Change the wool coat to a matte olive canvas parka while keeping the person's face, pose, lighting, and snowy street background identical."*).

### `Z-Image / Z-Image-Turbo`, `Qwen-Image / 2.1`, `SD 3.5` & `HiDream-I1`

- Write **vivid, literal natural prose** (2–4 sentences): front-load the main subject and composition, specify textures, color palette, lighting direction, and camera/art medium, and wrap any signage text in double quotes.
- When `negative_prompt` is enabled (`Z-Image` base, `Qwen-Image-2512`, `SD 3.5`, `HiDream-I1-Full`), keep the negative prompt focused on concrete visual flaws (`blurry, deformed hands, extra limbs, oversaturated, plastic skin, watermark, cropped text`).

### `SDXL` & `SD 1.5` (CLIP Token-Budget Rule)

- CLIP encoders weight the first ~60–75 tokens most heavily. **Front-load** subject, action, medium/style, and framing in clear comma-separated descriptive phrases or 1–2 tight sentences (~35–65 words).
- Pair with a **focused, concrete negative prompt** (`lowres, blurry, bad anatomy, extra fingers, distorted face, watermark, jpeg artifacts`) rather than an overlong wall of tags.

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
