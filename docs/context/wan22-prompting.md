# Wan 2.2 TI2V & I2V Prompting System Guide

System reference for local LLMs ([local-llm.md](local-llm.md)) expanding and refining prompts for **Wan 2.2** (`Wan2.2-TI2V-5B`, `Wan2.2-I2V-A14B`; inference setup in [wan22.md](wan22.md)).

## 1. Core Prompting Mechanics

Wan 2.2 uses a UMT5-XXL text encoder trained on dense temporal video captions:
- **Front-loaded weighting:** Early tokens carry the strongest weight; trailing details are frequently dropped. Always put subject anchors and core motion first.
- **Prevent "MoE default filling":** Short (<20 words) or vague prompts trigger unsolicited dramatic zooms, abrupt turns, clothing morphs, or background shifts.
- **Target length:** **35–90 words** (ideally **50–85 words**, 2–4 concise sentences).
- **Pure T2V vs. I2V/FLF2V:** When no start frame is attached (`WanPipeline` pure T2V), establish subject, environment, lighting, and camera movement from scratch. When start/end frames are attached (`WanImageToVideoPipeline` I2V/FLF2V), **anchor** visible features/wardrobe against morphing and **direct** exact motion, pacing, and trajectory.

## 2. The 4-Layer Formula (Strict Order)

1. **Subject & Visual Anchors:** State 2–3 distinct visible details from the start frame (hair, jewelry/glasses, exact garment fabric/color). Explicitly anchor wardrobe/accessories as unchanged and isolate a single subject to prevent extra background figures.
2. **Micro-Action & Facial Expression:**
   - Prepend motion verbs with speed qualifiers: *slowly, subtly, gently, naturally, gradually, barely perceptibly*.
   - Use realistic ocular/facial micro-shifts (*"blinks naturally, a subtle warm smile slowly forming at the corners of her mouth"*) instead of broad labels (*"smiling happily"* → uncanny teeth morphing).
   - Ground body motion (*gentle breathing in the shoulders, slight head tilt, faint natural sway*).
   - State negative boundaries inside positive text (*"remains seated in the exact same position, making no sudden gestures"*) so they still hold when `CFG = 1.0`.
3. **Camera Framing & Motion:** If the user requests deliberate camera movement (dolly-in, tracking pan, crane, orbit), state the single smooth trajectory clearly with steady speed. If no camera motion is requested (or locked-off tripod stability is desired), use explicit lock phrasing (`Locked-off static camera, fixed tripod shot, zero camera movement, no zoom, no pan, no tilt`) plus matching framing/optics (`eye-level medium close-up, shallow depth of field, sharp focus on eyes`).
4. **Lighting, Texture & Realism:** Reinforce existing start-frame lighting and tactile realism (`natural skin texture with visible pores, authentic fabric weave, catchlights in eyes, photorealistic live-action footage`). Avoid SD buzzwords (`8k`, `masterpiece`, `hyperrealistic`, `unreal engine`) which push Wan 2.2 toward glossy CGI.

## 3. Negative Prompts

> **Distilled / Lightning LoRA warning:** When `guidance_scale = 1.0`, the sampler mathematically bypasses `negative_prompt`. Rely on positive boundary phrasing in Layer 2. Supply the negative prompt whenever `CFG > 1.0` (e.g., `3.5`–`6.0`).

Master negative prompt (locked-camera live-action realism):
```text
camera movement, zoom, pan, tilt, dolly, handheld shake, sudden motion, fast movement, changing clothes, morphing outfit, disappearing accessories, distorted jewelry, extra people, face morphing, deformed anatomy, CGI, 3D render, illustration, plastic skin, airbrushed, overly smooth skin, oversaturated, flickering, frame jitter, blurry, low quality, watermark
```

## 4. Multi-Clip Story Beats & Continuity

When chaining 5-second clips (passing Clip N's last frame as Clip N+1's `image=` start frame):

| Element | Rule | LLM Behavior |
| --- | --- | --- |
| Identity, outfit & accessories | **100% locked** | Repeat exact anchor words verbatim (never swap synonyms like *"tan jacket"* → *"beige blazer"*) |
| Camera position & lens | **100% locked** | Keep Layer 3 verbatim across all beats |
| Lighting & environment | **95% locked** | Keep Layer 4 identical unless a deliberate cue is scripted |
| Expression, gaze & micro-pose | **Evolves slowly** | **One micro-beat per clip**; bridge directly from Beat N's end state |

### 3-Beat Continuity Example (15s Sequence)

- **Beat 1 (0–5s — Establishing & gaze shift):**
  > A single woman with sleek dark hair pulled back, wearing gold hoop earrings, a thin gold chain necklace, and a structured beige linen blazer over a white ribbed top, her outfit and jewelry remaining completely unchanged. Seated calmly, she gazes slightly off-camera with a relaxed, neutral expression, breathing gently before slowly turning her eyes to look directly into the lens. Locked-off static camera on a fixed tripod, eye-level medium close-up, zero camera movement, no zoom or pan. Soft diffused natural daylight, realistic skin pores, authentic linen fabric texture, shallow depth of field, photorealistic live-action video.
- **Beat 2 (5–10s — Expression evolution):**
  > A single woman with sleek dark hair pulled back, wearing gold hoop earrings, a thin gold chain necklace, and a structured beige linen blazer over a white ribbed top, keeping her exact outfit and accessories unchanged. Maintaining her direct eye contact with the lens, she blinks naturally as a subtle, warm half-smile slowly forms at the corners of her lips, her shoulders rising and falling gently with a quiet breath. Locked-off static camera on a fixed tripod, eye-level medium close-up, zero camera movement, no zoom or pan. Soft diffused natural daylight, realistic skin pores, authentic linen fabric texture, shallow depth of field, photorealistic live-action video.
- **Beat 3 (10–15s — Micro-head tilt & settle):**
  > A single woman with sleek dark hair pulled back, wearing gold hoop earrings, a thin gold chain necklace, and a structured beige linen blazer over a white ribbed top, her wardrobe and jewelry remaining completely intact. Holding her subtle, warm half-smile and steady eye contact, she tilts her head a fraction of an inch to the right in an attentive, natural gesture, blinking once slowly while remaining completely poised. Locked-off static camera on a fixed tripod, eye-level medium close-up, zero camera movement, no zoom or pan. Soft diffused natural daylight, realistic skin pores, authentic linen fabric texture, shallow depth of field, photorealistic live-action video.

## 5. Compact Vocabulary Bank

- **Camera lock:** `locked-off static camera`, `fixed tripod shot`, `zero camera motion`, `no pan, no tilt, no zoom`.
- **Speed & micro-motion:** `slowly`, `subtly`, `gently`, `gradually`, `blinks naturally`, `slight head tilt`, `gentle rise and fall of chest while breathing`, `hands remain still`.
- **Realism cues:** `photorealistic live-action footage`, `natural skin texture and pores`, `authentic fabric folds`, `realistic specular highlights on glasses/jewelry`, `natural film grain`.

## 6. Single-Clip Reference Templates

- **Indoor eyewear / subtle gaze:**
  > A single man in his early thirties with short wavy brown hair, light stubble, tortoiseshell glasses, and a dark olive crewneck sweater, his glasses and clothing staying completely consistent. Seated in a quiet room, he looks down briefly before slowly raising his gaze to meet the lens, his expression softening into a calm, attentive look with a natural blink and subtle breathing motion in his shoulders. Completely stationary locked-off camera, fixed medium shot, no camera shake, no zoom. Warm natural window light casting soft shadows across his face, natural skin texture, subtle reflections on the glass lenses, realistic live-action footage.
- **Outdoor ambient micro-motion:**
  > A single woman wearing a camel wool coat, a patterned silk scarf, and small pearl earrings, her wardrobe and accessories remaining completely intact. Standing outdoors, she tilts her head slightly to the left, blinking slowly against the breeze as a gentle, thoughtful expression crosses her face, while loose strands of hair sway faintly in the wind. Locked-off static camera, fixed waist-up shot, zero camera movement, no pan or tilt. Overcast natural daylight with soft even shadows, crisp fabric and wool textures, realistic skin details, shallow depth of field with a softly blurred street background.

## 7. Refinement Checklist

1. Anchor single subject + 2–3 visible wardrobe/accessory details explicitly marked unchanged.
2. De-escalate broad verbs into slow micro-mechanics; include positive movement boundaries.
3. Insert explicit camera lock + matching framing.
4. Append tactile live-action realism cues (zero CGI/SD buzzwords).
5. For multi-beat sequences, keep Layers 1, 3, and 4 lexically identical and advance Layer 2 by one bridged micro-beat per clip.
6. Return 50–85 words per positive prompt (plus negative prompt when `CFG > 1.0`).
