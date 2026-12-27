# Cross-Model Video Prompting Guide (MiniMax-H3, LTX-2 / LTX-Video, HunyuanVideo & CogVideoX)

Compact prompting reference for local LLMs ([local-llm.md](local-llm.md)) expanding prompts for video models beyond Wan 2.2 (for Wan 2.2, see [wan22-prompting.md](wan22-prompting.md)).

## 1. Quick Model Routing

| Model Family | Prompt Style | Synchronized Audio Cues | Negative Prompt | Key Rule |
| --- | --- | --- | --- | --- |
| **MiniMax-H3 (`t2va`/`i2va`/`fl2va`/`l2va`/`ref2va`)** | Structured audiovisual prompt ([minimax-h3-prompting.md](minimax-h3-prompting.md)): 3-section base (`integrated_multimodal_description` / `overall_soundscape` / `non_diegetic_music`) or 6-section `Ref2VA` with `<Subject N>`/`<Picture N>`/`<Video N>`/`<Audio N>` & `<d>[Language] ...</d>` | **Yes** — native 32 kHz stereo Foley, ambience, non-diegetic score & multilingual speech | Not used (guidance-distilled) | Match mode alignment header, shot timestamps (`At MM:SS.mmm`), camera motion (type + amplitude + speed), and sound-layer separation |
| **LTX-2 / 2.3 / 2.5** | Continuous single-paragraph cinematographer description (present tense) | **Yes** — describe ambient sound, foley, dialogue, or music naturally | Supported (`blurry, shaky, distorted, low quality`) | Chronological action flow; describe camera movement explicitly |
| **LTX-Video (2B)** | Concise single-paragraph visual description (present tense) | No (video only) | Supported | Keep motion simple & physically grounded for 2B capacity |
| **HunyuanVideo-1.5 / v1** | Structured cinematic prose: subject → motion → setting → lighting → camera | No | Supported (1.5) | Rich physical texture & light interaction; avoid choppy jump cuts |
| **CogVideoX / 1.5** | Detailed narrative paragraph (50–120 words) with clear subject & camera | No | Supported (CFG ~6.0) | Strongest with coherent single-shot actions and explicit pacing |

## 2. Model-Specific Rules

### MiniMax-H3 (`MiniMaxAI/MiniMax-H3` — `t2va`, `i2va`, `fl2va`, `l2va`, `ref2va`)

Full schema & examples: [minimax-h3-prompting.md](minimax-h3-prompting.md).

- **Base modes (`t2va` / `i2va` / `fl2va` / `l2va`):** Emit the exact keyframe alignment line (omitted for `t2va`, referencing `0.00` and/or `S.SS` seconds), followed by `integrated_multimodal_description:` (`[Shot 1]` style + composition, later cuts `[Shot N] At MM:SS.mmm`), `overall_soundscape:` (1–4 sentences of ambient/Foley/non-verbal sound), and `non_diegetic_music:` (1–3 sentences of instrumentation/tempo/dynamics, or `N/A`).
- **Full-reference mode (`ref2va`):** Emit `subject_definitions:`, `summary:` (`[task type + ...]`), `retention_analysis:` (`fully_preserved` / `partially_preserved` / `attribute_transfer` / `weak_reference` for visuals; `fully_copy` / `partially_copy` / `reference` / `weak_reference` for audio), `detailed_description:`, `overall_soundscape:`, and `non_diegetic_music:`.
- **Camera, speech & layers:** Write camera motion inline (type + optional amplitude/speed), wrap verbatim speech in `(S1) ... <d>[Language] ...</d>` (voiceover adds `while his/her lips remain completely closed`), keep dialogue/diegetic music inside the shot description (never duplicated in `overall_soundscape` or `non_diegetic_music`), and never output a negative prompt.

### LTX-2 / LTX-2.3 / LTX-2.5 (`LTX2Pipeline` / `LTX2ImageToVideoPipeline`)

- Write **one flowing paragraph in present tense** covering:
  1. **Shot & camera:** framing (*"Medium tracking shot"* / *"Locked-off static wide shot"*) and exact camera motion.
  2. **Subject & chronological action:** describe motion continuously from start to finish (*"leans forward, lifts the ceramic mug, steam curls upward"*).
  3. **Setting & lighting:** concrete textures, atmosphere, light sources.
  4. **Audio layer (LTX-2.x only):** weave in realistic diegetic sound (*"soft rain pattering against glass, distant thunder, quiet crackle of a fireplace"* or brief quoted speech if requested). Skip audio cues for `LTX-Video` 2B.
- For **I2V**: focus on *what moves next* from the starting image rather than re-inventing the static appearance.

### HunyuanVideo-1.5 & HunyuanVideo

- Follow a clear 4-part cinematic description: **Subject + Clothing/Appearance → Natural Motion & Physics → Environment & Atmospheric Depth → Camera Angle, Lens & Lighting**.
- Specify physical motion speed (*"slowly turns"*, *"gentle breeze rustles leaves"*) rather than vague adjectives (*"epic"*, *"cinematic 8k"*).
- For **I2V**: anchor strictly to the input image's subject and lighting, specifying only the natural continuation motion and camera behavior.

### CogVideoX / CogVideoX1.5

- CogVideoX responds best to **detailed, self-contained single-shot descriptions (40–100 words)**.
- Clearly specify: who/what is in frame, the exact action trajectory across the clip, background details, lighting, and camera movement (*"the camera pans slowly to the right"* or *"static tripod shot"*).
- Avoid multi-scene cuts or rapid unmotivated motion that exceeds 49–81 frames.

## 3. Universal Video Anti-Patterns

- Never use tag-soup (`8k, masterpiece, best quality, unreal engine, trending`).
- Never contradict a user's static/locked-off camera request with dolly/orbit motion.
- Keep **negative prompts** focused on concrete temporal artifacts (`warping, flickering, morphing limbs, jittery camera, blurry, distorted faces, text watermark`).
