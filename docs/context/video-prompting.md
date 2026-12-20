# Cross-Model Video Prompting Guide (MiniMax-H3, LTX-2 / LTX-Video, HunyuanVideo & CogVideoX)

Compact prompting reference for local LLMs ([local-llm.md](local-llm.md)) expanding prompts for video models beyond Wan 2.2 (for Wan 2.2, see [wan22-prompting.md](wan22-prompting.md)).

## 1. Quick Model Routing

| Model Family | Prompt Style | Synchronized Audio Cues | Negative Prompt | Key Rule |
| --- | --- | --- | --- | --- |
| **MiniMax-H3 (`t2va`/`fl2va`/`ref2va`)** | Rich single-paragraph audiovisual description (present tense, `<Picture i>`/`<Video k>`/`<Audio j>` refs when applicable) | **Yes** — native 32 kHz stereo Foley, ambience, music & multilingual speech | Not used (guidance-distilled) | Describe both continuous visual motion and synchronized audio/dialogue clearly |
| **LTX-2 / 2.3 / 2.5** | Continuous single-paragraph cinematographer description (present tense) | **Yes** — describe ambient sound, foley, dialogue, or music naturally | Supported (`blurry, shaky, distorted, low quality`) | Chronological action flow; describe camera movement explicitly |
| **LTX-Video (2B)** | Concise single-paragraph visual description (present tense) | No (video only) | Supported | Keep motion simple & physically grounded for 2B capacity |
| **HunyuanVideo-1.5 / v1** | Structured cinematic prose: subject → motion → setting → lighting → camera | No | Supported (1.5) | Rich physical texture & light interaction; avoid choppy jump cuts |
| **CogVideoX / 1.5** | Detailed narrative paragraph (50–120 words) with clear subject & camera | No | Supported (CFG ~6.0) | Strongest with coherent single-shot actions and explicit pacing |

## 2. Model-Specific Rules

### MiniMax-H3 (`MiniMaxAI/MiniMax-H3` — `t2va`, `fl2va`, `ref2va`)

- Write a vivid, cohesive single-paragraph description in present tense covering **camera framing & movement**, **subject & continuous physical motion** (5–15 seconds at 24 fps), **lighting & atmosphere**, and **native stereo audio cues** (diegetic Foley, environmental ambience, music, or quoted spoken dialogue).
- Because MiniMax-H3 is **guidance-distilled**, do **not** output a negative prompt.
- When omni-references are attached (`ref2va`), preserve reference tags (`<Picture 1>`, `<Video 1>`, `<Audio 1>`) in the order provided.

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
