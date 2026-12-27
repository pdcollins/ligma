# MiniMax-H3 Prompting Guide (`t2va`, `i2va`, `fl2va`, `l2va`, `ref2va`)

Distilled prompting specification for `MiniMaxAI/MiniMax-H3` (derived from `MiniMax-AI/MiniMax-H3` `skills/h3-prompt-writing`), tailored for `ligma`'s local LLM prompt expander ([guides.rs](../../src/prompt_expand/guides.rs)) and coding agents. For pipeline/hardware usage, see [minimax-h3.md](minimax-h3.md).

## 1. Mode Selection & Exact Alignment Headers

MiniMax-H3 is **guidance-distilled** (never emit a negative prompt) and renders **5–15 s** at **24 fps** (`17n+5` frames, `S.SS` formatted to two decimal places). Match the prompt structure to the attached inputs:

| Mode | `ligma` Inputs | Worker `workflow` | Required Opening Header (Line 1, followed by blank line) |
| --- | --- | --- | --- |
| **T2VA** | Text only | `t2va` | *(none — start directly with `integrated_multimodal_description:`)* |
| **I2VA** | `First Frame` only | `fl2va` | `For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.` |
| **FL2VA** | `First Frame` + `Last Frame` | `fl2va` | `How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot N) aligns with the S.SS-second mark of the target video.` |
| **L2VA** | `Last Frame` only | `fl2va` | `How the reference pictures align with the target video — <Picture 1> (from [Shot N]) aligns with the S.SS-second mark of the target video.` |
| **Ref2VA** | Any `Reference` / `Video Clip` / `Audio Ref` (or post-video audio) | `ref2va` | *(none — use the 6-section `Ref2VA` format below)* |

- **I2VA path:** `first-frame anchor -> action onset -> continuous development -> result/reaction` (preserve identity, wardrobe, props, and layout).
- **FL2VA path:** favor a **single shot** unless cuts are explicitly requested (`first-frame state -> observable intermediate changes -> progressively narrowing differences -> last-frame state` reached in `[Shot N]`).
- **L2VA path:** infer a plausible earlier opening, then converge smoothly onto `<Picture 1>` at `[Shot N]`.

## 2. Base Modes 3-Section Format (`T2VA` / `I2VA` / `FL2VA` / `L2VA`)

```text
integrated_multimodal_description: [Shot 1] Live-action, cinematic, ... [Shot 2] At 00:03.500, the camera cuts to ...

overall_soundscape: <1–4 English sentences of ambient sound, physical Foley, and non-verbal human sounds; N/A only if explicitly silent>

non_diegetic_music: <1–3 English sentences of audience-only score: instrumentation, tempo, rhythm, dynamics — NO abstract mood words; N/A if none>
```

## 3. Full-Reference 6-Section Format (`Ref2VA`)

Write sections in exact order: `subject_definitions:`, `summary:`, `retention_analysis:`, `detailed_description:`, `overall_soundscape:`, `non_diegetic_music:`.

- **Reference labels (keep consistent across every section):**
  - `<Subject N>` — reusable visible content abstracted from reference assets (people, animals, objects, scenes, clothing, style, or motion); cite source asset(s) inside its definition (do not add a separate `<Picture N>` line unless it is a concrete frame/storyboard anchor).
  - `<Picture N>` — standalone image used as a concrete first/key/last frame or storyboard anchor.
  - `<Video N>` — whole-video relationship (editing source, continuation start, or cut/camera/pacing structure).
  - `<Audio N>` — standalone audio asset or enabled video audio track (numbered independently from `<Video N>`). If bound to a speaker, reuse their global `(Sx)` ID (e.g. `<Audio 1> is the voice-timbre reference for <Subject 1> (S1).`).
- **`summary:`** starts with a square-bracketed task-type prefix combining only active roles with ` + `: `keyframe completion`, `reference generation`, `video editing`, `video continuation`, `audio reuse`, `audio reference`. For direct video edits, open after the prefix with `The target video is an edited version of <Video 1>.`.
- **`retention_analysis:`** one line per defined label (never write `(Sx)` here):
  - Visible (`<Subject N>`, `<Picture N>`, `<Video N>`): `fully_preserved`, `partially_preserved`, `attribute_transfer`, `weak_reference`.
  - Audio (`<Audio N>`): `fully_copy`, `partially_copy`, `reference`, `weak_reference`.
- **`detailed_description:`** opens with 1–2 English style sentences *before* `[Shot 1]`, then shot-by-shot visuals, actions, camera, sound, and dialogue inserting labels where they apply (typically ~350–500 words for complex multi-ref generation, or scaled cleanly to the scene).

## 4. Shared Timeline, Camera, Dialogue & Sound Rules

- **Shots & cuts:** `[Shot 1]` has **no timestamp** (in base modes, open `[Shot 1]` with style + initial composition: `Live-action, cinematic, ...`, `3D CG`, `2D-animated`, `claymation`, `watercolor`, `vintage film`). Later shots open with strictly increasing `[Shot N] At MM:SS.mmm, the camera cuts to ...` (within `S.SS`). Prefer camera movement over cuts for small angle/distance shifts.
- **Camera motion (written naturally inline, never tag-stacked):**
  - Types: `Zoom In/Out`, `Push In/Pull Out`, `Pan Left/Right`, `Truck Left/Right`, `Tilt Up/Down`, `Pedestal Up/Down`, `Arc Shot`, `Tracking Shot`, `Static Shot`, `Shake Slightly/Strongly`, `POV`, `Roll Clockwise/Counterclockwise`.
  - Modifiers (omit medium/normal): `with small amplitude` / `with large amplitude`, `at slow speed` / `at fast speed`.
- **Speakers, dialogue & voiceover:**
  - Assign global stable IDs `(S1)`, `(S2)` (or `(S1,S2)` for group speech) in vocal-event order; non-speaking subjects get no ID. In `Ref2VA`, write `<Subject N> (Sx)`.
  - Place speaker appearance, voice timbre/pitch/pace, action, and `(Sx)` *outside* `<d>`. Inside `<d>`, put ONLY `[Language]` + verbatim user words (preserve original language; never translate/paraphrase): `The baker (S1) says: <d>[English] First batch of the morning.</d>`.
  - Voiceover: use exact phrase `says in an off-screen voiceover: <d>[Language] ...</d> while his/her lips remain completely closed.`.
  - Speech crossing a cut: mark connecting points with `<scenetrans>` and state continuity (`continues seamlessly across the cut` / `carries over from the previous shot`). End-truncated speech: `<cutoff>`.
  - Reused BGM lyrics with no independent speaker use `<Audio N>` (do not invent `(Sx)`).
- **On-screen text:** verbatim in English double quotes (`"..."`), original language preserved.
- **Sound layer discipline:** dialogue, singing, and diegetic music belong in `integrated_multimodal_description` / `detailed_description` — never repeat them in `overall_soundscape` or `non_diegetic_music`. Write all sections in English; preserve original language only inside `<d>` and quoted on-screen text.
