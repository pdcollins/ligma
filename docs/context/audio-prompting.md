# Cross-Model Audio Prompting Guide (Foley, Ambience, Music & Speech)

Compact prompting reference for local LLMs ([local-llm.md](local-llm.md)) expanding audio prompts attached to `VideoGenerate` work items in `ligma`.

## 1. Quick Model Routing

| Adapter | Best For | Prompt Style | Negative Prompt | Key Rule |
| --- | --- | --- | --- | --- |
| **MiniMax-H3 (`ref2va` Audio)** | 32 kHz stereo video-synced Foley, ambience, score & multilingual dialogue | Structured `Ref2VA` prompt ([minimax-h3-prompting.md](minimax-h3-prompting.md)) anchoring `<Video 1>` (`fully_preserved`), `<Audio N>` markers (`fully_copy`/`partially_copy`/`reference`), `<d>[Language] ...</d>`, `overall_soundscape`, and `non_diegetic_music` | Not used (guidance-distilled) | Keep dialogue/diegetic music in `detailed_description`, ambience/Foley in `overall_soundscape`, and audience-only score (instrumentation/tempo/dynamics or `N/A`) in `non_diegetic_music` |
| **LTX-2.x (Audio Track)** | 24 kHz stereo ambience, Foley & brief dialogue | Single-sentence scene + acoustic description | Supported (`distortion, noise, harsh`) | Focus on realistic diegetic sound sources matching the scene |
| **MMAudio / HunyuanVideo-Foley** | Frame-synced Video-to-Audio Foley | Concise acoustic description of on-screen physical actions + room tone | Supported (`speech, music, distortion, muffled, noise`) | Describe audible physical sources & surfaces matching the video motion; avoid visual-only adjectives |
| **Stable Audio Open (`1.0` / `small`)** | 44.1 kHz stereo SFX, ambience, loops & instrumentals | Rich acoustic/musical tags + prose: source, texture, acoustic space, tempo/BPM/key if music | Supported (`low quality, distortion, clipping, muffled, vocals`) | Be explicit about acoustic environment (*"close-mic wooden floor"*, *"wide stereo hall"*) and stereo space |
| **AudioLDM 2 / AudioLDM / MusicLDM** | General SFX, ambience, music | Clear 1–2 sentence literal description of sound events & acoustic setting | Supported (`low quality, average quality, noise, static, speech`) | Name concrete sound emitters + environment; avoid abstract emotions or camera terms |
| **MusicGen / MusicGen-Melody** | Instrumental scores & cues | Genre + instrumentation + tempo/BPM + mood/energy + production texture | Not used | Lead with genre & lead instruments (*"warm acoustic guitar fingerpicking, soft cello pad, 84 BPM, intimate film score"*) |
| **TangoFlux** | Fast stereo SFX & soundscapes | Direct event-driven sound description with temporal flow | Not used | State foreground actions and background bed clearly in plain English |
| **Suno Bark** | Expressive speech, narration & vocal cues | Exact spoken script + optional inline cues (`[laughs]`, `[sighs]`, `[clears throat]`, `...`, `♪`) | Not used | Write speakable dialogue/narration directly — never write metadata instructions like "say in a calm voice" |
| **MLX Audio** (`Kokoro`, `Qwen3-TTS`, `Dia`, `Chatterbox`, `F5-TTS`) | Fast native Apple Silicon speech, narration & voice cloning | Clean, natural punctuated spoken dialogue/narration sized to target duration | Not used | Write speakable text directly without outer quotes or stage directions; select a voice preset or attach an Audio Ref for voice cloning |

## 2. Video-Aligned Audio Rules

When parent video visual context is provided:
- Translate **visual events into audible sound sources** (e.g. visual *"crackling fireplace, orange cat sleeping on rug"* → audio *"soft crackling hearth fire, gentle popping wood embers, faint warm room tone, quiet rhythmic breathing"*).
- Strip purely visual terms (*"50mm lens"*, *"shallow depth of field"*, *"4k photorealistic"*, *"locked-off static camera"*) — audio models cannot render camera optics.
- Layer sound naturally into **Foreground action** (Foley/events) + **Background ambience** (room tone, weather, environment) + **Acoustic character** (close-miked, dry, reverberant, warm, crisp).

## 3. Audio Negative Prompts (When Enabled)

Focus negative prompts on concrete acoustic artifacts:
- For **Foley / SFX / Ambience**: `low quality, muffled, distortion, clipping, static hiss, background music, human speech, harsh reverb`
- For **Instrumental Music**: `low quality, distorted, muddy mix, off-key, clipping, vocals, spoken voice, static`

## 4. Universal Audio Anti-Patterns

- Never include visual photography jargon (`8k`, `bokeh`, `cinematic lighting`, `photorealistic`).
- Never contradict user intent (e.g., do not add music if the user asked for realistic natural Foley, and do not add vocals if they asked for instrumental score).
- Keep prompts concise (15–50 words for SFX/Foley/MusicGen; exact spoken lines for Bark).
