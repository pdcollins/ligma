# LLM Context Pack (`docs/context/`)

Distilled, low-token Markdown references for coding agents and local models with short context windows (e.g., Qwen3).

## Files

### Playbooks & Touch-Point Checklists

| File | Load when working on | Size |
| --- | --- | --- |
| [adding-models.md](adding-models.md) | Adding support for one or more new image, video, or LLM models (full end-to-end touch points) | ~100 lines (~1.0k tok) |
| [repo-polish-checklist.md](repo-polish-checklist.md) | Keeping docs, CHANGELOG, KB, README, screenshots, `tour.gif`, and CI polished on any feature/UI change | ~75 lines (~0.7k tok) |

### Core UI, Rust & Worker

| File | Load when working on | Size |
| --- | --- | --- |
| [rune.md](rune.md) | Views, layout, motion, handlers, key routing, headless checks, Arch/macOS deps | ~120 lines (~0.9k tok) |
| [rune-api.md](rune-api.md) | Exact method names and signatures for `rune` rev `477074258972d2fed0321a2c11b7a625d91f47d7` | ~80 lines (~0.7k tok) |
| [rust.md](rust.md) | Rust 2024 idioms, ownership, layout, performance, concurrency rules | ~55 lines (~0.5k tok) |
| [python-worker.md](python-worker.md) | Python venv, PyTorch devices (MPS/CUDA/ROCm), JSONL IPC protocol | ~70 lines (~0.45k tok) |
| [apple-silicon-mlx.md](apple-silicon-mlx.md) | Native Apple Silicon MLX (`mflux`, `mlx-video`, `mlx-audio`, SeedVR2) & unified-memory `StagedUnload` | ~70 lines (~0.65k tok) |
| [huggingface.md](huggingface.md) | `huggingface_hub` auth (token + keychain), `hf` CLI, `snapshot_download`, `rune::credentials` | ~65 lines (~0.5k tok) |
| [local-llm.md](local-llm.md) | `llama-server` task-by-task prompt expansion & Vision I2T (`--mmproj`) | ~90 lines (~0.75k tok) |

### Model Inference (`diffusers` + PyTorch)

| File | Load when working on | Size |
| --- | --- | --- |
| [flux3-klein.md](flux3-klein.md) | `FLUX.3 Image Klein` (`Flux3DistilledModularPipeline` / `Flux3ModularPipeline` & `mflux`, 16/50 steps, 10-ref editing, `bbox` layout) | ~65 lines (~0.75k tok) |
| [flux2-klein.md](flux2-klein.md) | `FLUX.2-klein-9b-kv` (`Flux2KleinKVPipeline`), 4-step KV-cache, variants, offload | ~130 lines (~1.1k tok) |
| [flux1-and-flux2.md](flux1-and-flux2.md) | `FLUX.1-dev` / `schnell` / `Kontext-dev` (`FluxPipeline` / `FluxKontextPipeline`) & `FLUX.2-dev` (`Flux2Pipeline`) | ~60 lines (~0.6k tok) |
| [ideogram-4.6.md](ideogram-4.6.md) | `Ideogram-4.6-dev` (`Ideogram46Pipeline`), `reference_images=[[...]]`, leaf-level offload / 4-bit BnB, TurboTime LoRA | ~165 lines (~1.3k tok) |
| [qwen-image-edit.md](qwen-image-edit.md) | `Qwen-Image-Edit-2511-GGUF` (`QwenImageEditPlusPipeline`), `true_cfg_scale`, GGUF loading | ~120 lines (~1.0k tok) |
| [qwen-image.md](qwen-image.md) | `Qwen-Image-2.1` (`QwenImage21Pipeline`) & `Qwen-Image` / `2512` (`QwenImagePipeline`, GGUF, `true_cfg_scale`) | ~60 lines (~0.6k tok) |
| [stable-diffusion.md](stable-diffusion.md) | `SDXL`, `SD 3.5` (`Large` / `Turbo` / `Medium`), and `SD 1.5` (`StableDiffusion*Pipeline`, schedulers, LoRA, I2I) | ~65 lines (~0.7k tok) |
| [z-image-and-hidream.md](z-image-and-hidream.md) | `Z-Image` / `Z-Image-Turbo` (`ZImagePipeline`) & `HiDream-I1` (`HiDreamImagePipeline`, Full/Dev/Fast) | ~60 lines (~0.6k tok) |
| [wan22.md](wan22.md) | `Wan 2.2` TI2V-5B / I2V-A14B (`WanImageToVideoPipeline`, FP32 `AutoencoderKLWan`, `4n+1` frames, `Wan2.1` starter) | ~75 lines (~0.7k tok) |
| [minimax-h3.md](minimax-h3.md) | `MiniMaxAI/MiniMax-H3` (`ModularPipeline`, `t2va`/`fl2va`/`ref2va`, `17n+5` frames @ 24 fps, 32 kHz stereo audio, `ComponentsManager` offload) | ~75 lines (~0.75k tok) |
| [ltx-video.md](ltx-video.md) | `LTX-2` / `2.3` / `2.5` (`LTX2Pipeline` synchronized audio-video) & `LTX-Video` (`LTXPipeline`, `8n+1` frames, 32 px grid) | ~65 lines (~0.65k tok) |
| [hunyuan-and-cogvideo.md](hunyuan-and-cogvideo.md) | `HunyuanVideo-1.5` / `v1` (`HunyuanVideo15Pipeline`) & `CogVideoX` / `1.5` (`CogVideoXPipeline`, `4n+1` frames) | ~60 lines (~0.6k tok) |
| [audio-models.md](audio-models.md) | Audio generation adapters (`StableAudio`, `AudioLDM2`/`MusicLDM`, `MusicGen`, `MMAudio`, `HunyuanVideo-Foley`, `TangoFlux`, `Bark`) & FFmpeg video+audio muxing | ~60 lines (~0.7k tok) |
| [video-post-processing.md](video-post-processing.md) | Standalone `video_post_process` pipeline (`spandrel` SR, SeedVR2/FlashVSR diffusion VSR, RIFE v4.x, CodeFormer/GFPGAN + YuNet, deflicker/stabilize, FFmpeg look/grain/encoding) | ~55 lines (~0.65k tok) |

### Prompt Engineering (Local LLM Expansion & Agents)

| File | Load when working on | Size |
| --- | --- | --- |
| [prompt-engineering.md](prompt-engineering.md) | Cross-model image prompt routing (FLUX.2/1/Kontext, Ideogram 4.6, Qwen-Image/Edit, Z-Image, SDXL/3.5/1.5, HiDream-I1) | ~90 lines (~1.4k tok) |
| [ideogram-4.6-json.md](ideogram-4.6-json.md) | Ideogram 4.6 T2I & edit JSON schemas (`bbox` 0–1000 grid), validator, NL→JSON system prompt | ~145 lines (~1.3k tok) |
| [wan22-prompting.md](wan22-prompting.md) | Wan 2.2 TI2V/I2V 4-layer formula, negative prompts (`CFG=1` warning), multi-clip continuity | ~75 lines (~1.6k tok) |
| [minimax-h3-prompting.md](minimax-h3-prompting.md) | MiniMax-H3 structured prompt schemas (`t2va`/`i2va`/`fl2va`/`l2va`/`ref2va`), alignment headers, camera/dialogue `<d>` tags, soundscape & non-diegetic music | ~70 lines (~1.3k tok) |
| [video-prompting.md](video-prompting.md) | Cross-model video prompting for MiniMax-H3, LTX-2.x (with audio cues), LTX-Video, HunyuanVideo-1.5, and CogVideoX | ~60 lines (~0.65k tok) |
| [audio-prompting.md](audio-prompting.md) | Cross-model audio prompting (Foley, ambience, music, speech) & video-aligned audio expansion | ~45 lines (~0.6k tok) |

## Usage recipe (short context)

1. Load **only** the 1–2 files relevant to the edit + the target source file (e.g., `src/main.rs`).
2. Prefer `rune-api.md` before guessing any builder method name.
3. Verify Rune UI edits with `cargo test` and `cargo run -- --snap target/out.png` (and `--tree target/tree.json`).

## Pinned versions

- `rune`: `https://github.com/anomalyco/rune` @ `477074258972d2fed0321a2c11b7a625d91f47d7`
- Rust edition: `2024` (upstream tested on `1.99.1`; verified locally on `1.100.1`)
