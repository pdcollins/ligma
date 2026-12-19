# LLM Context Pack (`docs/context/`)

Distilled, low-token Markdown references for local models with short context windows (e.g., Qwen4).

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
| [huggingface.md](huggingface.md) | `huggingface_hub` auth (token + keychain), `hf` CLI, `snapshot_download`, `rune::credentials` | ~65 lines (~0.5k tok) |
| [local-llm.md](local-llm.md) | `llama-server` task-by-task prompt expansion & Vision I2T (`--mmproj`) | ~90 lines (~0.75k tok) |

### Model Inference (`diffusers` + PyTorch)

| File | Load when working on | Size |
| --- | --- | --- |
| [flux2-klein.md](flux2-klein.md) | `FLUX.2-klein-9b-kv` (`Flux2KleinKVPipeline`), 4-step KV-cache, variants, offload | ~130 lines (~1.1k tok) |
| [ideogram-4.6.md](ideogram-4.6.md) | `Ideogram-4.6-dev` (`Ideogram46Pipeline`), `reference_images=[[...]]`, leaf-level offload / 4-bit BnB, TurboTime LoRA | ~165 lines (~1.3k tok) |
| [qwen-image-edit.md](qwen-image-edit.md) | `Qwen-Image-Edit-2511-GGUF` (`QwenImageEditPlusPipeline`), `true_cfg_scale`, GGUF loading | ~120 lines (~1.0k tok) |
| [wan22.md](wan22.md) | `Wan 2.2` TI2V-5B / I2V-A14B (`WanImageToVideoPipeline`, FP32 `AutoencoderKLWan`, `4n+1` frames, `Wan2.1` starter) | ~75 lines (~0.7k tok) |

### Prompt Engineering (Local LLM Expansion & Agents)

| File | Load when working on | Size |
| --- | --- | --- |
| [prompt-engineering.md](prompt-engineering.md) | Cross-model image prompt routing (`FLUX.2-klein` vs `Qwen-Image-Edit` vs `Ideogram 4.6`) | ~70 lines (~1.1k tok) |
| [ideogram-4.6-json.md](ideogram-4.6-json.md) | Ideogram 4.6 T2I & edit JSON schemas (`bbox` 0–1000 grid), validator, NL→JSON system prompt | ~145 lines (~1.3k tok) |
| [wan22-prompting.md](wan22-prompting.md) | Wan 2.2 TI2V/I2V 4-layer formula, negative prompts (`CFG=1` warning), multi-clip continuity | ~75 lines (~1.6k tok) |

## Usage recipe (short context)

1. Load **only** the 1–2 files relevant to the edit + the target source file (e.g., `src/main.rs`).
2. Prefer `rune-api.md` before guessing any builder method name.
3. Verify Rune UI edits with `cargo test` and `cargo run -- --snap target/out.png` (and `--tree target/tree.json`).

## Pinned versions

- `rune`: `https://github.com/anomalyco/rune` @ `477074258972d2fed0321a2c11b7a625d91f47d7`
- Rust edition: `2024` (upstream tested on `1.99.1`; verified locally on `1.100.1`)
