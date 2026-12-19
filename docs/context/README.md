# LLM Context Pack (`docs/context/`)

Distilled, low-token Markdown references for local models with short context windows (e.g., Qwen4).

## Files

| File | Load when working on | Size |
| --- | --- | --- |
| [rune.md](rune.md) | Views, layout, motion, handlers, key routing, headless checks, Arch/macOS deps | ~120 lines (~0.9k tok) |
| [rune-api.md](rune-api.md) | Exact method names and signatures for `rune` rev `477074258972d2fed0321a2c11b7a625d91f47d7` | ~80 lines (~0.7k tok) |
| [rust.md](rust.md) | Rust 2024 idioms, ownership, layout, performance, concurrency rules | ~55 lines (~0.5k tok) |
| [python-worker.md](python-worker.md) | Future Python venv, PyTorch devices (MPS/CUDA/ROCm), JSONL IPC protocol | ~70 lines (~0.45k tok) |
| [flux-wan.md](flux-wan.md) | Future `FluxPipeline`, `WanPipeline`, offload flags, prompt expansion hook | ~75 lines (~0.4k tok) |
| [huggingface.md](huggingface.md) | Future `huggingface_hub` auth (token + OAuth PKCE), `hf` CLI, `snapshot_download`, `rune::credentials` | ~65 lines (~0.5k tok) |
| [local-llm.md](local-llm.md) | Future `llama-server` / `llama-cli` task-by-task prompt expansion & alternatives | ~85 lines (~0.75k tok) |

## Usage recipe (short context)

1. Load **only** the 1–2 files relevant to the edit + the target source file (e.g., `src/main.rs`).
2. Prefer `rune-api.md` before guessing any builder method name.
3. Verify Rune UI edits with `cargo test` and `cargo run -- --snap target/out.png` (and `--tree target/tree.json`).

## Pinned versions

- `rune`: `https://github.com/anomalyco/rune` @ `477074258972d2fed0321a2c11b7a625d91f47d7`
- Rust edition: `2024` (upstream tested on `1.99.1`; verified locally on `1.100.1`)
