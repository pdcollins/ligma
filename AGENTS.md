# AGENTS.md — ligma

Local Image Generation and Media Application. Native Rust GPU-rendered UI built with Rune (`github.com/anomalyco/rune`) orchestrating PyTorch/diffusers (`FLUX.2-klein`, `Ideogram-4.6`, `Qwen-Image-Edit`, `Wan 2.2`), local LLM prompt expansion (`llama-server`), `.ligma-bundle` archives, and LAN client/server offloading.

## Start here (short-context LLMs)

Do not load everything at once. Read only the compact reference files you need in [`docs/context/`](docs/context/README.md):

**Core UI, Rust & Worker:**
- [`docs/context/rune.md`](docs/context/rune.md) — Rune model, layout traps, centering table, headless CLI.
- [`docs/context/rune-api.md`](docs/context/rune-api.md) — Exact verified `El`/`AppSpec`/`tok`/`Runtime` signatures.
- [`docs/context/rust.md`](docs/context/rust.md) — Rust 2024 rules and cross-platform hygiene.
- [`docs/context/python-worker.md`](docs/context/python-worker.md) — Planned Python venv & JSONL stdio IPC.
- [`docs/context/huggingface.md`](docs/context/huggingface.md) — Planned `huggingface_hub` auth (token + OAuth PKCE), `hf` CLI, and `rune::credentials`.
- [`docs/context/local-llm.md`](docs/context/local-llm.md) — Planned `llama-server` / `llama-cli` task-by-task prompt expansion & alternatives.

**Model Inference (`diffusers` + PyTorch):**
- [`docs/context/flux2-klein.md`](docs/context/flux2-klein.md) — `FLUX.2-klein-9b-kv` (`Flux2KleinKVPipeline`), 4-step KV-cache, variants, offload.
- [`docs/context/ideogram-4.6.md`](docs/context/ideogram-4.6.md) — `Ideogram-4.6-dev` (`Ideogram46Pipeline`), `reference_images=[[...]]`, group offload / 4-bit BnB, TurboTime LoRA.
- [`docs/context/qwen-image-edit.md`](docs/context/qwen-image-edit.md) — `Qwen-Image-Edit-2511-GGUF` (`QwenImageEditPlusPipeline`), `true_cfg_scale`, GGUF loading.
- [`docs/context/wan22.md`](docs/context/wan22.md) — `Wan 2.2` TI2V-5B / I2V-A14B (`WanImageToVideoPipeline`, FP32 `AutoencoderKLWan`, `4n+1` frames).

**Prompt Engineering (for Local LLM Expansion & Agents):**
- [`docs/context/prompt-engineering.md`](docs/context/prompt-engineering.md) — Cross-model image prompting (`FLUX.2-klein` vs `Qwen-Image-Edit` vs `Ideogram 4.6`).
- [`docs/context/ideogram-4.6-json.md`](docs/context/ideogram-4.6-json.md) — Ideogram 4.6 T2I & edit JSON schemas (`bbox` 0–1000 grid), validator, NL→JSON system prompt.
- [`docs/context/wan22-prompting.md`](docs/context/wan22-prompting.md) — Wan 2.2 TI2V/I2V 4-layer prompt formula, negative prompts, multi-clip continuity.

Overview: [`docs/architecture.md`](docs/architecture.md). Dependencies & install guide: [`docs/dependencies.md`](docs/dependencies.md).

## Commands

```sh
cargo test                                         # unit tests (runs Rune Runtime headless)
cargo clippy --all-targets -- -D warnings          # lint
cargo run                                          # launch native window
cargo run -- --list-scenes                         # list snapshot scenes
cargo run -- --snap target/ligma.png               # render default scene headless
cargo run -- --snap target/video.png --scene video # render video scene headless
cargo run -- --tree target/tree.json --settle      # dump element + accessibility tree
```

Arch Linux runtime packages for windowed runs (loaded via `dlopen`): `sudo pacman -S libxkbcommon wayland`. Headless `--snap` requires no display server.

## Rules

- Keep `unsafe` forbidden (`#![forbid(unsafe_code)]`, `[lints.rust] unsafe_code = "forbid"`).
- Pin `rune` to a single immutable `rev` in `Cargo.toml` (currently `477074258972d2fed0321a2c11b7a625d91f47d7`). Do not add `[patch.crates-io]`.
- Keep changes minimal and cross-platform (macOS + Arch Linux). Gate OS-only code with `#[cfg(target_os = "...")]`.
- Never block the Rune UI thread with subprocess waits, model loads, HTTP, or file I/O. Use `App::on_ready`, `rune::task::serve`, `rune::task::spawn`, or `rune::Latest` plus `Waker`.
- Keep `poll` idle-quiet: return `true` only when visible state changed.
- Check Rune layout traps before editing UI (`flex-shrink: 0` by default; `center_y()` centers horizontally in `col()`; borders take 0 pt; text is single-line until `.wrap()`; scroll containers inside `col()` need bounded parent height + `.min_h(0.0)`).
- After any UI change, verify with `cargo test` and a headless snapshot/tree check (`--snap` + `--tree`) and inspect the rendered PNG.
- Never commit secrets, local paths, `.venv/`, model weights, or generated `outputs/` media.
- Whenever adding, removing, or bumping a crate, system package, Python package, env var, or model, update [`docs/dependencies.md`](docs/dependencies.md) in the same change.
- Keep `README.md` and `docs/media/` screenshots/GIFs up to date whenever adding major features, changing the UI layout, or adding new supported models:
  - Present the repo as a polished, public open-source project (badges, feature overview, crisp visual gallery, quick start, architecture, and contributing/license links).
  - Re-render affected headless scenes (`cargo run -- --snap docs/media/<scene>.png --scene <scene>`) and regenerate `docs/media/tour.gif` when flagship UI screens change, ensuring no personal usernames, local paths, or machine hostnames appear in screenshots.
- Keep `docs/context/*.md` terse and factual when updating library versions or APIs.
