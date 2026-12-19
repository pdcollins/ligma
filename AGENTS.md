# AGENTS.md — ligma

Local Image Generation and Media Application. Native Rust GPU-rendered UI built with Rune (`github.com/anomalyco/rune`) orchestrating PyTorch/diffusers (`FLUX.2-klein`, `Ideogram-4.6`, `Qwen-Image-Edit`, `Wan 2.2`), local Vision I2T & LLM prompt expansion (`llama-server`), `.ligma-bundle` archives, and LAN client/server offloading.

## Start here (short-context LLMs)

Do not load everything at once. Read only the compact reference files you need in [`docs/context/`](docs/context/README.md):

**Playbooks & Touch-Point Checklists (read first for these tasks):**
- **Adding new model(s) (`X`, `Y`, `Z`):** [`docs/context/adding-models.md`](docs/context/adding-models.md) — exact end-to-end touch points (distilled context docs, Rust `ModelAdapter`/presets/preflight/HF cache, `prompt_expand.rs`, Python worker adapter, UI/KB, README/deps/changelog).
- **Adding features, changing UI, or polishing the repo:** [`docs/context/repo-polish-checklist.md`](docs/context/repo-polish-checklist.md) — touch-point matrix, headless screenshot & `tour.gif` refresh recipe, privacy hygiene, and verification commands.

**Core UI, Rust & Worker:**
- [`docs/context/rune.md`](docs/context/rune.md) — Rune model, layout traps, centering table, headless CLI.
- [`docs/context/rune-api.md`](docs/context/rune-api.md) — Exact verified `El`/`AppSpec`/`tok`/`Runtime` signatures.
- [`docs/context/rust.md`](docs/context/rust.md) — Rust 2024 rules and cross-platform hygiene.
- [`docs/context/python-worker.md`](docs/context/python-worker.md) — Python venv, PyTorch devices (MPS/CUDA/ROCm), and JSONL stdio IPC.
- [`docs/context/huggingface.md`](docs/context/huggingface.md) — `huggingface_hub` auth, `hf` CLI, cache scanning, and `rune::credentials`.
- [`docs/context/local-llm.md`](docs/context/local-llm.md) — `llama-server` task-by-task prompt expansion & Vision I2T (`--mmproj`).

**Model Inference (`diffusers` + PyTorch):**
- [`docs/context/flux2-klein.md`](docs/context/flux2-klein.md) — `FLUX.2-klein-9b-kv` (`Flux2KleinKVPipeline`), 4-step KV-cache, variants, offload.
- [`docs/context/ideogram-4.6.md`](docs/context/ideogram-4.6.md) — `Ideogram-4.6-dev` (`Ideogram46Pipeline`), `reference_images=[[...]]`, group offload / 4-bit BnB, TurboTime LoRA.
- [`docs/context/qwen-image-edit.md`](docs/context/qwen-image-edit.md) — `Qwen-Image-Edit-2511-GGUF` (`QwenImageEditPlusPipeline`), `true_cfg_scale`, GGUF loading.
- [`docs/context/wan22.md`](docs/context/wan22.md) — `Wan 2.2` TI2V-5B / I2V-A14B (`WanImageToVideoPipeline`, FP32 `AutoencoderKLWan`, `4n+1` frames).

**Prompt Engineering (for Local LLM Expansion & Agents):**
- [`docs/context/prompt-engineering.md`](docs/context/prompt-engineering.md) — Cross-model image prompting (`FLUX.2-klein` vs `Qwen-Image-Edit` vs `Ideogram 4.6`).
- [`docs/context/ideogram-4.6-json.md`](docs/context/ideogram-4.6-json.md) — Ideogram 4.6 T2I & edit JSON schemas (`bbox` 0–1000 grid), validator, NL→JSON system prompt.
- [`docs/context/wan22-prompting.md`](docs/context/wan22-prompting.md) — Wan 2.2 TI2V/I2V 4-layer prompt formula, negative prompts, multi-clip continuity.

Overview: [`docs/architecture.md`](docs/architecture.md). Dependencies & install guide: [`docs/dependencies.md`](docs/dependencies.md). Changelog: [`CHANGELOG.md`](CHANGELOG.md).

## Commands

```sh
cargo fmt --check                                     # formatting
cargo clippy --all-targets -- -D warnings             # lint
cargo test                                            # unit tests (runs Rune Runtime headless)
cargo run                                             # launch native window
cargo run -- --list-scenes                            # list snapshot scenes
cargo run -- --snap target/ligma.png                  # render default scene headless
cargo run -- --snap target/tuning.png --scene tuning  # render named scene headless
cargo run -- --tree target/tree.json --settle         # dump element + accessibility tree
python3 -m compileall -q worker                       # Python worker syntax check
python3 -m unittest discover -s worker/tests -v       # Python worker unit tests
```

Linux runtime packages for windowed runs (loaded via `dlopen`): Arch `sudo pacman -S libxkbcommon wayland`; Ubuntu/Debian `sudo apt install libxkbcommon0 libwayland-client0`. Headless `--snap` and `--tree` require no display server.

## Rules

- Keep `unsafe` forbidden (`#![forbid(unsafe_code)]`, `[lints.rust] unsafe_code = "forbid"`).
- Pin `rune` to a single immutable `rev` in `Cargo.toml` (currently `477074258972d2fed0321a2c11b7a625d91f47d7`). Do not add `[patch.crates-io]`.
- Keep changes minimal and cross-platform (**macOS + Linux + Windows**). Gate OS-only code with `#[cfg(target_os = "...")]` and avoid unused warnings on non-host targets.
- Never block the Rune UI thread with subprocess waits, model loads, HTTP, or file I/O. Use `setup`, `rune::task::serve`, `rune::task::spawn`, or `rune::Latest` plus `Waker`.
- Keep `poll` idle-quiet: return `true` only when visible state changed.
- Check Rune layout traps before editing UI (`flex-shrink: 0` by default; `center_y()` centers horizontally in `col()`; borders take 0 pt; text is single-line until `.wrap()`; scroll containers inside `col()` need bounded parent height + `.min_h(0.0)`).
- After any UI change, verify with `cargo test` and a headless snapshot/tree check (`--snap` + `--tree`) and inspect the rendered PNG.
- Never commit secrets, local paths, personal usernames/hostnames, `.venv/`, model weights, or generated `outputs/` media.
- Follow [`docs/context/repo-polish-checklist.md`](docs/context/repo-polish-checklist.md) on every feature, UI, dependency, or workflow change (`CHANGELOG.md`, `docs/dependencies.md`, `docs/architecture.md`, `src/docs_kb.rs`, `README.md`, `docs/media/` screenshots & `tour.gif`).
- Follow [`docs/context/adding-models.md`](docs/context/adding-models.md) whenever adding support for any new model or adapter.
- Use Conventional Commit messages on `main` (drives automated SemVer tag & release bumping in `.github/workflows/release.yml`): `feat!:` / `BREAKING CHANGE:` → **major**, `feat:` → **minor**, `fix:` / `chore:` / `docs:` / `refactor:` → **patch** (add `[skip release]` to skip cutting a release).
- Keep `docs/context/*.md` terse and factual when updating library versions or APIs.
