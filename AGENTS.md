# AGENTS.md — ligma

Local Image Generation and Media Application. Native Rust UI built with Rune (`github.com/anomalyco/rune`). Future backend invokes PyTorch/diffusers for FLUX (image), WAN (video), and local LLM prompt expansion.

## Start here (short-context LLMs)

Do not load everything at once. Read only the compact reference files you need in [`docs/context/`](docs/context/README.md):

- [`docs/context/rune.md`](docs/context/rune.md) — Rune model, layout traps, centering table, headless CLI.
- [`docs/context/rune-api.md`](docs/context/rune-api.md) — Exact verified `El`/`AppSpec`/`tok`/`Runtime` signatures.
- [`docs/context/rust.md`](docs/context/rust.md) — Rust 2024 rules and cross-platform hygiene.
- [`docs/context/python-worker.md`](docs/context/python-worker.md) — Planned Python venv & JSONL stdio IPC.
- [`docs/context/flux-wan.md`](docs/context/flux-wan.md) — Planned `FluxPipeline`, `WanPipeline`, and prompt expansion notes.
- [`docs/context/huggingface.md`](docs/context/huggingface.md) — Planned `huggingface_hub` auth (token + OAuth PKCE), `hf` CLI, and `rune::credentials`.
- [`docs/context/local-llm.md`](docs/context/local-llm.md) — Planned `llama-server` / `llama-cli` task-by-task prompt expansion & alternatives.

Overview: [`docs/architecture.md`](docs/architecture.md). Dependencies & install guide: [`docs/dependencies.md`](docs/dependencies.md). Task queue & worker loop: [`docs/tasks/README.md`](docs/tasks/README.md).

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
- Keep `docs/context/*.md` terse and factual when updating library versions or APIs.
