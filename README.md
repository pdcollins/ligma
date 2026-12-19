# ligma

Local Image Generation and Media Application — a native Rust GPU-rendered UI built with [Rune](https://github.com/anomalyco/rune).

> **Status:** Minimal starter shell (derived from Rune's `examples/hello`). PyTorch/diffusers workers for FLUX (image), WAN (video), and local prompt expansion are outlined in [`docs/architecture.md`](docs/architecture.md) and not wired yet.

## Prerequisites

See [`docs/dependencies.md`](docs/dependencies.md) for the full, continuously updated install guide (system tools, Rust, crates, planned Python/PyTorch packages, and models) for both **macOS** and **Arch Linux**.

Quick minimum today:
- **Rust** (edition `2024`; Rune upstream tests on `1.99.1`, verified locally on `1.100.1`) with `clippy` and `rustfmt`.
  - macOS: Xcode Command Line Tools (`xcode-select --install`).
  - Arch Linux: `sudo pacman -S libxkbcommon wayland` (loaded dynamically at runtime for windowed apps; not needed for headless `--snap`).

## Build & Run

```sh
cargo run
```

## Verify Headlessly & Test

Rune debug builds include a built-in headless CLI with no display server required:

```sh
cargo test
cargo run -- --list-scenes
cargo run -- --snap target/ligma-default.png
cargo run -- --snap target/ligma-video.png --scene video
cargo run -- --snap target/ligma-light.png --scene light
cargo run -- --tree target/ligma-tree.json --settle
```

## Layout

```text
Cargo.toml                 # Pinned Rune dependency (rev 477074258972d2fed0321a2c11b7a625d91f47d7)
src/main.rs                # Minimal Rune app (mode tabs, spring switch, pipeline outline, tests)
AGENTS.md                  # Working rules & commands for coding agents
docs/
  README.md                # Docs index
  architecture.md          # Planned UI <-> Python worker <-> FLUX/WAN outline
  dependencies.md          # All required/planned installs (system, Rust, Python, models)
  context/                 # Distilled low-token references for short-context local LLMs (e.g., Qwen4)
    README.md
    rune.md
    rune-api.md
    rust.md
    python-worker.md
    huggingface.md
    local-llm.md
    flux2-klein.md
    ideogram-4.6.md
    ideogram-4.6-json.md
    qwen-image-edit.md
    wan22.md
    prompt-engineering.md
    wan22-prompting.md
  tasks/                   # Git-native task queue & single-worker loop (INBOX.md, ready/, done/)
```

## Roadmap

1. Minimal Rune shell with headless verification & compact LLM context docs (current).
2. Prompt editor (`TextEdit`), parameters, and explicit job state machine (`rune::machine`).
3. Managed Python worker (`.venv`, JSONL over stdio; MPS on macOS, CUDA/ROCm on Arch Linux).
4. FLUX image generation & preview (`FluxPipeline`).
5. WAN video generation & preview (`WanPipeline`).
6. Optional local LLM prompt expansion.
