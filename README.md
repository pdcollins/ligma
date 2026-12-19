<div align="center">

# ligma

**Local Image Generation and Media Application**

*A fast, native GPU-rendered Rust studio for local image generation, image editing, video synthesis, prompt expansion, and LAN GPU offloading.*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Rust 2024](https://img.shields.io/badge/Rust-Edition%202024-orange.svg?logo=rust)](Cargo.toml)
[![Unsafe Forbidden](https://img.shields.io/badge/unsafe-forbid-brightgreen.svg)](src/main.rs)
[![Platforms](https://img.shields.io/badge/Platforms-macOS%20%7C%20Linux-lightgrey.svg)](docs/dependencies.md)
[![CI](https://github.com/pdcollins/ligma/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)

<br />

<img src="docs/media/tour.gif" alt="ligma UI Tour" width="900" />

</div>

> [!NOTE]
> **AI-Generated Codebase:** This application is entirely generated using a combination of **Gemini Neon**, **Claude Opus**, and **Qwen**.

---

## Why ligma?

Most local AI tools are browser-hosted wrappers that lose your prompt history, require manual Python environment wrangling, and tie your workflow to a single machine. **ligma** is a native 60 FPS desktop studio built in Rust with [Rune](https://github.com/anomalyco/rune) that orchestrates PyTorch & Hugging Face `diffusers` behind an isolated, orphan-safe Python worker:

- **Composable Work Item DAGs** — Chain image generation, image editing, Wan 2.2 video generation, and lossless FFmpeg clip concatenation inside portable, self-contained projects (`project.json` + `assets/` + `prompts/` + `outputs/`).
- **Simple & Advanced Editing Everywhere** — Model-aware Simple mode shows only the controls each model actually supports (auto-selecting the matching Python pipeline from your chosen model) with hover tooltips throughout; flip to Advanced JSON at any time.
- **Retained Output History & One-Click Restore** — Re-running a modified work item never overwrites prior outputs (`img-001_r2.png`). Every output stores a complete snapshot of the work item and upstream chain that produced it so you can restore any prior run in one click.
- **LAN Client / Server Offloading** — Turn a GPU desktop into a local network execution server and work seamlessly from a laptop (even one with no GPU). Projects stream checksummed `.ligma-bundle` job payloads over LAN, reflect the **server's** hardware/dependencies/models in the client UI, and display a shared `[LOCAL]` + `[REMOTE]` Visual Working Queue.
- **Local LLM Prompt Expansion** — Optionally spin up `llama-server` before a batch to expand prompts using model-specific guides embedded in the binary, save expanded prompts separately to preserve your originals, and shut `llama-server` down completely before diffusion loads so VRAM is never shared.
- **Hardware Preflight & One-Click Dependencies** — Detects your GPU, VRAM, BF16/FP8 support, and Python/PyTorch/Diffusers/FFmpeg status, warns before OOM-prone runs, and offers one-click `.venv` installation plus a searchable in-app Knowledge Base wiki.

---

## Feature Showcase

<table>
  <tr>
    <td width="50%">
      <strong>Split Workspace Tree &amp; Model-Aware Tuning</strong><br />
      <a href="docs/media/workspace-tuning.png"><img src="docs/media/workspace-tuning.png" alt="Workspace Tree and Simple Tuning" /></a>
    </td>
    <td width="50%">
      <strong>LAN Client/Server Mode &amp; Shared Working Queue</strong><br />
      <a href="docs/media/networking.png"><img src="docs/media/networking.png" alt="Client Server LAN Mode and Working Queue" /></a>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <strong>Retained Output History, References &amp; Disk Sizes</strong><br />
      <a href="docs/media/outputs-history.png"><img src="docs/media/outputs-history.png" alt="Retained Output History and References" /></a>
    </td>
    <td width="50%">
      <strong>Hugging Face Auth, Search, Cache &amp; Downloads</strong><br />
      <a href="docs/media/huggingface.png"><img src="docs/media/huggingface.png" alt="Hugging Face Model Manager" /></a>
    </td>
  </tr>
</table>

<details>
<summary><strong>More Screenshots</strong> (Knowledge Base Wiki, Hardware Preflight Warnings, Light Theme)</summary>
<br />

| In-App Knowledge Base Wiki | Queue Preflight Warnings | Light Theme |
| :---: | :---: | :---: |
| <img src="docs/media/knowledge-base.png" alt="Knowledge Base Wiki" /> | <img src="docs/media/preflight-warnings.png" alt="Queue Preflight Warnings" /> | <img src="docs/media/light-theme.png" alt="Light Theme" /> |

</details>

---

## Supported Models

| Model Family | Task | Key Features Supported |
| --- | --- | --- |
| **FLUX.2-klein** (`FLUX.2-klein-9b-kv`) | Image Generation & Multi-Ref Edit | 4–8 step KV-cache pipeline, multi-reference inputs, CPU/group offload |
| **Ideogram 4.6** (`Ideogram-4.6-dev`) | Image Generation, Typography & Edit | Natural language & structured `0–1000` bbox JSON layout prompts, nested reference images, leaf-level group offload / 4-bit NF4, TurboTime LoRA |
| **Qwen-Image-Edit** (`Qwen-Image-Edit-2511-GGUF`) | Instruction Image Editing | GGUF transformer quantization (`Q4_K_M`–`Q8_0`), `true_cfg_scale`, negative prompts |
| **Wan 2.2 / 2.1** (`TI2V-5B`, `I2V-A14B`) | Text/Image/First-Last-Frame Video | `4n+1` frames, FP32 `AutoencoderKLWan`, UniPC / FlowMatch schedulers, dual CFG (`A14B`), `drop_first_frame` continuation |
| **FFmpeg Concat** | Video Assembly | Lossless concatenation of upstream video clips (`-c copy`) |
| **Local GGUF LLMs** (`llama-server`) | Prompt Expansion | Phase 1 expansion with embedded model guides, `<think>` stripping, automatic teardown before diffusion |

---

## Quick Start

### 1. System Prerequisites

| Platform | Required Packages |
| --- | --- |
| **macOS** (Apple Silicon) | Xcode Command Line Tools (`xcode-select --install`), Rust toolchain |
| **Arch Linux** | `sudo pacman -S base-devel git libxkbcommon wayland`, Rust toolchain |

Full dependency details (including optional `llama.cpp`, `ffmpeg`, and GPU drivers) live in [`docs/dependencies.md`](docs/dependencies.md).

### 2. Build & Launch

```sh
git clone https://github.com/pdcollins/ligma.git
cd ligma
cargo run
```

### 3. Install Python ML Dependencies (One Click)

Open **Settings (gear icon) → Runtime Dependencies → Install Required Dependencies**.
ligma creates an isolated `.venv/`, detects CUDA / ROCm / Apple Silicon MPS, and installs PyTorch, `diffusers`, `transformers`, `accelerate`, Pillow, `gguf`, OpenCV, and `imageio-ffmpeg` automatically.

---

## LAN Desktop-to-Laptop Workflow

Run heavy models on your GPU desktop while editing projects from a laptop:

1. **On your GPU Desktop:** Open **Settings → Client / Server Networking**, toggle **Enable LAN Server** on (default TCP `47820`, UDP discovery `47821`), and click **Initialize LAN** to verify your LAN IP and firewall rules.
2. **On your Laptop:** Open **Settings → Client / Server Networking**, click **Scan Local Network** (or enter `<desktop-ip>:47820`), and click **Save**.
3. **In your Project's `System Config`:** Set **Execution Target → Run On** to your saved desktop server.

Title-bar hardware/dependency status, preflight checks, and installed model dropdowns automatically reflect the connected server, and queued batches stream `.ligma-bundle` payloads back and forth while showing live `[LOCAL]` and `[REMOTE]` jobs in the desktop's **Working Queue**.

---

## Architecture & Development

```text
src/            Native Rust + Rune GPU UI (#![forbid(unsafe_code)])
worker/         Isolated Python JSONL worker + model adapters + parent watchdog
docs/           Architecture, dependencies, model context pack, and README media
```

### Verify & Test Headlessly (No Display Server Required)

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
python3 -m unittest discover -s worker/tests -v

# Headless UI snapshots & accessibility tree dumps
cargo run -- --list-scenes
cargo run -- --snap target/ligma.png
cargo run -- --snap target/networking.png --scene networking
cargo run -- --tree target/tree.json --settle
```

See [`docs/architecture.md`](docs/architecture.md) for the full module map and data flow.

---

## Contributing

Contributions, bug reports, and feature ideas are welcome! Please read [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) before opening a pull request.

## License

Licensed under the [MIT License](LICENSE) — Copyright © 2026 Patrick Collins.
