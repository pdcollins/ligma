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

- **Composable Work Item DAGs & Bounded Workspace** — Chain image generation, image editing, Wan 2.2 video generation, and lossless FFmpeg clip concatenation inside portable, self-contained projects (`project.json` + `assets/` + `prompts/` + `outputs/`). Collapsible, visually bounded sections (`System Config`, `Work Items`, `Assets`, `Outputs`) support drag-and-drop preview/output/asset linking, per-reference text descriptions composited into prompts, inline `x` removal & output delete confirmation, consistent UUID output filenames, `Enter`-to-rename with naming-conflict protection, and `Ctrl+S` / `Cmd+S` instant save.
- **Interactive Preview Zoom/Pan & Video Playback** — Scroll the mouse wheel or use the Preview bar's `−` / slider / `+` / `Reset` controls (`100%`–`600%`), left-click drag to pan when zoomed in (or drag-and-drop into work items at `100%` fit), toggle previews On/Off persistently, and play/scrub generated video clips directly inside the Preview pane.
- **Guided Simple & Advanced Editing Everywhere** — Model-aware Simple Tuning and Simple System Config autosave immediately on edit with iconized Aspect Ratio (`16:9`, `9:16`, `1:1`) & Size (`Small`/`Medium`/`Large`) presets for every supported model, Seed randomizer, snapped Steps/Guidance/Flow-Shift/True-CFG sliders with `Use Default` and Advanced-override detection, per-work-item `Max Ref Dim`, and hover tooltips throughout; flip to Advanced JSON at any time.
- **Retained Output History, Live Resource Monitor & Flexible Restore** — Re-running a modified work item never overwrites prior outputs. Every output stores an immutable UUID provenance bundle so you can choose **Restore Entire Chain** or **Restore Single Work Item**, while the bottom-right **Working Queue** anchors a live **GPU / VRAM / RAM / CPU utilization monitor** and selectable, exportable Error Reports.
- **LAN Client / Server Offloading** — Turn a GPU desktop into a local network execution server and work seamlessly from a laptop (even one with no GPU). Projects stream checksummed `.ligma-bundle` job payloads over LAN, reflect the **server's** hardware/dependencies/models in the client UI, and display a shared `[LOCAL]` + `[REMOTE]` Visual Working Queue.
- **Local LLM Prompt Expansion & Vision Image-to-Text (I2T)** — Configure both a **Prompt Expansion LLM** and a **Vision I2T LLM** (`llama-server` with automatic `*mmproj*.gguf` detection) in System Config. Click **Generate** on any Reference image to produce a target-model-tailored description, click **Expand Now** to preview/review expanded prompts before queuing, or let the 3-phase pipeline run automatically (`Phase 0 Vision I2T` → `Phase 1 Prompt Expansion` skipping unchanged prompts → `Phase 2 Diffusion`) with strict single-task GPU mutual exclusion so VRAM is never shared.
- **Interactive Welcome Tour, Guided HF Login & One-Click Dependencies** — First-time launch opens a 5-step **Welcome Tour** (relaunchable anytime from Settings) walking through hardware detection, one-click `.venv` dependency installation, browser-assisted **Hugging Face Sign In / Account Creation**, downloading a lightweight open starter model (`FLUX.2-klein-4B`), and scaffolding an **"Orange Cat by the Fireplace"** test project.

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
ligma creates an isolated `.venv/`, detects CUDA / ROCm / Apple Silicon MPS, and installs PyTorch, `diffusers`, `transformers`, `accelerate`, Pillow, `gguf`, OpenCV, `imageio-ffmpeg`, and `ftfy` automatically.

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
