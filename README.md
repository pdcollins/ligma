<div align="center">

# ligma

**Local Image Generation and Media Application**

*A fast, native desktop studio for local image generation, image editing, video & audio synthesis, AI prompt expansion, and LAN GPU offloading.*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Rust 2024](https://img.shields.io/badge/Rust-Edition%202024-orange.svg?logo=rust)](Cargo.toml)
[![Unsafe Forbidden](https://img.shields.io/badge/unsafe-forbid-brightgreen.svg)](src/main.rs)
[![Platforms](https://img.shields.io/badge/Platforms-macOS%20%7C%20Linux%20%7C%20Windows-lightgrey.svg)](docs/dependencies.md)
[![CI](https://github.com/pdcollins/ligma/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)

<br />

<img src="docs/media/tour.gif" alt="ligma UI Tour" width="900" />

</div>

> [!NOTE]
> **AI-Generated Codebase:** This application is entirely generated using a combination of **Gemini 4 Carbon**, **Gemini 4 Neon**, **Claude Opus 5.5**, and **Qwen 4 35B-A3B**.

---

## Why ligma?

Most local AI tools are browser wrappers that lose your prompt history, require manual Python environment wrangling, and tie your workflow to a single machine. **ligma** is a native GPU-rendered Rust desktop studio built with [Rune](https://github.com/anomalyco/rune) that brings your entire local media workflow into portable, self-contained projects:

- **Image, Video, Audio & Post-Processing** — Generate images, edit with references, render videos with matching soundtracks or Foley, produce standalone audio, and run decoupled **Video Post-Processing** (upscaling, RIFE interpolation, face restoration, deflicker, stabilization, color/LUT grading, and film grain). Chain any work item into the next step with drag-and-drop.
- **Guided, Model-Aware Tuning** — Pick a model and get clean presets (`Small` to `Max`), sliders, and hardware-fit defaults with autosave, or switch to raw JSON editing anytime.
- **Local AI Prompt Expansion & Reference Understanding** — Run optional local LLMs to expand rough ideas into model-tailored prompts and describe attached reference images automatically before generating—leaving your original prompts untouched.
- **Story Director & Character Consistency Studio** — Turn multi-paragraph story prose into a tailored character dataset with **`+ Story`**, then expand a single hero portrait into a consistent 8–64 shot multi-angle dataset with **`+ Character`** (8 canonical anchors, Signature Concept Tags, automated identity scoring, small-face polish, and one-click LoRA handoff).
- **Built-In LoRA Training & Hugging Face Manager** — Sign in with Hugging Face, inspect exact download sizes and GGUF/Diffusers variants, browse and stack compatible LoRAs, and train custom LoRAs right inside your project with **`+ LoRA`** (`FLUX.2-klein`, `FLUX.1`, `Z-Image`, `Qwen-Image`, and `SDXL`).
- **Apple Silicon Native MLX & Unified-Memory Offload** — First-class macOS support with native MLX acceleration (`mflux`, `mlx-video`, `mlx-audio`, `SeedVR2`), unified-memory `Staged Unload`, and live GPU/`GMEM`/CPU telemetry.
- **Immutable Queue, Variations & One-Click Restore** — Queue immutable snapshots or random-seed variations, track every item live across **In Progress**, **Queued**, and **Completed**, organize **Assets** and **Outputs** with nested virtual folders, bulk cleanup (`Delete Unlinked Outputs`), and restore any past output or workflow chain in one click.
- **LAN Client / Server Offloading** — Turn a desktop GPU into a private LAN render server and work smoothly from a laptop with shared hardware checks, prompt expansion, and a live queue that reconnects automatically.

> 📖 **New to ligma or building a consistent character LoRA?** Start with the full [**User Guide (`docs/user-guide.md`)**](docs/user-guide.md) — beginning with a step-by-step **How to Use: Character Consistency & LoRA Dataset Studio** walkthrough.

---

## Feature Showcase

<table>
  <tr>
    <td width="50%">
      <strong>Split Workspace Tree &amp; Model-Aware Tuning</strong><br />
      <a href="docs/media/workspace-tuning.png"><img src="docs/media/workspace-tuning.png" alt="Workspace Tree and Simple Tuning" /></a>
    </td>
    <td width="50%">
      <strong>LAN Client/Server Mode &amp; Per-Item Working Queue</strong><br />
      <a href="docs/media/networking.png"><img src="docs/media/networking.png" alt="Client Server LAN Mode and Working Queue" /></a>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <strong>Character Consistency Studio (<code>+ Character</code>)</strong><br />
      <a href="docs/media/character-studio.png"><img src="docs/media/character-studio.png" alt="Character Consistency Studio" /></a>
    </td>
    <td width="50%">
      <strong>Story Director (<code>+ Story</code>)</strong><br />
      <a href="docs/media/story-studio.png"><img src="docs/media/story-studio.png" alt="Story Director Studio" /></a>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <strong>Built-In LoRA Trainer (<code>+ LoRA</code>)</strong><br />
      <a href="docs/media/lora-train.png"><img src="docs/media/lora-train.png" alt="Built-In LoRA Trainer" /></a>
    </td>
    <td width="50%">
      <strong>Video Post-Processing (<code>POST</code>)</strong><br />
      <a href="docs/media/post-process.png"><img src="docs/media/post-process.png" alt="Video Post-Processing" /></a>
    </td>
  </tr>
</table>

<details>
<summary><strong>More Screenshots</strong> (Video Concat, Audio Tuning, Hugging Face, LoRAs, Output History, Knowledge Base, Preflight Warnings, Light Theme &amp; Apple Silicon GMEM)</summary>
<br />

| Video Concat &amp; Transitions | Video Soundtracks &amp; Audio Tuning | Hugging Face Model Manager | Hugging Face LoRAs &amp; Stacking |
| :---: | :---: | :---: | :---: |
| <img src="docs/media/concat.png" alt="Video Concat and Transitions" /> | <img src="docs/media/audio-tuning.png" alt="Video Audio Soundtracks and Tuning" /> | <img src="docs/media/huggingface.png" alt="Hugging Face Model Manager" /> | <img src="docs/media/hf-loras.png" alt="Hugging Face LoRAs Tab and Simple Tuning" /> |

| Output History &amp; One-Click Restore | In-App Knowledge Base | Hardware Preflight Warnings | Light Theme &amp; Apple Silicon GMEM |
| :---: | :---: | :---: | :---: |
| <img src="docs/media/outputs-history.png" alt="Retained Output History and Virtual Folders" /> | <img src="docs/media/knowledge-base.png" alt="Knowledge Base Wiki" /> | <img src="docs/media/preflight-warnings.png" alt="Queue Preflight Warnings" /> | <img src="docs/media/light-theme.png" alt="Light Theme with Apple Silicon GMEM Telemetry" /> |

</details>

---

## Supported Models

<details>
<summary><strong>Browse Supported Models</strong> (Image, Video, Audio, Local LLMs &amp; Multi-LoRA Adapters)</summary>
<br />

> **LoRA &amp; LoKr Support:** Multi-LoRA stacking (with per-LoRA strength sliders, multi-file weight selectors, and automatic unquoted trigger words) is supported across all 17 Diffusers LoRA-capable image and video adapters (`FLUX.3 Image Klein`, `FLUX.2-klein`, `FLUX.2-dev`, `FLUX.1` / `Kontext`, `Ideogram 4.6`, `Qwen-Image` / `2.1` / `Edit`, `Z-Image`, `HiDream-I1`, `SDXL`, `SD 3.5`, `SD 1.5`, `Wan 2.2`, `MiniMax-H3`, `LTX-2` / `LTX-Video`, `HunyuanVideo` v1, and `CogVideoX`).
>
> **Apple Silicon Native MLX:** On macOS Apple Silicon, ligma transparently accelerates `FLUX.3 Image Klein`, `FLUX.2-klein`, `FLUX.1` / `Kontext`, `Qwen-Image` / `Edit`, `Z-Image`, `LTX-2`, `Wan 2.x`, `Stable Audio`, `SeedVR2`, and `MLX Audio` via native MLX (`4-bit` / `8-bit` MLX quantization &amp; unified-memory `Staged Unload`).

### Image

| Model Family | Best For |
| --- | --- |
| **FLUX.3 Image Klein** (`distilled`, `base`) | 16-step unified generation, up to 10-reference editing, layout control, LoRAs &amp; Apple Silicon MLX |
| **FLUX.2-klein** (`4B`, `9b-kv`, `base`) | Fast 4–8 step generation, multi-reference editing, and LoRAs |
| **FLUX.1 &amp; FLUX.1-Kontext** (`dev`, `schnell`, `Kontext-dev`) | Text-to-image, img2img, surgical single-reference edits, LoRAs |
| **FLUX.2-dev** | High-detail 32B image generation with 4-bit quantization &amp; offload |
| **Stable Diffusion XL (SDXL)** &amp; fine-tunes | Fast 6–8 GB VRAM generation, img2img, negative prompts, LoRAs |
| **Stable Diffusion 3.5** (`Large`, `Large-Turbo`, `Medium`) | Prompt-faithful text-to-image, img2img, LoRAs |
| **Stable Diffusion 1.5** &amp; fine-tunes | Ultra-lightweight 4–6 GB VRAM generation and community fine-tunes |
| **Z-Image &amp; Z-Image-Turbo** | Fast 8-step photorealism and bilingual typography |
| **Qwen-Image &amp; Qwen-Image-2.1** (`2.1`, `2512`, base) | Unified text-to-image, typography, and multi-reference editing |
| **Qwen-Image-Edit** (`2511-GGUF`) | Instruction-based image editing with GGUF quantization |
| **Ideogram 4.6** | Precision typography, structured layout JSON, and surgical editing |
| **HiDream-I1** (`Full`, `Dev`, `Fast`) | MIT-licensed 17B image generation with LoRA &amp; 4-bit support |

### Video

| Model Family | Best For |
| --- | --- |
| **Wan 2.2 / 2.1** (`TI2V-5B`, `I2V-A14B`, `T2V-1.3B`) | Text-to-video, image-to-video, and first/last-frame video bridges |
| **MiniMax-H3** | Omni-modal video + synchronized stereo audio with multi-media references |
| **Lightricks LTX-2 &amp; LTX-Video** (`LTX-2.5`, `LTX-2.3`, `LTX-Video`) | Fast video generation and synchronized audio-video output |
| **Tencent HunyuanVideo** (`1.5`, `v1`) | Cinematic 480p/720p text-to-video and image-to-video |
| **CogVideoX / 1.5** (`2b`, `5b`, `5b-I2V`, `1.5-5B`) | Prompt-faithful video generation on mid-range GPUs |
| **FFmpeg Concat &amp; Audio Mux** | Lossless clip assembly and video soundtrack replacement/mixing |

### Audio

| Model Family | Best For |
| --- | --- |
| **MMAudio &amp; HunyuanVideo-Foley** | Video-to-audio Foley synchronized to rendered video frames |
| **Stable Audio Open &amp; TangoFlux** | High-fidelity stereo sound effects, ambience, and music |
| **AudioLDM 2 &amp; MusicLDM** | Lightweight, ungated sound effects and music |
| **MusicGen** (`small`, `medium`, `large`, `stereo`, `melody`) | Music generation and melody-conditioned scoring |
| **Bark** (`small`, base) | Expressive speech and vocal cues |
| **MLX Audio** (`Kokoro`, `Qwen3-TTS`, `Dia`, `Chatterbox`, `F5-TTS`, `MiniMax Music`) | Native Apple Silicon MLX speech, voice cloning, and music |

### Local LLMs (Prompt Expansion &amp; Vision)

| Tool | Best For |
| --- | --- |
| **Local GGUF Text LLMs** (`llama-server`) | Expanding rough prompts into model-specific image, video, and audio prompts |
| **Local GGUF Vision LLMs** (`llama-server`) | Describing reference images automatically for downstream prompts |

</details>

---

## Quick Start

### Option A — Prebuilt Releases

Download the latest archive for your platform from [GitHub Releases](https://github.com/pdcollins/ligma/releases) (macOS `.dmg`, Linux `.tar.gz`, Windows `.zip`), extract or mount it, and launch **ligma**.

### Option B — Build from Source

#### 1. System Prerequisites

| Platform | Required Packages |
| --- | --- |
| **macOS** (Apple Silicon) | Xcode Command Line Tools (`xcode-select --install`), Rust toolchain |
| **Arch Linux** | `sudo pacman -S base-devel git libxkbcommon wayland` (+ optional GStreamer plugins for native MP4 playback), Rust toolchain |
| **Ubuntu / Debian** | `sudo apt install build-essential git libxkbcommon0 libwayland-client0` (+ optional GStreamer plugins for native MP4 playback), Rust toolchain |
| **Fedora** | `sudo dnf install gcc git libxkbcommon wayland-devel`, Rust toolchain |
| **Windows** (x86_64) | Visual Studio Build Tools (MSVC), Git for Windows, Rust toolchain |

Full dependency details—including `ffmpeg`, `llama.cpp`, GStreamer plugins, and GPU drivers—live in [`docs/dependencies.md`](docs/dependencies.md).

#### 2. Build &amp; Launch

```sh
git clone https://github.com/pdcollins/ligma.git
cd ligma
cargo run --release
```

#### 3. Install Python ML Dependencies (One Click)

Open **Settings → Runtime Dependencies → Install Required Dependencies** (or use **Check** / **Update** anytime). ligma creates an isolated Python environment, detects CUDA / ROCm / Apple Silicon MPS automatically, and installs PyTorch, Diffusers, Transformers, PEFT (LoRA training), Spandrel (Video Post-Processing), audio libraries, Apple Silicon MLX packages on macOS, and optional Foley/flow adapters for you. Install `ffmpeg` (for video/audio muxing &amp; concat) and optionally `llama.cpp` (for local prompt expansion) via [`docs/dependencies.md`](docs/dependencies.md).

---

## LAN Desktop-to-Laptop Workflow

Run heavy models on your desktop GPU while authoring projects from a laptop:

1. **On your GPU Desktop:** Open **Settings → Client / Server Networking**, turn **Enable LAN Server** on, copy the **Access Token**, and click **Initialize LAN** to verify your network and firewall.
2. **On your Laptop:** Open **Settings → Client / Server Networking**, click **Scan Local Network** (or enter `<desktop-ip>:47820`), paste the **Access Token**, and click **Connect**.
3. **In your Project's `System Config`:** Set **Execution Target → Run On** to your connected server.

Once connected, model lists, hardware checks, prompt expansion, and your working queue automatically run on the desktop GPU and stream finished outputs back into your local project.

---

## Troubleshooting &amp; FAQ

<details>
<summary><strong>Common Questions (Gated Models, LoRAs &amp; Black Images, VRAM Offload, Linux Display, LAN Firewalls)</strong></summary>
<br />

- **Gated Hugging Face models (e.g. FLUX.3, FLUX.2, Ideogram 4.6):** Accept the model license on huggingface.co, then click **Sign in with Hugging Face** in the **HF** sidebar drawer (or expand **Or paste token** to use a Fine-Grained Read token).
- **Adding custom local LoRAs &amp; troubleshooting black images:** Drop custom `.safetensors` LoRAs into your local Hugging Face hub cache folder and click **Refresh** in **HF → LoRAs**. If a LoRA generation ever produces a black image, verify `bfloat16` precision in `System Config`, lower stacked LoRA strengths (e.g. `0.5`–`0.8` on 4-step distilled models), or open the in-app **Knowledge Base → LoRA Adapters, Built-In LoRA Training &amp; Troubleshooting** guide.
- **Running on 12–16 GB VRAM GPUs:** Keep **Offload Mode** set to *Sequential CPU Offload* or *Group Leaf Offload* in `System Config`, and enable *4-bit NF4* quantization for large models like Ideogram 4.6. The Queue Preflight dialog flags unsafe combinations before a run starts.
- **Running on Apple Silicon (M1–M5+):** Select **`Staged Unload`** in `System Config` (instead of CUDA-style CPU offload) and use native **`MLX`** / **`4-bit MLX`** quantization for supported models; live unified GPU memory displays as **`GMEM`** in the bottom-right telemetry bar.
- **Linux windowed startup error (`libxkbcommon` / `wayland`):** Install `libxkbcommon` and `wayland`; headless `--snap` and `--tree` runs require no display server.
- **LAN server not discovered automatically:** Verify both machines are on the same subnet and that TCP `47820` + UDP `47821` are open, or add `<server-ip>:47820` manually in **Settings → Client / Server Networking**.

</details>

---

## Architecture &amp; Development

```text
src/            Native Rust + Rune GPU UI (#![forbid(unsafe_code)])
worker/         Isolated Python JSONL worker + model adapters
docs/           Architecture, dependencies, model guides, and screenshots
```

### Verify &amp; Test Headlessly (No Display Server Required)

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
python3 -m compileall -q worker
ruff check worker
python3 -m unittest discover -s worker/tests -v

# Headless UI snapshots & accessibility tree dumps
cargo run -- --list-scenes
cargo run -- --snap target/ligma.png
cargo run -- --snap target/networking.png --scene networking
cargo run -- --tree target/tree.json --settle
```

**Documentation:** [User Guide](docs/user-guide.md) · [Dependencies &amp; Install](docs/dependencies.md) · [Architecture](docs/architecture.md) · [Changelog](CHANGELOG.md)

---

## Roadmap

- Additional image &amp; video diffusion adapters and ControlNet workflows
- Multi-worker / multi-GPU scheduling on LAN server nodes
- Signed &amp; notarized macOS/Windows installers via GitHub Releases

---

## Contributing

Contributions, bug reports, and feature ideas are welcome! Please read [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) before opening a pull request. Security issues can be reported privately following [`SECURITY.md`](SECURITY.md).

## License

Licensed under the [MIT License](LICENSE) — Copyright © 2026 Patrick Collins.
