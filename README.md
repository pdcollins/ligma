<div align="center">

# ligma

**Local Image Generation and Media Application**

*A fast, native GPU-rendered Rust studio for local image generation, image editing, video & audio synthesis, prompt expansion, and LAN GPU offloading.*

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

Most local AI tools are browser-hosted wrappers that lose your prompt history, require manual Python environment wrangling, and tie your workflow to a single machine. **ligma** is a native 60 FPS desktop studio built in Rust with [Rune](https://github.com/anomalyco/rune) that orchestrates PyTorch & Hugging Face `diffusers` behind an isolated, orphan-safe Python worker:

- **Composable Work Item DAGs, Standalone Audio & Video Soundtracks** — Chain image generation, image editing, video generation (with collapsible per-video **Audio** soundtracks, V2A Foley, music, or speech merged automatically via FFmpeg), independent **Audio (`+ Audio`)** work items with editable duration & audio model settings, and lossless clip concatenation inside portable, self-contained projects (`project.json` + `assets/` + `prompts/` + `outputs/`). Collapsible, visually bounded sections (`System Config`, `Work Items`, `Assets`, `Outputs`) support drag-and-drop preview/output/asset linking, per-reference text descriptions composited into prompts, inline removal & delete confirmation, consistent UUID output filenames, `Enter`-to-rename with naming-conflict protection, and `Ctrl+S` / `Cmd+S` instant save.
- **Native MP4 Video & Non-Autoplaying Audio Player + Interactive Zoom/Pan** — Play generated MP4 videos natively inside the Preview pane via Rune's hardware-accelerated media player (`AVFoundation` / `Media Foundation` / `GStreamer`) with Play/Pause, click-and-drag timeline scrubbing, persistent **Loop On/Off**, **Mute**, and **0%–100% Volume** controls, plus direct playback of standalone `.wav`/`.mp3`/`.flac`/`.ogg`/`.m4a` outputs and assets (paused until you click Play) and interactive `100%`–`600%` zoom & pan.
- **Guided Simple & Advanced Editing Everywhere** — Model-aware Simple Tuning and Simple System Config autosave immediately on edit with iconized Aspect Ratio (`16:9`, `9:16`, `1:1`) & Size (`Small`/`Medium`/`Large`) presets for every supported model, Seed randomizer, snapped Steps/Guidance/Flow-Shift/True-CFG sliders with `Use Default` and Advanced-override detection, per-work-item `Max Ref Dim`, and hover tooltips throughout; flip to Advanced JSON at any time.
- **Immutable Work-Item Queue, Retained Output History & Flexible Restore** — Click **`+`** on any work item to enqueue an immutable parameter snapshot into the **Working Queue** (edit the work item and click **`+`** again to queue multiple distinct variations, or remove entries anytime with **`-`**). Choose between **Batching (Default)** (items added mid-run wait for the next **Run Queue** for optimal pipeline reuse) and **Continuous** (newly added items auto-start as soon as the active run finishes, without cross-run pipeline reuse) in **Settings → Queue Behavior**. Re-running a modified work item never overwrites prior outputs: every output stores an immutable UUID provenance bundle (`.provenance/`) so you can **Restore Entire Chain** or **Restore Single Work Item**, while the bottom-right **Working Queue** anchors a live **GPU / VRAM / RAM / CPU utilization monitor** and selectable, exportable Error Reports.
- **LAN Client / Server Offloading** — Turn a GPU desktop into an authenticated local network execution server (auto-generated 256-bit Bearer token) and work seamlessly from a laptop (even one with no GPU). Projects stream checksummed `.ligma-bundle` job payloads over LAN with reconnect resilience (`.ligma-remote-job.json`) for long video renders, sync remote-generated prompts and reference descriptions back into your client project, reflect the **server's** hardware/dependencies/models in the client UI, and display a shared `[LOCAL]` / `[FROM: <client>]` / `[SERVER: <host>]` Visual Working Queue.
- **Local LLM Prompt Expansion & Vision Image-to-Text (I2T)** — Configure both a **Prompt Expansion LLM** and a **Vision I2T LLM** (`llama-server` with automatic `*mmproj*.gguf` detection) in System Config. Click **Generate** on any Reference image to produce a target-model-tailored description, click **Expand Now** to preview/review expanded prompts before queuing, or let the 3-phase pipeline run automatically (`Phase 0 Vision I2T` → `Phase 1 Prompt & Negative Prompt Expansion` → `Phase 2 Diffusion`) with content-hashed implicit skipping so unchanged sources never regenerate and strict single-task GPU mutual exclusion so VRAM is never shared.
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
      <strong>Video Audio Soundtracks &amp; Native MP4 Preview</strong><br />
      <a href="docs/media/audio-tuning.png"><img src="docs/media/audio-tuning.png" alt="Video Audio Soundtracks and Native MP4 Preview" /></a>
    </td>
    <td width="50%">
      <strong>Hugging Face Auth, Search, Cache &amp; Downloads</strong><br />
      <a href="docs/media/huggingface.png"><img src="docs/media/huggingface.png" alt="Hugging Face Model Manager" /></a>
    </td>
  </tr>
</table>

<details>
<summary><strong>More Screenshots</strong> (Retained Output History, Knowledge Base Wiki, Hardware Preflight Warnings, Light Theme)</summary>
<br />

| Retained Output History &amp; References | In-App Knowledge Base Wiki | Queue Preflight Warnings | Light Theme |
| :---: | :---: | :---: | :---: |
| <img src="docs/media/outputs-history.png" alt="Retained Output History and References" /> | <img src="docs/media/knowledge-base.png" alt="Knowledge Base Wiki" /> | <img src="docs/media/preflight-warnings.png" alt="Queue Preflight Warnings" /> | <img src="docs/media/light-theme.png" alt="Light Theme" /> |

</details>

---

## Supported Models

| Model Family | Task | Key Features Supported |
| --- | --- | --- |
| **FLUX.2-klein** (`4B` starter, `9b-kv`) | Image Generation & Multi-Ref Edit | 4–8 step KV-cache pipeline, multi-reference inputs, CPU/group offload |
| **FLUX.1 & FLUX.1-Kontext** (`dev`, `schnell`, `Kontext-dev`) | Image Generation, Img2Img & Surgical Edit | `FluxPipeline`, `FluxImg2ImgPipeline` (`strength`), `FluxKontextPipeline`, 4-bit NF4, GGUF, LoRA |
| **FLUX.2-dev** (`FLUX.2-dev`, `FLUX.2-dev-bnb-4bit`) | Flagship 32B Image Generation | `Flux2Pipeline` + Mistral 3 text encoder, 4-bit NF4, CPU/group offload, LoRA |
| **Stable Diffusion XL (SDXL)** (`base-1.0`, `RealVisXL`, `Juggernaut-XL`, `SDXL-Turbo`) | Fast Low-VRAM Image Gen & Img2Img | 6–8 GB VRAM friendly, negative prompts, DPM++ 2M Karras / Euler A / UniPC schedulers, img2img `strength`, LoRA |
| **Stable Diffusion 3.5** (`Large`, `Large-Turbo`, `Medium`) | MMDiT-X Image Gen & Img2Img | Negative prompts, flow shift, 4-bit NF4, img2img `strength`, LoRA |
| **Stable Diffusion 1.5** (`v1-5` + community fine-tunes) | Ultra-Lightweight Image Gen & Img2Img | 4–6 GB VRAM friendly, negative prompts, schedulers, img2img `strength`, LoRA |
| **Z-Image & Z-Image-Turbo** (`Tongyi-MAI/Z-Image-Turbo`, `Z-Image`) | Fast 6B Photoreal T2I & Img2Img | Apache 2.0, 8-step turbo photorealism & bilingual typography, base CFG + negative prompts, img2img `strength`, LoRA |
| **Qwen-Image & Qwen-Image-2.1** (`2.1`, `2512`, base) | Unified Image Gen, Typography & Multi-Ref Edit | `QwenImage21Pipeline` (7B T2I + up to 10-ref edit) & `QwenImagePipeline` (`true_cfg_scale`, negative prompts, GGUF) |
| **Qwen-Image-Edit** (`Qwen-Image-Edit-2511-GGUF`) | Instruction Image Editing | GGUF transformer quantization (`Q4_K_M`–`Q8_0`), `true_cfg_scale`, negative prompts, LoRA |
| **Ideogram 4.6** (`Ideogram-4.6-dev`) | Image Generation, Typography & Edit | Natural language, structured `0–1000` bbox T2I JSON & `instruction_caption` edit JSON (canonical key ordering + grammar enforcement), nested reference images, 32 px grid, leaf-level group offload / 4-bit NF4, TurboTime LoRA |
| **HiDream-I1** (`Full`, `Dev`, `Fast`) | 17B Sparse DiT Image Generation | MIT-licensed `HiDreamImagePipeline`, 4-bit NF4, LoRA, negative prompts (`Full`) |
| **Wan 2.2 / 2.1** (`TI2V-5B`, `I2V-A14B`) | Text/Image/First-Last-Frame Video | `4n+1` frames, FP32 `AutoencoderKLWan`, UniPC / FlowMatch schedulers, dual CFG (`A14B`), `drop_first_frame` continuation |
| **MiniMax-H3** (`MiniMaxAI/MiniMax-H3`) | Omni-Modal Video + 32 kHz Stereo Audio | Diffusers `ModularPipeline` (`t2va` / `fl2va` / `ref2va` omni-references), `17n+5` frames @ 24 fps, 32 px grid, `ComponentsManager` CPU offload; selectable for both Video and post-video Audio extraction |
| **Lightricks LTX-2 / LTX-Video** (`LTX-2.5`, `LTX-2.3`, `LTX-Video`) | Fast T2V/I2V & Synchronized Audio-Video | `8n+1` frames, 32 px grid, native video + stereo audio MP4 export (`LTX-2.x`, selectable for both Video and Audio), lightweight 2B `LTX-Video`, LoRA |
| **Tencent HunyuanVideo** (`HunyuanVideo-1.5` 480p/720p, `v1`) | Cinematic T2V & I2V Video | `4n+1` frames, consumer-GPU friendly 8.3B v1.5, VAE tiling, 4-bit NF4, LoRA |
| **CogVideoX / 1.5** (`2b`, `5b`, `5b-I2V`, `1.5-5B`) | Prompt-Faithful T2V & I2V Video | `4n+1` frames, 12–16 GB VRAM friendly with offload + VAE tiling/slicing, LoRA |
| **MMAudio & HunyuanVideo-Foley** (`hkchengrex/MMAudio`, `tencent/HunyuanVideo-Foley`) | Video-to-Audio (V2A) Foley | Analyzes rendered video frames post-render to synthesize frame-locked 44.1/48 kHz Foley & ambience, auto-muxed into final MP4 |
| **Stable Audio Open & TangoFlux** (`stable-audio-open-1.0`/`small`, `TangoFlux`) | Text-to-Audio SFX, Ambience & Music | High-fidelity 44.1 kHz stereo SFX/music with automatic duration inferred from rendered video, negative prompts (`Stable Audio`) |
| **AudioLDM 2 & MusicLDM** (`audioldm2-large`, `audioldm2-music`, `musicldm`) | Low-VRAM Ungated Audio & Music | 4–8 GB VRAM friendly `diffusers` pipelines, negative prompts, video-inferred duration |
| **MusicGen** (`small`/`medium`/`large`, `stereo-*`, `melody`) | Music & Melody-Conditioned Scoring | 32 kHz music generation via `transformers`, optional Audio Reference melody conditioning (`musicgen-melody`) |
| **Bark** (`suno/bark-small`, `suno/bark`) | Expressive Speech & Vocals | 24 kHz voice synthesis with speaker presets (`v2/en_speaker_*`) and non-verbal cues (`[laughs]`, `[sighs]`, `[gasps]`, `[clears throat]`) |
| **FFmpeg Concat & Audio Mux** | Video Assembly & Soundtrack Merge | Lossless clip concatenation (`-c copy`) plus `Replace` / `Mix` video+audio MP4 muxing with gain control |
| **Local GGUF LLMs** (`llama-server`) | Prompt Expansion (Phase 1) | Embedded per-model guides for all image, video & audio adapters (injecting video context for audio), negative prompt expansion, `<think>` stripping, implicit skip caching |
| **Vision I2T GGUF LLMs** (`llama-server` + `*mmproj*`) | Reference Descriptions (Phase 0) | Automatic multimodal projector discovery, target-model-aware reference descriptions, content-hashed implicit skip caching |

---

## Quick Start

### Option A — Prebuilt Releases

Download the latest archive for your platform from the [GitHub Releases](https://github.com/pdcollins/ligma/releases) page (macOS `.dmg`, Linux `.tar.gz`, Windows `.zip`), extract or mount it, and launch **ligma**.

### Option B — Build from Source

#### 1. System Prerequisites

| Platform | Required Packages |
| --- | --- |
| **macOS** (Apple Silicon) | Xcode Command Line Tools (`xcode-select --install`), Rust toolchain |
| **Arch Linux** | `sudo pacman -S base-devel git libxkbcommon wayland` (+ optional `gstreamer gst-plugins-base gst-plugins-good gst-plugins-bad gst-libav` for native MP4 preview), Rust toolchain |
| **Ubuntu / Debian** | `sudo apt install build-essential git libxkbcommon0 libwayland-client0` (+ optional `gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-plugins-bad gstreamer1.0-libav`), Rust toolchain |
| **Fedora** | `sudo dnf install gcc git libxkbcommon wayland-devel`, Rust toolchain |
| **Windows** (x86_64) | Visual Studio Build Tools (MSVC), Git for Windows, Rust toolchain |

Full dependency details (including `ffmpeg`, `llama.cpp`, and CUDA/ROCm/MPS drivers) live in [`docs/dependencies.md`](docs/dependencies.md).

#### 2. Build & Launch

```sh
git clone https://github.com/pdcollins/ligma.git
cd ligma
cargo run --release
```

#### 3. Install Python ML Dependencies (One Click)

Open **Settings (gear icon) → Runtime Dependencies → Install Required Dependencies** (or **Check** / **Update** anytime to keep packages current).
ligma creates an isolated `.venv/` (repo-local when running from a checkout, or in your OS app-data folder for packaged builds), detects CUDA (Linux & Windows) / ROCm (Linux) / Apple Silicon MPS, and installs PyTorch, `torchaudio`, `diffusers`, `transformers`, `accelerate`, `peft`, Pillow, `gguf`, OpenCV, `imageio`, `imageio-ffmpeg`, `av`, `ftfy`, `soundfile`, `scipy`, `torchsde`, `bitsandbytes`, and optional `--no-deps` `mmaudio` automatically.

---

## LAN Desktop-to-Laptop Workflow

Run heavy models on your GPU desktop while editing projects from a laptop:

1. **On your GPU Desktop:** Open **Settings → Client / Server Networking**, toggle **Enable LAN Server** on (default TCP `47820`, UDP discovery `47821`), copy the auto-generated **Access Token**, and click **Initialize LAN** to verify your LAN IP and firewall rules.
2. **On your Laptop:** Open **Settings → Client / Server Networking**, click **Scan Local Network** (or enter `<desktop-ip>:47820`), paste the server's **Access Token**, and click **Connect**.
3. **In your Project's `System Config`:** Set **Execution Target → Run On** to your connected desktop server.

Title-bar hardware/dependency status, preflight checks, `Auto-Adjust & Run`, and installed model dropdowns automatically reflect the connected server. Queued batches stream `.ligma-bundle` payloads back and forth with automatic reconnection across network interruptions, sync generated reference descriptions and expanded prompts back into your local project, and show live `[LOCAL]`, `[FROM: <client>]`, and `[SERVER: <host>]` jobs in the **Working Queue**.

---

## Troubleshooting & FAQ

<details>
<summary><strong>Common Questions (Gated Models, VRAM Offload, Linux Display, LAN Firewalls)</strong></summary>
<br />

- **Gated Hugging Face models (e.g. Ideogram 4.6, FLUX.2):** Accept the model license on huggingface.co, then sign in via the **HF** sidebar drawer using a Fine-Grained Read token (stored securely in your OS keychain).
- **Running on 12–16 GB VRAM GPUs:** Keep **Offload Mode** set to *Sequential CPU Offload* or *Group Leaf Offload* in `System Config`, and enable *4-bit NF4* quantization for Ideogram 4.6. The Queue Preflight modal flags unsafe combinations automatically before launch.
- **Linux windowed startup error (`libxkbcommon` / `wayland`):** Install the runtime libraries (`libxkbcommon` and `wayland`); headless `--snap` and `--tree` runs require no display server.
- **LAN server not discovered automatically:** Verify both machines are on the same subnet and that TCP `47820` + UDP `47821` are open, or add `<server-ip>:47820` manually in Settings → Client / Server Networking.

</details>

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

See [`docs/architecture.md`](docs/architecture.md) for the full module map and data flow, and [`CHANGELOG.md`](CHANGELOG.md) for recent changes.

---

## Roadmap

- Additional image & video diffusion adapters (LoRA stacking, ControlNet/IP-Adapter workflows)
- Multi-worker / multi-GPU scheduling on LAN server nodes
- Signed & notarized macOS/Windows installers via GitHub Releases

---

## Contributing

Contributions, bug reports, and feature ideas are welcome! Please read [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) before opening a pull request. Security issues can be reported privately following [`SECURITY.md`](SECURITY.md).

## License

Licensed under the [MIT License](LICENSE) — Copyright © 2026 Patrick Collins.
