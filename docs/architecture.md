# ligma Architecture

Native Rust GPU-rendered desktop application (built with [Rune](https://github.com/anomalyco/rune)) orchestrating local PyTorch/`diffusers` image, video & audio generation, native hardware-accelerated MP4/audio preview playback, optional local Vision I2T and prompt-expansion LLMs (`llama-server`), portable `.ligma-bundle` archives, and LAN client/server offloading.

## System Overview

```text
+----------------------------------+     JSONL / stdio      +-----------------------------------+
|  ligma (Rust + Rune GPU UI)      | <--------------------> |  Python Worker (worker/main.py)   |
|  - Workspace Tree + Simple/JSON  |   commands: run_item   |  - PyTorch + diffusers + GGUF     |
|  - DAG Queue & Working Queue     |   events: status,      |  - FLUX.2/1, SDXL/3.5/1.5, Z-Image|
|  - Hardware & Preflight Checks   |     progress, done,    |    Qwen, Ideogram, HiDream, Wan,  |
|  - Output History & Previews     |     error (traceback)  |    LTX, HunyuanVideo, CogVideoX   |
|  - Native MP4 & Audio Player     |                        |  - Audio: Stable Audio, AudioLDM2,|
|  - Live GPU/VRAM/RAM/CPU Monitor |                        |    MusicGen, MMAudio, Foley, Bark |
|  - Welcome Tour & Knowledge Base |                        |  - FFmpeg Video+Audio Muxing      |
+-----------------+----------------+                        +-----------------------------------+
                  |  Phase 0 & Phase 1 (optional, sequential GPU mutual exclusion)
                  +-------------------------> +-----------------------------------+
                  |  HTTP /v1/chat/completions|  llama-server (local GGUF LLM)    |
                  |                           |  - Phase 0: Vision I2T (*mmproj*) |
                  |                           |  - Phase 1: Prompt Expansion      |
                  |                           |  Unloads before diffusion starts. |
                  |                           +-----------------------------------+
                  |  Optional LAN Mode (HTTP/1.1 :47820 + UDP :47821)
                  +-------------------------> Remote ligma Server (GPU Desktop)
                     Streams .ligma-bundle jobs, syncs expanded prompts & downloads outputs
```

## Platform Targets

| Platform | UI Backend (Rune) | ML Backend (Python Worker) |
| --- | --- | --- |
| macOS (Apple Silicon) | Native Metal + AppKit | PyTorch `mps` (`bfloat16` / `float16`) |
| Linux (Arch / Ubuntu / Fedora) | Vulkan (Wayland/X11) + CPU fallback | PyTorch `cuda` (NVIDIA) or `rocm` (AMD) |
| Windows (x86_64) | Win32 + GPU / CPU fallback | PyTorch `cuda` (NVIDIA) |

## Core Rust Modules (`src/`)

- `main.rs` & `app/` — Application state, event loop, background task orchestration, and unit tests.
- `ui/` — Rune UI views: `workspace.rs` (split tree with collapsible Video `Audio` sub-section + Simple/Advanced tuning), `preview.rs` (zoom/pan image preview, native hardware-accelerated MP4 video & audio player via `rune::Player` with scrub/frame-step/loop/mute/volume, Working Queue & live resource monitor), `settings.rs`, `hf_drawer.rs`, `projects.rs`, `modals.rs` (Welcome Tour, preflight, dialogs), `help.rs`, and `widgets.rs`.
- `project.rs` — Portable `project.json` (v5) schema: `SystemConfig`, `WorkItem`, `VideoAudioConfig` (per-video audio prompts/tuning/references/mix mode), `WorkInput` chaining, content-hashed prompt/reference skip fingerprints, retained `OutputRecord` snapshots, asset import, and work item restoration.
- `queue.rs` — Topological DAG planner with cycle detection, unchanged-output skipping, and model-locality ordering for pipeline reuse.
- `worker.rs` — Orphan-safe subprocess manager, JSONL event streaming, crash respawn, and DAG-aware continue-on-failure.
- `prompt_expand.rs` — Phase 0 (Vision I2T) and Phase 1 (Prompt Expansion) `llama-server` lifecycle with binary-embedded model prompting guides (`include_str!`), `<think>` stripping, Ideogram JSON validation, and implicit skip caching.
- `hardware.rs` & `deps.rs` — Cross-platform GPU/VRAM/CPU/RAM detection & live usage sampling, `GPU_CATALOG`, queue preflight compatibility validator, and one-click `.venv`/PyTorch/Diffusers/FFmpeg installer.
- `hf/` — System keychain token auth (`rune::credentials`), symlink-aware HF cache scanner & blob pruner, Hub search, and cancellable downloads.
- `bundle.rs` — Checksummed pure-Rust `.ligma-bundle` archive pack/unpack for full projects and minimal LAN jobs.
- `network.rs` — Pure-Rust LAN HTTP/1.1 API server, UDP auto-discovery, firewall/LAN setup helper, serialized local+remote `JobCoordinator`, on-demand remote Vision/LLM endpoints, and reconnect-resilient streaming client runner.
- `docs_kb.rs` — Searchable, cross-linked in-app Knowledge Base wiki.
- `scenes.rs` — Synthetic headless snapshot scenes (`--snap` / `--tree`) for automated regression testing and README media generation.

## Key Engineering Rules

- Never run Python, model loads, HTTP, or blocking file I/O on the Rune UI thread.
- Keep `unsafe` forbidden across the entire Rust crate (`#![forbid(unsafe_code)]`).
- Keep UI state transitions testable via `rune::Runtime` and verifiable with headless `--snap` / `--tree`.
