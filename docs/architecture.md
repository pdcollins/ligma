# ligma Architecture

Native Rust GPU-rendered desktop application (built with [Rune](https://github.com/anomalyco/rune)) orchestrating local PyTorch/`diffusers` image, video & audio generation, native hardware-accelerated MP4/audio preview playback, optional local Vision I2T and prompt-expansion LLMs (`llama-server`), portable `.ligma-bundle` archives, and authenticated LAN client/server offloading.

## System Overview

```text
+----------------------------------+     JSONL / stdio      +-----------------------------------+
|  ligma (Rust + Rune GPU UI)      | <--------------------> |  Python Worker (worker/main.py)   |
|  - Workspace Tree + Simple/JSON  |   commands: run_item,  |  - Isolated JSONL fd 1 + PyTorch  |
|  - DAG Queue & Working Queue     |     cancel, unload,    |  - FLUX.2/1, SDXL/3.5/1.5, Z-Image|
|  - Hardware & Preflight Checks   |     shutdown           |    Qwen, Ideogram, HiDream, Wan,  |
|  - Output History & Previews     |   events: status,      |    MiniMax-H3, LTX-2, HunyuanVid, |
|  - Native MP4 & Audio Player     |     progress, done,    |    CogVideoX                      |
|  - 2x2 GPU/VRAM/RAM/CPU Monitor  |     cancelled, error   |  - Audio: Stable Audio, AudioLDM2,|
|  - Welcome Tour & Knowledge Base |                        |    MusicGen, MMAudio, Foley,      |
+-----------------+----------------+                        |    TangoFlux, Bark + FFmpeg Mux   |
                  |                                         +-----------------------------------+
                  |  Phase 0 & Phase 1 (optional, sequential GPU mutual exclusion)
                  +-------------------------> +-----------------------------------+
                  |  HTTP /v1/chat/completions|  llama-server (local GGUF LLM)    |
                  |  (JSON Schema grammar)    |  - Phase 0: Vision I2T (*mmproj*) |
                  |                           |  - Phase 1: Prompt & Audio Expand |
                  |                           |  Unloads before diffusion starts. |
                  |                           +-----------------------------------+
                  |  Optional LAN Mode (HTTP/1.1 :47820 + Bearer Auth + UDP :47821)
                  +-------------------------> Remote ligma Server (GPU Desktop)
                     Streams .ligma-bundle jobs, syncs expanded prompts & downloads outputs
                     (.ligma-remote-job.json enables automatic reconnect after restart/sleep)
```

## Platform Targets

| Platform | UI Backend (Rune) | ML Backend (Python Worker) |
| --- | --- | --- |
| macOS (Apple Silicon) | Native Metal + AppKit (`dev.pdcollins.ligma`) | PyTorch `mps` (`bfloat16` / `float16`) |
| Linux (Arch / Ubuntu / Fedora) | Vulkan (Wayland/X11) + CPU fallback | PyTorch `cuda` (NVIDIA) or `rocm` (AMD) |
| Windows (x86_64) | Win32 + GPU / CPU fallback | PyTorch `cuda` (NVIDIA `cu126` wheels) |

## Core Rust Modules (`src/`)

- `main.rs` & `app/` — Application state, event loop, top-down modal `Escape` & `Ctrl+S` handling, project-scoped event isolation, background task orchestration, and unit tests.
- `models.rs` — Unified authoritative model registry: repo-ID & Diffusers/Transformers pipeline-class detection, spatial (`16`/`32` px) & temporal (`4n+1`/`8n+1`/`17n+5`) grid snapping, and model dropdown tooltips.
- `ui/` — Rune UI views:
  - `workspace/` (`mod.rs`, `tree.rs`, `system_form.rs`, `tuning_form.rs`, `audio_form.rs`, `editor.rs`) — Split project tree with collapsible Video `Audio` sub-section, inline `Restore` buttons, per-input Role switching & reordering, and Simple/Advanced forms.
  - `preview.rs` — Interactive zoom/pan image preview, native hardware-accelerated MP4 video & audio player (`rune::Player`), Working Queue (`[LOCAL]`, `[FROM: <client>]`, `[SERVER: <host>]`, pending immutable `QueuedWorkItem` list with `-` removal and Batching/Continuous mode indicator, `Retry Failed`, on-demand LLM task indicator), and 2×2 GPU/VRAM/RAM/CPU telemetry bar.
  - `settings.rs`, `hf_drawer.rs`, `projects.rs`, `modals.rs`, `help.rs`, `widgets.rs` (`AppConfig::queue_behavior` Batching vs. Continuous toggle in `config.rs` / `settings.rs`).
- `project.rs` — Portable `project.json` (v5) schema: `SystemConfig` (with `sanitize_untrusted_binaries()`), `WorkItem` (with `select_model`, `swap_inputs`, `set_input_role`), `QueuedWorkItem` immutable snapshots (with frozen `upstream_snapshots` & `linked_queue_deps`), `VideoAudioConfig`, `WorkInput` chaining, content-hashed prompt/reference skip fingerprints, eager immutable `.provenance/` reference snapshots + unified garbage collection across live work items, queued items, and retained `OutputRecord`s, smart upstream deletion (preserving generated outputs vs. cascade-confirming ungenerated chains), asset import, and work item restoration.
- `queue.rs` — Topological DAG planner with cycle detection, immutable `QueuedWorkItem` batch planning (`plan_queued_items_with_history`) with cross-batch output linking, `QueueError::MissingOutputRecord`, unchanged-output skipping (including Vision LLM & Local LLM state), and model-locality ordering for pipeline reuse.
- `worker.rs` — Orphan-safe subprocess manager, JSONL event streaming (supporting multi-image batch `extra_output_paths`), crash respawn, and DAG-aware continue-on-failure.
- `prompt_expand/` (`mod.rs`, `guides.rs`, `ideogram_json.rs`, `server.rs`, `vision.rs`) — Phase 0 (Vision I2T with recursive `*mmproj*.gguf` lookup & 1024px image downscaling) and Phase 1 (encoder-aligned primary + audio prompt expansion with canonical-key-order Ideogram T2I/Edit structs, `response_format` JSON Schema grammar + 400 fallback, `<think>` / CoT sanitization, and upstream Clip N continuity).
- `hardware.rs` & `deps.rs` — Cross-platform GPU/VRAM/CPU/RAM detection & live usage sampling, `GPU_CATALOG`, queue preflight compatibility validator (required inputs, packages, grid alignment, incomplete cache, Vision `mmproj`), and one-click `.venv` installer/updater (repo-local `./.venv` or OS app-data fallback for packaged apps).
- `hf/` — System keychain token auth (`rune::credentials`), symlink-aware HF cache scanner & `.incomplete` blob pruner, Hub search with `Supported only` filter, hardware-tiered `SuggestedModel` catalog (Image, Video, Audio, Text LLM, Vision I2T), and cancellable downloads with HTTP fallback.
- `bundle.rs` — Checksummed pure-Rust `.ligma-bundle` V1 binary wire format (`LIGMA_BUNDLE_V1` magic + length-prefixed JSON manifest + framed file payloads, bounded 2 GiB cumulative extraction cap, strict relative path validation, and atomic temp+rename writes).
- `coordinator.rs` & `network/` (`mod.rs`, `protocol.rs`, `lan_diag.rs`, `server.rs`, `client.rs`) — Serialized local + remote `JobCoordinator` (with GPU mutex for remote Vision/LLM RPCs), pure-Rust HTTP/1.1 LAN API server (`0.0.0.0:47820`, bounded 8 concurrent connections, constant-time `Authorization: Bearer <token>` auth, untrusted binary/arg stripping), UDP auto-discovery (`47821`), firewall/LAN setup helper, silent background LAN auto-reconnect & health monitor (2s offline / 15s connected + DHCP beacon fallback), and reconnect-resilient multi-job pipelining client runner (multi-job `.ligma-remote-job.json`, immediate Continuous streaming with deferred chaining).
- `docs_kb.rs` — Tokenized multi-word searchable, cross-linked in-app Knowledge Base wiki.
- `scenes.rs` — Synthetic headless snapshot scenes (`--snap` / `--tree`) for automated regression testing and README media generation.

## Key Engineering Rules

- Never run Python, model loads, HTTP, or blocking file I/O on the Rune UI thread.
- Keep `unsafe` forbidden across the entire Rust crate (`#![forbid(unsafe_code)]`).
- Keep UI state transitions testable via `rune::Runtime` and verifiable with headless `--snap` / `--tree`.
