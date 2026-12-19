# ligma Architecture

Native Rust GPU-rendered desktop application (built with [Rune](https://github.com/anomalyco/rune)) orchestrating local PyTorch/`diffusers` image & video generation, optional local LLM prompt expansion (`llama-server`), portable `.ligma-bundle` archives, and LAN client/server offloading.

## System Overview

```text
+----------------------------------+     JSONL / stdio      +-----------------------------------+
|  ligma (Rust + Rune GPU UI)      | <--------------------> |  Python Worker (worker/main.py)   |
|  - Workspace Tree + Simple/JSON  |   commands: run_item   |  - PyTorch + diffusers + GGUF     |
|  - DAG Queue & Working Queue     |   events: status,      |  - FLUX.2, Ideogram 4.6, Qwen,    |
|  - Hardware & Preflight Checks   |     progress, done,    |    Wan 2.2, ffmpeg concat, mock   |
|  - Output History & Previews     |     error (traceback)  |  - Orphan-safe parent watchdog    |
|  - Built-in Knowledge Base Wiki  |                        +-----------------------------------+
+-----------------+----------------+
                  |  Phase 1 (optional)       +-----------------------------------+
                  +-------------------------> |  llama-server (local GGUF LLM)    |
                  |  HTTP /v1/chat/completions|  Expands prompts using embedded   |
                  |                           |  guides, then shuts down to free  |
                  |                           |  VRAM before diffusion loads.     |
                  |                           +-----------------------------------+
                  |  Optional LAN Mode
                  |  HTTP/1.1 :47820 + UDP :47821
                  +-------------------------> Remote ligma Server (GPU Desktop)
                     Streams .ligma-bundle job payloads & downloads retained outputs
```

## Platform Targets

| Platform | UI Backend (Rune) | ML Backend (Python Worker) |
| --- | --- | --- |
| macOS (Apple Silicon) | Native Metal + AppKit | PyTorch `mps` (`bfloat16` / `float16`) |
| Linux (Arch / Ubuntu / etc.) | Vulkan (Wayland/X11) + CPU fallback | PyTorch `cuda` (NVIDIA) or `rocm` (AMD) |

## Core Rust Modules (`src/`)

- `project.rs` — Portable `project.json` (v3) schema: `SystemConfig`, `WorkItem`, `WorkInput` chaining, retained `OutputRecord` snapshots, asset import, and work item restoration.
- `queue.rs` — Topological DAG planner with cycle detection and model-locality ordering for pipeline reuse.
- `worker.rs` — Orphan-safe subprocess manager, JSONL event streaming, crash respawn, and DAG-aware continue-on-failure.
- `prompt_expand.rs` — Phase 1 `llama-server` lifecycle with binary-embedded model prompting guides (`include_str!`), `<think>` stripping, and Ideogram JSON validation.
- `hardware.rs` & `deps.rs` — Cross-platform GPU/VRAM detection, `GPU_CATALOG`, queue preflight compatibility validator, and one-click `.venv`/PyTorch/Diffusers/FFmpeg installer.
- `hf/` — System keychain token auth (`rune::credentials`), symlink-aware HF cache scanner & blob pruner, Hub search, and cancellable downloads.
- `bundle.rs` — Checksummed pure-Rust `.ligma-bundle` archive pack/unpack for full projects and minimal LAN jobs.
- `network.rs` — Pure-Rust LAN HTTP/1.1 API server, UDP auto-discovery, firewall/LAN setup helper, serialized local+remote `JobCoordinator`, and streaming client runner.
- `docs_kb.rs` — Searchable, cross-linked in-app Knowledge Base wiki.

## Key Engineering Rules

- Never run Python, model loads, HTTP, or blocking file I/O on the Rune UI thread.
- Keep `unsafe` forbidden across the entire Rust crate (`#![forbid(unsafe_code)]`).
- Keep UI state transitions testable via `rune::Runtime` and verifiable with headless `--snap` / `--tree`.
