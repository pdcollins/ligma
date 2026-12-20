# Changelog

All notable changes to **ligma** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **New-User Experience Improvements:**
  - **Hardware-Aware Suggested Models (Hugging Face Drawer):** Added a compact `Suggested Models` section between `Search & Download` and `Downloaded Models` (`None` by default, with `Auto` hardware detection and manual VRAM tier pills) recommending curated open-weight, ungated image and text GGUF models that require no Hugging Face login.
  - **Markdown Rendering in Built-in Knowledge Base:** Replaced raw plain-text rendering in the in-app Knowledge Base with styled Markdown (`**bold**`, `*italic*`, inline monospace `` `code` `` pills, hanging-indent bullet/nested/numbered lists, headings, and fenced code blocks).
- **Expanded Hugging Face Image & Video Model Support (11 New Adapters):** Added full end-to-end support (Python `diffusers` adapters, Rust `ModelAdapter` auto-inference, model-aware resolution/step/guidance/frame presets, img2img `strength` slider, VRAM preflight & auto-adjust rules, HF cache categorization, Phase 0 Vision I2T & Phase 1 Local LLM prompt-expansion guides, and Knowledge Base docs) for:
  - **Image:** `FLUX.1` (`dev` / `schnell` / `Kontext-dev`), `FLUX.2-dev` (`4-bit NF4`), `Stable Diffusion XL` (`SDXL` + community fine-tunes), `Stable Diffusion 3.5` (`Large` / `Large-Turbo` / `Medium`), `Stable Diffusion 1.5`, `Z-Image` / `Z-Image-Turbo`, `Qwen-Image` / `Qwen-Image-2.1`, and `HiDream-I1` (`Full` / `Dev` / `Fast`).
  - **Video:** `Lightricks LTX-2 / 2.3 / 2.5` (including native synchronized video + stereo audio MP4 export and `8n+1` frame alignment) & `LTX-Video`, `Tencent HunyuanVideo-1.5` & `HunyuanVideo`, and `CogVideoX` / `CogVideoX1.5`.
- **Native Rust GPU Studio (`rune`)** with `#![forbid(unsafe_code)]`, dark/light themes, resizable panes, interactive preview zoom/pan (`100%`–`600%`), and in-pane video playback/scrubbing.
- **Composable Work Item DAGs & Portable Projects (`project.json` v3)** supporting `FLUX.2-klein`, `Ideogram 4.6` (natural language + structured `0–1000` bbox JSON), `Qwen-Image-Edit` (GGUF), `Wan 2.2` / `Wan 2.1` video (`TI2V-5B`, `I2V-A14B`, FLF2V), and lossless FFmpeg clip concatenation.
- **3-Phase Local LLM Pipeline** (`Phase 0 Vision I2T` with automatic `*mmproj*.gguf` detection → `Phase 1 Prompt & Negative Prompt Expansion` with embedded model guides → `Phase 2 Diffusion`), strict single-task GPU mutual exclusion, on-demand Generate/Expand actions, and content-hashed implicit skip caching.
- **Retained Output History & Provenance Restore** with immutable UUID output snapshots (`Restore Entire Chain` or `Restore Single Work Item`), per-reference text descriptions, and live GPU/VRAM/RAM/CPU resource monitoring.
- **LAN Client / Server Offloading** with UDP auto-discovery, pure-Rust HTTP/1.1 API, checksummed `.ligma-bundle` job streaming, shared `[LOCAL]` + `[REMOTE]` Working Queue, resilient reconnect with exponential backoff for long renders, and client sync of remote-generated reference descriptions and expanded prompts.
- **Hugging Face Manager & Welcome Tour** with OS keychain token auth, Hub search, cancellable downloads, symlink-aware cache cleanup, hardware/VRAM preflight checks, one-click `.venv` dependency installation, searchable in-app Knowledge Base, and a 5-step onboarding tour.
- **Cross-Platform CI, Security Hardening & Automated Release Packaging** across Linux, macOS, and Windows (least-privilege `permissions: contents: read`, PR concurrency cancellation, weekly RustSec `cargo-audit` workflow, and `.github/CODEOWNERS`).
