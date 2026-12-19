# Changelog

All notable changes to **ligma** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Native Rust GPU Studio (`rune`)** with `#![forbid(unsafe_code)]`, dark/light themes, resizable panes, interactive preview zoom/pan (`100%`–`600%`), and in-pane video playback/scrubbing.
- **Composable Work Item DAGs & Portable Projects (`project.json` v3)** supporting `FLUX.2-klein`, `Ideogram 4.6` (natural language + structured `0–1000` bbox JSON), `Qwen-Image-Edit` (GGUF), `Wan 2.2` / `Wan 2.1` video (`TI2V-5B`, `I2V-A14B`, FLF2V), and lossless FFmpeg clip concatenation.
- **3-Phase Local LLM Pipeline** (`Phase 0 Vision I2T` with automatic `*mmproj*.gguf` detection → `Phase 1 Prompt & Negative Prompt Expansion` with embedded model guides → `Phase 2 Diffusion`), strict single-task GPU mutual exclusion, on-demand Generate/Expand actions, and content-hashed implicit skip caching.
- **Retained Output History & Provenance Restore** with immutable UUID output snapshots (`Restore Entire Chain` or `Restore Single Work Item`), per-reference text descriptions, and live GPU/VRAM/RAM/CPU resource monitoring.
- **LAN Client / Server Offloading** with UDP auto-discovery, pure-Rust HTTP/1.1 API, checksummed `.ligma-bundle` job streaming, shared `[LOCAL]` + `[REMOTE]` Working Queue, resilient reconnect with exponential backoff for long renders, and client sync of remote-generated reference descriptions and expanded prompts.
- **Hugging Face Manager & Welcome Tour** with OS keychain token auth, Hub search, cancellable downloads, symlink-aware cache cleanup, hardware/VRAM preflight checks, one-click `.venv` dependency installation, searchable in-app Knowledge Base, and a 5-step onboarding tour.
- **Cross-Platform CI & Automated Release Packaging** across Linux, macOS, and Windows.
