# ligma Architecture

Native Rust GPU-rendered desktop application (built with [Rune](https://github.com/anomalyco/rune)) orchestrating local PyTorch/`diffusers` image, video & audio generation, native hardware-accelerated MP4/audio preview playback, optional local Vision I2T and prompt-expansion LLMs (`llama-server`), portable `.ligma-bundle` archives, and authenticated LAN client/server offloading.

## System Overview

```text
+----------------------------------+     JSONL / stdio      +-----------------------------------+
|  ligma (Rust + Rune GPU UI)      | <--------------------> |  Python Worker (worker/main.py)   |
|  - Workspace Tree + Simple/JSON  |   commands: run_item,  |  - Isolated JSONL fd 1 + PyTorch  |
|  - DAG Queue & Working Queue     |     cancel, unload,    |  - FLUX.3/2/1, SDXL/3.5/1.5, Z-Img|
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
| macOS (Apple Silicon) | Native Metal + AppKit (`dev.pdcollins.ligma`) | PyTorch `mps` (`bfloat16`/`float16` + unified-memory `StagedUnload`) & native **MLX** (`mflux`, `mlx-video`, `mlx-audio`, `SeedVR2`) |
| Linux (Arch / Ubuntu / Fedora) | Vulkan (Wayland/X11) + CPU fallback | PyTorch `cuda` (NVIDIA) or `rocm` (AMD) |
| Windows (x86_64) | Win32 + GPU / CPU fallback | PyTorch `cuda` (NVIDIA `cu126` wheels) |

## Core Rust Modules (`src/`)

- `main.rs` & `app/` (`events.rs`, `queue_events.rs`, `execution.rs`, `hf.rs`, `networking.rs`, `preview.rs`, `state.rs`, `workspace.rs`, `tests.rs`) — Application state, event loop, top-down modal `Escape` & `Ctrl+S` handling, project-scoped event isolation, queue event reduction, background task orchestration, and unit tests.
- `models.rs` — Unified authoritative model & LoRA compatibility registry: repo-ID & Diffusers/Transformers pipeline-class detection, LoRA base-model/sub-variant matching (`FLUX.2-klein 9B` vs `4B`, `Wan 2.2 5B` vs `14B`, `SD 3.5 Medium` vs `Large`), spatial (`16`/`32` px) & temporal (`4n+1`/`8n+1`/`17n+5`) grid snapping, and model dropdown tooltips.
- `ui/` — Rune UI views:
  - `workspace/` (`mod.rs`, `tree/` [`mod.rs`, `work_items.rs`, `folders.rs`, `assets_outputs.rs`], `system_form.rs`, `tuning_form.rs`, `lora_train_form.rs`, `character_form.rs`, `story_form.rs`, `post_process_form.rs`, `concat_form.rs`, `audio_form.rs`, `editor.rs`) — Split project tree with collapsible Video `Audio` sub-section, `POST` badge & standalone Video Post-Process mode (`ModelAdapter::VideoPostProcess`), `LORA` badge & generalized `+ LoRA` training form (`WorkItemKind::LoraTrain`), `CHAR` badge & Character Consistency & LoRA Dataset Studio (`WorkItemKind::CharacterDataset`, 6 canonical Stage 1 anchors including right-facing 3/4 & profile), `STORY` badge & Story Director Studio (`WorkItemKind::Story`, multi-paragraph prose -> 1:1 Character synthesis + editable Hero portrait prompt), recursive collapsible virtual folders and in-section drag-and-drop / `Shift+Up`/`Shift+Down` reordering for `ASSETS` and `OUTPUTS`, editable virtual display names (`F2` / double-click / context menu), inline `Restore` buttons, per-input Role switching & reordering, and Simple/Advanced forms.
  - `preview.rs` — Interactive zoom/pan image preview, native hardware-accelerated MP4 video & audio player (`rune::Player`, self-healing player recovery + transient retry + **Retry Preview**), 3-section per-item Working Queue (`IN PROGRESS` with **`Kill Item`** + **`Stop All`** for multi-item batches, `QUEUED` [submitted in-flight items with per-item `x` cancel + staged `Next Batch` with `-` removal and Batching/Continuous mode badge], and `COMPLETED` with click-to-preview, inline `View`/`Export` error actions, and mid-run `Clear Done`), and 2×2 GPU/VRAM/RAM/CPU telemetry bar.
  - `settings.rs`, `hf_drawer.rs`, `projects.rs`, `modals/` (`mod.rs`, `confirm.rs`, `context_menu.rs`, `workflows.rs`, `tour.rs`), `help.rs`, `widgets.rs` (`AppConfig::queue_behavior` Batching vs. Continuous toggle in `config.rs` / `settings.rs`).
- `project/` (`mod.rs`, `config.rs`, `concat.rs`, `character_dataset.rs`, `story.rs`, `lora_train.rs`, `paths.rs`, `post_process.rs`, `provenance.rs`, `section_tree.rs`, `work_item.rs`, `tests.rs`) — Portable `project.json` (v6) schema: `SystemConfig` (with `sanitize_untrusted_binaries()`), `WorkItem` (with `select_model`, `swap_inputs`, `set_input_role`, `VideoPostProcessConfig`, `ConcatConfig`, `LoraTrainConfig` & quick-start presets, `CharacterDatasetConfig` 2-stage 6-anchor & shot matrix, `StoryConfig` 1:1 prose -> Character synthesis), `QueuedWorkItem` immutable snapshots (with frozen `upstream_snapshots`, `linked_queue_deps` & `character_shot_id`), `VideoAudioConfig`, `WorkInput` chaining (including `InputRole::Anchor`, `InputRole::TrainingSample` & `InputRole::Lora`), content-hashed prompt/reference skip fingerprints (shared `FNV1A_64` helpers), recursive virtual folder & custom ordering trees (`SectionTree` for `assets_tree` / `outputs_tree`), editable virtual display names (`OutputRecord.display_name` + `assets_tree.display_names`), normalized non-compounding copy/restore/variation naming (`strip_auto_name_suffixes`, UUID output paths), eager immutable `.provenance/` reference snapshots + unified garbage collection across live work items, queued items, and retained `OutputRecord`s, smart upstream deletion (preserving generated outputs vs. cascade-confirming ungenerated chains), asset import, and work item restoration.
- `queue.rs` — Topological DAG planner with cycle detection, immutable `QueuedWorkItem` batch planning (`plan_queued_items_with_history`) with cross-batch output linking, `QueueError::MissingOutputRecord`, unchanged-output skipping (including Vision LLM & Local LLM state), and model-locality ordering for pipeline reuse.
- `worker.rs`, `character_score.rs` & `worker/` (`adapters/`, `character/`, `lora_train/`, `postprocess/`) — Orphan-safe subprocess manager with per-item `QueueCancelControl` kill/skip, Linux child `oom_score_adj` (`+500`) isolation & proactive `/proc` host-RAM OOM watchdog, single persistent execution thread + Linux `malloc_trim(0)` inter-item cleanup + zero-copy `low_cpu_mem_usage=True` group offloading + dtype/hook-preserving `switch_pipeline_class`, JSONL event streaming (supporting multi-image batch `extra_output_paths`), crash respawn, DAG-aware continue-on-failure, lightweight CPU character consistency scoring (`worker/character/identity.py` via OpenCV YuNet 5-point yaw estimation + SFace ONNX or optional ArcFace R50 ONNX cosine similarity + dHash deduplication, `face_polish.py` CodeFormer/GFPGAN small-face polish, and `sheet_split.py` 2×2 turnaround grid splitting), 3-phase PEFT LoRA training (`worker/lora_train/{flux2_klein,flux1,dit_extra,sdxl,dataset}.py` across FLUX.2-klein, FLUX.1, Z-Image, Qwen-Image, and SDXL), optional Diffusers IP-Adapter FaceID conditioning (`maybe_load_ip_adapter`), streaming Video Post-Processing (`spandrel` SR, SeedVR2/FlashVSR temporal diffusion VSR, pure-PyTorch RIFE v4.x, OpenCV YuNet + CodeFormer/GFPGAN face restoration, optical-flow stabilization, single-pass FFmpeg polish/encoding), and atomic temp-file + `os.replace` MP4 video exports (`export_to_video_atomic`, `mux_video_and_audio`, `video_concat`, LTX-2 `encode_video`).
- `prompt_expand/` (`mod.rs`, `guides.rs`, `ideogram_json.rs`, `server.rs`, `story.rs`, `vision.rs`) — Phase 0 (Vision I2T with recursive `*mmproj*.gguf` lookup & 1024px image downscaling), Phase 1 (encoder-aligned primary + audio prompt expansion with canonical-key-order Ideogram T2I/Edit structs, `response_format` JSON Schema grammar + 400 fallback, `<think>` / CoT sanitization, and upstream Clip N continuity), and two-pass Story Director -> Character Dataset synthesis (`story.rs`, also offloaded over LAN via `POST /api/v1/story-character`).
- `hardware.rs` & `deps.rs` — Cross-platform GPU/VRAM/CPU/RAM detection & live usage sampling, `GPU_CATALOG`, queue preflight compatibility validator (required inputs, packages, grid alignment, incomplete cache, Vision `mmproj`), and one-click `.venv` installer/updater (repo-local `./.venv` or OS app-data fallback for packaged apps).
- `hf/` (`auth.rs`, `cache.rs`, `hub.rs`, `suggested.rs`, `variants.rs`) — System keychain OAuth 2.0 (PKCE) & token auth (`rune::credentials`), symlink-aware HF cache scanner with LoRA metadata detection (`README.md` YAML frontmatter, `adapter_config.json`, `.ligma-lora-meta.json`, `.safetensors` headers), per-variant GGUF sizing, missing-shard detection, `.incomplete` blob pruning, and single-variant deletion, Hub model & LoRA search (`filter=lora&cardData=true`) with URL/`org/repo` exact resolution and `Supported only` filter, pre-download file-tree Variant Inspector (multi-shard GGUF grouping, per-`.safetensors` LoRA files, bit-depth buckets, Vision `mmproj` toggle, Diffusers precision/format profiles, hardware fit badges & auto-recommendations), hardware-tiered `SuggestedModel` catalog, and cancellable targeted downloads (`hf download` CLI + byte-weighted HTTP fallback).
- `bundle.rs` — Checksummed pure-Rust `.ligma-bundle` V1 binary wire format (`LIGMA_BUNDLE_V1` magic + length-prefixed JSON manifest + framed file payloads, bounded 2 GiB cumulative extraction cap, strict relative path validation, and atomic temp+rename writes).
- `coordinator.rs` & `network/` (`mod.rs`, `protocol.rs`, `lan_diag.rs`, `server.rs`, `client.rs`) — Serialized local + remote `JobCoordinator` (per-item `QueuedJobItemSummary` state tracking, `cancel_job_item` per-item kill/skip, `begin_remote_llm_task` + RAII `RemoteLlmJobGuard` + `active_llm_task` condvar serialization so remote `[LLM]`/`[VLM]` prompt expansion and Vision I2T tasks appear in the server Working Queue with Cancel and never collide in VRAM), pure-Rust HTTP/1.1 LAN API server (`0.0.0.0:47820`, including `POST /api/v1/jobs/{id}/items/{item_id}/cancel`, bounded 8 concurrent connections, constant-time `Authorization: Bearer <token>` auth, untrusted binary/arg stripping), UDP auto-discovery (`47821`), firewall/LAN setup helper, silent background LAN auto-reconnect & health monitor (2s offline / 15s connected + DHCP beacon fallback), and reconnect-resilient multi-job pipelining client runner (multi-job `.ligma-remote-job.json`, immediate Continuous streaming with deferred chaining).
- `docs_kb.rs` — Tokenized multi-word searchable, cross-linked in-app Knowledge Base wiki.
- `scenes.rs` — Synthetic headless snapshot scenes (`--snap` / `--tree`) for automated regression testing and README media generation.

## Key Engineering Rules

- Never run Python, model loads, HTTP, or blocking file I/O on the Rune UI thread.
- Keep `unsafe` forbidden across the entire Rust crate (`#![forbid(unsafe_code)]`).
- Keep UI state transitions testable via `rune::Runtime` and verifiable with headless `--snap` / `--tree`.
