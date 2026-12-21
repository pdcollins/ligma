# Python Worker Architecture & JSONL Protocol (`worker/`)

Shipped architecture for `ligma`'s isolated PyTorch / `diffusers` / `transformers` worker (`worker/main.py`), supervised by Rust (`src/worker.rs`).

## Virtual Environment & Cross-Platform Resolution

- **Repo checkout (`./worker/main.py` exists):** `.venv/bin/python` (macOS/Linux) or `.venv\Scripts\python.exe` (Windows).
- **Packaged builds:** falls back automatically to OS app-data `.venv` (`~/Library/Application Support/ligma/.venv`, `$XDG_DATA_HOME/ligma/.venv`, `%LOCALAPPDATA%\ligma\.venv`).
- **One-click installer (`src/deps.rs`):** Detects CUDA (Linux & Windows `cu126`), ROCm (Linux), or MPS (Apple Silicon) and installs/updates `torch`, `torchaudio`, `diffusers` (git `main`), `transformers`, `accelerate`, `peft`, `pillow`, `gguf`, `opencv-python`, `imageio`, `imageio-ffmpeg`, `av`, `ftfy`, `bitsandbytes` (Linux & Windows CUDA), `soundfile`, `scipy`, `torchsde`, `librosa`, `einops`, `pyyaml`, `tiktoken`, and optional `--no-deps` `mmaudio`, `hunyuanvideo_foley` (+ `audiotools`), and `tangoflux` (+ `datasets`).

## Stdout Isolation & Orphan Protection

- `init_protocol_stdout()` (`worker/common.py`) duplicates OS fd `1` at startup for exclusive JSONL emission and redirects fd `1` / `sys.stdout` → `sys.stderr`, so stray third-party `print()` or `tqdm` logs never corrupt JSONL framing.
- `emit_event(...)` is guarded by a `threading.Lock`.
- `_install_parent_death_watchdog()` monitors parent PID / `PR_SET_PDEATHSIG` and terminates the worker cleanly if the Rust UI exits unexpectedly. `worker/supervise.py` wraps `llama-server` similarly.

## JSONL Stdio Protocol

Rust spawns `python -u worker/main.py` (`PYTHONUNBUFFERED=1`) and writes newline-delimited JSON commands to `stdin`:

| Command | Payload | Worker Behavior |
| --- | --- | --- |
| `run_item` | `{cmd, project_root, system, item, resolved_inputs, audio_resolved_inputs}` | Loads/reuses pipeline via `PipelineManager`, runs primary adapter, saves output(s), then (if Video + `audio.enabled`) releases video pipeline, probes rendered MP4, runs audio adapter, and muxes WAV+MP4 via FFmpeg. |
| `cancel` | `{cmd: "cancel"}` | Sets cooperative cancellation flag checked inside step callbacks. |
| `unload` | `{cmd: "unload"}` | Releases active pipeline, runs `gc.collect()` + `torch.cuda.empty_cache()` / `torch.mps.empty_cache()`. |
| `shutdown` | `{cmd: "shutdown"}` | Unloads VRAM and exits cleanly. |

Events emitted on protocol fd `1`:
- `{"event": "ready", "torch": "...", "diffusers": "...", "device": "..."}`
- `{"event": "status", "work_item_id": "...", "message": "..."}`
- `{"event": "progress", "work_item_id": "...", "step": 3, "total": 28, "message": "..."}`
- `{"event": "done", "work_item_id": "...", "output_path": "...", "extra_output_paths": [...], "size_bytes": 12345, "elapsed_ms": 4200}`
- `{"event": "cancelled", "work_item_id": "..."}`
- `{"event": "error", "work_item_id": "...", "stage": "...", "summary": "...", "details": "<traceback>"}`

## `PipelineManager` & Adapter Contract (`worker/adapters/`)

Every adapter registered in `worker/adapters/__init__.py` (`ADAPTERS[ModelAdapter::id()]`) exposes:
- `load_pipeline(model_id, system, emit_status, cancel_check)` -> pipeline
- `run_item(pipe, project_root, system, item, resolved_inputs, emit_status, emit_progress, cancel_check)` -> `output_path` or `(output_path, extra_output_paths)`
- Optional `run_audio(pipe, project_root, system, item, video_path, video_meta, audio_inputs, emit_status, emit_progress, cancel_check)` -> `(wav_path, sample_rate)`

Key invariants:
- `PipelineManager._system_signature()` keys on `(adapter, model_id, device, dtype, offload_mode, group_offload_non_blocking, group_offload_use_stream, quantization, bnb_skip_modules, vae_tiling, vae_slicing, gguf_file, lora_weights, loras, scheduler, flow_shift)`.
- `maybe_load_lora(pipe, tuning, system)` supports multi-LoRA stacking (`loras: [{repo_id, weight_name, scale, target}]` + legacy `lora_weights`), auto-detects non-default `.safetensors` filenames in cached HF snapshots, sets per-adapter weights via `set_adapters`, routes dual-transformer Wan 2.2 low-noise weights via `load_into_transformer_2=True`, bakes & unloads unfused LoRAs before fused-QKV LoKr checkpoints, automatically bakes & unloads unquantized `ParameterDict`-backed PEFT adapters (`LoKr`/`LoHa`/`OFT`, with `safe_fusing=True`) before `apply_offload` (preventing `sequential_cpu` `meta`-device NaN/black outputs and `group_leaf` CPU/CUDA mismatches), and is called **before** `apply_offload` across all 16 LoRA-capable adapters.
- Before loading `audio_pipe` (or on exception), `worker/main.py` clears local `pipe = None` and traceback frames before `manager.unload()` so 14B–62 GB video pipelines actually free VRAM.
- Shared helpers in `worker/common.py`: `opt_float`, `opt_int`, `load_rgb_image`, `load_image_or_video_frame`, `save_generated_images`, `resolve_gguf_source`, `resolve_prompt_text`, `trim_audio_leading_frame`, `probe_video_metadata` (`ffprobe` → PyAV → `ffmpeg -i`), and `mux_video_and_audio`.
