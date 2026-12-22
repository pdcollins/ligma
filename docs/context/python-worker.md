# Python Worker Architecture & JSONL Protocol (`worker/`)

Shipped architecture for `ligma`'s isolated PyTorch / `diffusers` / `transformers` worker (`worker/main.py`), supervised by Rust (`src/worker.rs`).

## Virtual Environment & Cross-Platform Resolution

- **Repo checkout (`./worker/main.py` exists):** `.venv/bin/python` (macOS/Linux) or `.venv\Scripts\python.exe` (Windows).
- **Packaged builds:** falls back automatically to OS app-data `.venv` (`~/Library/Application Support/ligma/.venv`, `$XDG_DATA_HOME/ligma/.venv`, `%LOCALAPPDATA%\ligma\.venv`).
- **One-click installer (`src/deps.rs`):** Detects CUDA (Linux & Windows `cu126`), ROCm (Linux), or MPS (Apple Silicon) and installs/updates `torch`, `torchaudio`, `diffusers` (git `main`), `transformers`, `accelerate`, `peft`, `pillow`, `gguf`, `opencv-python`, `imageio`, `imageio-ffmpeg`, `av`, `ftfy`, `bitsandbytes` (Linux & Windows CUDA), `soundfile`, `scipy`, `torchsde`, `librosa`, `einops`, `pyyaml`, `tiktoken`, and optional `--no-deps` `mmaudio`, `hunyuanvideo_foley` (+ `audiotools`), and `tangoflux` (+ `datasets`).

## Stdout Isolation & Orphan Protection

- `init_protocol_stdout()` (`worker/common.py`) duplicates OS fd `1` at startup for exclusive JSONL emission and redirects fd `1` / `sys.stdout` → `sys.stderr`, so stray third-party `print()` or `tqdm` logs never corrupt JSONL framing.
- `emit_event(...)` is guarded by a `threading.Lock`.
- `_install_parent_death_watchdog()` monitors parent PID / `PR_SET_PDEATHSIG` and terminates the worker cleanly if the Rust UI exits unexpectedly. `worker/supervise.py` wraps `llama-server` similarly using async-signal-safe handlers and a kill lock.

## JSONL Stdio Protocol

Rust spawns `python -u worker/main.py` (`PYTHONUNBUFFERED=1`) and writes newline-delimited JSON commands to `stdin`:

| Command | Payload | Worker Behavior |
| --- | --- | --- |
| `run_item` | `{id, op: "run_item", project_root, system, item, resolved_inputs, audio_resolved_inputs, skip_unchanged_output}` | Loads/reuses pipeline via `PipelineManager`, runs primary adapter, saves output(s), then (if Video + `audio.enabled`) releases video pipeline, probes rendered MP4, runs audio adapter, and muxes WAV+MP4 via FFmpeg. |
| `cancel` | `{id, op: "cancel"}` | Sets cooperative cancellation flag checked inside step callbacks. |
| `unload` | `{id, op: "unload"}` | Waits for active thread, releases active pipeline, runs `gc.collect()` + `torch.cuda.empty_cache()` / `torch.mps.empty_cache()`. |
| `shutdown` | `{id, op: "shutdown"}` | Sets cancel flag, joins active thread (5s timeout), unloads VRAM, and exits cleanly. |

Events emitted on protocol fd `1`:
- `{"id": 1, "event": "status", "message": "..."}`
- `{"id": 1, "event": "progress", "step": 3, "total": 28, "message": "..."}`
- `{"id": 1, "event": "done", "output_path": "...", "extra_output_paths": [...], "elapsed_ms": 4200, "skipped": false}`
- `{"id": 1, "event": "cancelled"}`
- `{"id": 1, "event": "error", "message": "...", "details": "<traceback>"}`

## `PipelineManager` & Adapter Contract (`worker/adapters/`)

Every adapter registered in `worker/adapters/__init__.py` (`ADAPTERS[ModelAdapter::id()]`) exposes:
- `load_pipeline(model_id: str, system: dict, tuning: dict)` -> pipeline
- `run_item(pipe, project_root: Path, item: dict, resolved_inputs: list[dict], system: dict, is_cancelled, on_progress)` -> `Path | list[Path]`
- Optional `run_audio(pipe, project_root: Path, item: dict, audio_cfg: dict, video_path: Path | None, video_meta: dict, audio_resolved_inputs: list[dict], system: dict, is_cancelled, on_progress, out_wav_path: Path)` -> `Path`

Key invariants:
- `PipelineManager._system_signature()` keys on `(device, dtype, offload_mode, quantization, vae_tiling, vae_slicing, allow_tf32, cuda_memory_fraction, group_offload_non_blocking, group_offload_use_stream, bnb_skip_modules, gguf_file, lora_weights, loras_without_triggers, scheduler, flow_shift)`.
- `maybe_load_lora(pipe, tuning, system)` supports multi-LoRA stacking (`loras: [{repo_id, weight_name, scale, target}]` + legacy `lora_weights`), auto-detects non-default `.safetensors` filenames in cached HF snapshots, sets per-adapter weights via `set_adapters` (tracking `"default_0"` when `adapter_name` is unsupported), routes dual-transformer Wan 2.2 low-noise weights via `getattr(pipe, "transformer_2", None) is not None`, bakes & unloads unfused LoRAs before fused-QKV LoKr checkpoints, automatically bakes & unloads unquantized `ParameterDict`-backed PEFT adapters (`LoKr`/`LoHa`/`OFT`, with `safe_fusing=True`) before `apply_offload`, and is called **before** `apply_offload` across all 16 LoRA-capable adapters.
- Before loading `audio_pipe`, on `CancelledError` (when not reusing pipelines), or on exception, `worker/main.py` clears local `pipe = None` and traceback frames before `manager.unload()` so large video pipelines actually free VRAM.
- Shared helpers in `worker/common.py`: `is_cuda_device`, `cuda_device_index`, `make_step_callback`, `run_standalone_audio_item`, `opt_float`, `opt_int`, `load_reference_image`, `load_image_or_video_frame`, `save_generated_images`, `resolve_gguf_source`, `resolve_prompt_text`, `resolve_audio_prompt_text`, `trim_audio_leading_frame`, `probe_video_metadata` (`ffprobe` → PyAV → `ffmpeg -i`), `build_mux_command` (`normalize=0` on `amix`, `apad` on replace mode), and `mux_video_and_audio`.
