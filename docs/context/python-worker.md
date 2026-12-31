# Python Worker Architecture & JSONL Protocol (`worker/`)

Shipped architecture for `ligma`'s isolated PyTorch / `diffusers` / `transformers` worker (`worker/main.py`), supervised by Rust (`src/worker.rs`).

## Virtual Environment & Cross-Platform Resolution

- **Repo checkout (`./worker/main.py` exists):** `.venv/bin/python` (macOS/Linux) or `.venv\Scripts\python.exe` (Windows).
- **Packaged builds:** falls back automatically to OS app-data `.venv` (`~/Library/Application Support/ligma/.venv`, `$XDG_DATA_HOME/ligma/.venv`, `%LOCALAPPDATA%\ligma\.venv`).
- **One-click installer (`src/deps.rs`):** Detects CUDA (Linux & Windows `cu126`), ROCm (Linux), or MPS (Apple Silicon) and installs/updates `torch`, `torchaudio`, `diffusers` (git `main`), `transformers`, `accelerate`, `peft`, `pillow`, `gguf`, `opencv-python-headless`, `imageio`, `imageio-ffmpeg`, `av`, `ftfy`, `bitsandbytes` (Linux & Windows CUDA), `soundfile`, `scipy`, `torchsde`, `librosa`, `einops`, `pyyaml`, `tiktoken`, macOS MLX packages (`mlx`, `mflux`, `mlx-audio`, `mlx-video-with-audio`), and optional `--no-deps` `mmaudio`, `hunyuanvideo_foley` (+ `audiotools`), and `tangoflux` (+ `datasets`), pinning `torch`/`torchvision`/`torchaudio` via a temporary `constraints.txt`.

## Stdout Isolation & Orphan Protection

- `init_protocol_stdout()` (`worker/core/protocol.py`, re-exported by `worker/common.py`) duplicates OS fd `1` at startup for exclusive JSONL emission and redirects fd `1` / `sys.stdout` → `sys.stderr`, so stray third-party `print()` or `tqdm` logs never corrupt JSONL framing.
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
- `worker/main.py` executes all `run_item` and `unload` commands on a **single persistent execution thread** (`ligma-worker-exec`) so Linux glibc heap allocations stay in one thread arena across reused items instead of stranding freed multi-GB buffers across per-item thread arenas; `cancel` remains lock-free on the `stdin` reader thread.
- `PipelineManager._system_signature()` keys on `(device, dtype, offload_mode, quantization, vae_tiling, vae_slicing, allow_tf32, cuda_memory_fraction, group_offload_non_blocking, group_offload_use_stream, bnb_skip_modules, gguf_file, lora_weights, loras_without_triggers, scheduler, flow_shift)`.
- `apply_offload` (and `wan22.py`) always pass `low_cpu_mem_usage=True` to `enable_group_offload` / `apply_group_offloading` so Diffusers keeps zero-copy CPU tensor references (`keep_cpu_copies=True`) instead of reallocating CPU tensors GPU→CPU on every leaf forward (`use_stream=False`) or pre-pinning the entire model in RAM (`use_stream=True`).
- `switch_pipeline_class(target_cls, pipe)` replaces raw `DiffusionPipeline.from_pipe(pipe)` across all 9 T2V↔I2V / T2I↔Img2Img adapters (`wan22`, `ltx_video`, `hunyuan_video`, `cogvideox`, `flux1`, `sd35`, `z_image`, `sdxl`, `sd15`) so component dtypes (including Wan's FP32 VAE and GGUF `uint8` tensors) and `model_cpu` `_all_hooks` are preserved without calling `.to(dtype=torch.float32)`.
- `maybe_load_lora(pipe, tuning, system)` supports multi-LoRA stacking (`loras: [{repo_id, weight_name, scale, target}]` + legacy `lora_weights`), auto-detects non-default `.safetensors` filenames in cached HF snapshots, sets per-adapter weights via `set_adapters` (tracking `"default_0"` when `adapter_name` is unsupported), routes dual-transformer Wan 2.2 low-noise weights via `getattr(pipe, "transformer_2", None) is not None`, bakes & unloads unfused LoRAs before fused-QKV LoKr checkpoints, automatically bakes & unloads unquantized `ParameterDict`-backed PEFT adapters (`LoKr`/`LoHa`/`OFT`, with `safe_fusing=True`) before `apply_offload`, and is called **before** `apply_offload` across all 17 LoRA-capable adapters.
- `worker/main.py` calls `cleanup_gpu()` (`gc.collect()`, `torch.cuda.empty_cache()` + `ipc_collect()` or MPS-guarded `torch.mps.empty_cache()`, plus Linux `libc.malloc_trim(0)`) after **every** completed item (even when reusing pipelines), and `PipelineManager.unload()` runs `release_pipeline_hooks()` before dropping `self._pipe`. Before loading `audio_pipe`, on `CancelledError` (when not reusing pipelines), or on exception, `worker/main.py` clears local `pipe = None` and traceback frames before `manager.unload()` so large video pipelines actually free VRAM.
- On Linux and macOS, `src/worker.rs` proactively kills a runaway worker before the OS OOM killer terminates `ligma` or macOS hits VM compressor segment exhaustion / `watchdogd` kernel panic: Linux monitors `/proc/meminfo` + `/proc/<pid>/status` (plus child `oom_score_adj = +500` in `src/worker.rs` and `src/prompt_expand/server.rs`), while macOS monitors `sysctl kern.memorystatus_vm_pressure_level`, `sysctl vm.swapusage`, `vm_stat`, and `ps -o rss=`; `QueueCancelControl` supports per-item force-kill and waiting-item skip without aborting independent remaining batch items.
- True disk-backed stage-by-stage component loading/unloading (`staged_from_pretrained`, `run_modular_pipeline_staged`, `evict_module_to_meta`, `materialize_staged_component`, and upgraded `enable_mps_staged_offload`) is wired across all Diffusers and `ModularPipeline` adapters (`minimax_h3`, `flux3_klein`, `flux2_dev`, `wan22`, `ideogram46`, `hidream_i1`, `qwen_image`, `qwen_image_edit`, `hunyuan_video`, `ltx_video`, `flux1`, `flux2_klein`, `sd35`, `sdxl`, `sd15`, `z_image`, `cogvideox`, `stable_audio`, `audioldm2`, plus submodel staging in `hunyuan_foley`), and `resolve_optimal_memory_fraction` dynamically computes optimal CUDA/MPS per-process memory fractions whenever `cuda_memory_fraction` is `None` (the new default).
- Shared helpers live in the modular `worker/core/` package (`subprocess_utils`, `protocol`, `device`, `media`, `prompts`, `lora`, `audio`, re-exported via `worker/common.py`) and `worker/mlx/` (`env`, `image`, `video`, `seedvr2`, re-exported via `worker/mlx_runtime.py`): `is_cuda_device`, `cuda_device_index`, `resolve_bnb_nf4` (guards CUDA-only `bitsandbytes` NF4 & pre-quantized BnB repos on MPS/ROCm/CPU), `seed_all_devices`, `attach_transformer_step_hooks`, `configure_cuda_env` (also defaults `PYTORCH_ENABLE_MPS_FALLBACK=1` on macOS/MPS before `torch` import), `make_step_callback`, `run_standalone_audio_item`, `switch_pipeline_class`, `release_pipeline_hooks`, `opt_float`, `opt_int`, `load_reference_image`, `load_image_or_video_frame`, `save_generated_images`, `resolve_gguf_source`, `resolve_prompt_text`, `resolve_audio_prompt_text`, `trim_audio_leading_frame`, `probe_video_metadata` (`ffprobe` → PyAV → `ffmpeg -i`), `build_mux_command` (`normalize=0` on `amix`, `apad` on replace mode), and `mux_video_and_audio`.
