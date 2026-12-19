# Design: Project Work Items, Split Workspace Editor & Generalized Python Worker

This design defines how a **ligma** project organizes composable **Work Items**, separates **per-work-item model tuning** from **project-level system/offload configuration**, exposes them in a horizontally split **Tree + Text Editor** workspace, and executes queued DAG chains locally through a generalized Python (`diffusers` + PyTorch) worker.

---

## 1. Core Separation of Concerns

| Scope | Stored In | Owns |
| --- | --- | --- |
| **Application Config** | `AppConfig` (`~/.config/ligma/config.json`) | Non-project UI prefs (theme, linked projects, HF cache dir, model category overrides). Never secrets. |
| **Project System Config** | `Project.system` (`project.json`) | Hardware, runtime, and offload settings shared across all runs in a project (`python_bin`, `device`, `dtype`, `cuda_alloc_conf`, `cuda_memory_fraction`, `allow_tf32`, `offload_mode`, `quantization`, `vae_tiling`, `vae_slicing`, `reuse_pipeline_across_items`, `precompute_and_unload_text_encoder`, `skip_existing_outputs`, `max_reference_dim`). |
| **Work Item** | `Project.work_items[]` (`project.json`) | Creative intent & model-specific tuning: `kind`, `adapter`, `model_id`, prompts (`prompt`, `negative_prompt`, optional `prompt_file`), ordered/typed `inputs` (project asset files **or** outputs of earlier work items), `tuning` (`seed`, `steps`, `width`, `height`, `resize_output`, `guidance_scale`, `guidance_scale_2`, `true_cfg_scale`, `flow_shift`, `scheduler`, `num_frames`, `fps`, `drop_first_frame`, LoRAs/GGUF), and relative `output_path`. |

Keeping `Project.system` decoupled from `WorkItem` means a project can be exported to another machine and only `Project.system` needs to be adjusted for that machine's GPU/VRAM (e.g., 12 GB Ampere `leaf_level`/`sequential_cpu` vs. 48 GB full GPU vs. macOS MPS), while all work items, seeds, and dependency chains stay untouched.

---

## 2. Work Item DAG & Output-to-Input Chaining

Work items form a Directed Acyclic Graph (DAG) inside a project. Each `WorkInput` is one of:
- `AssetFile { path: String, role: InputRole }` — relative path inside the project (e.g., `assets/portrait.png`).
- `WorkItemOutput { work_item_id: String, role: InputRole }` — resolves dynamically to the referenced work item's `output_path` at execution time.

Supported `InputRole` values:
- `Reference` — ordered conditioning reference image(s) for multi-reference image models (`FLUX.2-klein-9b-kv`, `Ideogram-4.6-dev`, `Qwen-Image-Edit-2511`).
- `FirstFrame` — start frame for I2V / FLF2V video models (`Wan 2.2`).
- `LastFrame` — end frame for First-Last-Frame-to-Video (`Wan 2.2` FLF2V bridges).
- `VideoClip` — ordered video chunk inputs for lossless `ffmpeg` concatenation (`VideoConcat`).

This generalizes every workflow pattern observed in local usage:
1. **Single T2I / multi-ref edit:** `AssetFile(Reference)` → `ImageGenerate` → `outputs/img.png`.
2. **Two-stage Headshot → Composite:** `wi-headshot` (`ImageGenerate`) → `wi-composite` (`WorkItemOutput("wi-headshot", Reference)` + `AssetFile(Reference)`).
3. **Batch Keyframes → FLF2V Bridges → Final Concat MP4:** `kf_000..kf_N` (`ImageGenerate` with `resize_output: (704, 1280)`) → `bridge_0..N-1` (`VideoGenerate` with `FirstFrame(kf_i)`, `LastFrame(kf_{i+1})`, `drop_first_frame: i > 0`) → `final_video` (`VideoConcat` over `bridge_0..N-1`).

### Topological Queue Ordering
- When the user queues work items and clicks **Run Queue**, `src/queue.rs` validates the DAG (rejecting cycles and missing `work_item_id` references), computes a deterministic topological execution order, and optionally pulls in unbuilt upstream dependencies whose outputs do not yet exist on disk.
- Consecutive items sharing the same `(adapter, model_id)` are naturally kept adjacent when topology allows so the Python worker can reuse one loaded pipeline without redundant `from_pretrained()` allocations.

---

## 3. Workspace Layout: Horizontal Split (Tree + Text Editor)

Inside `workspace-panel` (left half of `main-split`), add an **adjustable horizontal split** (`workspace_editor_split_frac`, `Cursor::ResizeRow`):

```text
+----------------------------------+----------------------------------+
| Workspace                        | Preview                          |
| +------------------------------+ |                                  |
| | Project Tree                 | |  Selected / latest output        |
| |  ▾ System & Offload Config   | |  preview (image raster or        |
| |  ▾ Work Items         [+New] | |  video clip info & path)         |
| |    ▾ [Img] headshot-1  [Q]   | |                                  |
| |        • Prompt              | |                                  |
| |        • Negative Prompt     | |                                  |
| |        • Inputs & Tuning     | |                                  |
| |    ▸ [Img] composite-1 [Q]   | |                                  |
| |    ▸ [Vid] bridge-000  [Q]   | |                                  |
| |  ▾ Prompts (files)           | |                                  |
| |  ▾ Assets                    | |                                  |
| |  ▾ Outputs                   | |                                  |
| +==== draggable splitter ======+ |                                  |
| | Text Editor     [Save] [Run] | |                                  |
| | (edits selected prompt,      | |                                  |
| |  prompt file, tuning JSON,   | |                                  |
| |  or system config JSON)      | |                                  |
| +------------------------------+ |                                  |
+----------------------------------+----------------------------------+
```

- Clicking any node in the top **Project Tree** loads its text/JSON representation into the bottom **Text Editor** (multi-line `text_input` with `.return_inserts_newline(true)` and scroll):
  - `Prompt` / `Negative Prompt` → edits that work item's prompt text directly.
  - `Inputs & Tuning` → edits the structured work item config JSON (validated on Apply/Save).
  - `System & Offload Config` → edits `Project.system` JSON (validated on Apply/Save).
  - `Prompts` file → edits a reusable text/JSON file under `prompts/`.
- Toolbar above the editor provides **Apply / Save**, **Add Work Item**, **Queue Selected**, **Run Queue**, and **Cancel Run**.

---

## 4. Generalized Python Worker (`worker/`) & JSONL IPC

A single managed Python process (`.venv/bin/python -u worker/main.py`) communicates with Rust over newline-delimited JSON on `stdin` / `stdout` (`stderr` reserved for diagnostics).

### Commands (Rust → Python)
```json
{"id": 1, "op": "run_item", "project_root": "/abs/project", "system": {...}, "item": {...}, "resolved_inputs": [...]}
{"id": 1, "op": "cancel"}
{"id": 2, "op": "unload"}
{"id": 3, "op": "shutdown"}
```

### Events (Python → Rust)
```json
{"id": 1, "event": "status", "message": "Loading black-forest-labs/FLUX.2-klein-9b-kv..."}
{"id": 1, "event": "progress", "step": 3, "total": 8, "message": "Denoising 3/8"}
{"id": 1, "event": "done", "output_path": "outputs/kf_000.png", "elapsed_ms": 14200, "skipped": false}
{"id": 1, "event": "cancelled"}
{"id": 1, "event": "error", "message": "CUDA out of memory"}
```

### Worker Module Layout
- `worker/main.py` — JSONL loop, cooperative cancel flag (checked inside `callback_on_step_end`), `PipelineManager` (reuses loaded pipeline across matching `(adapter, model_id, system_signature)`, runs `del pipe; gc.collect(); torch.cuda.empty_cache()` / `torch.mps.empty_cache()` on model switch or `unload`).
- `worker/common.py` — `PYTORCH_CUDA_ALLOC_CONF` init, `set_per_process_memory_fraction`, TF32 toggle, `load_reference` (EXIF transpose, RGB, `max_reference_dim`, 16/32px snap), `to_uint8_pil`, offload application helpers (`model_cpu`, `sequential_cpu`, `group_leaf`).
- `worker/adapters/`:
  - `flux2_klein.py` — `Flux2KleinKVPipeline` (T2I + multi-ref, optional `resize_output`, step callback).
  - `ideogram46.py` — `Ideogram46Pipeline` (`reference_images=[[...]]`, leaf-level group offload / 4-bit BnB skipping `adaln_modulation`, optional TurboTime LoRA).
  - `qwen_image_edit.py` — `QwenImageEditPlusPipeline` + `GGUFQuantizationConfig` (`config` + `subfolder="transformer"`, `true_cfg_scale` + `negative_prompt=" "`).
  - `wan22.py` — `WanImageToVideoPipeline` / `WanPipeline` (FP32 `AutoencoderKLWan`, `UniPCMultistepScheduler` with `flow_shift`, group offload on transformer + UMT5, optional `last_image` FLF2V + `drop_first_frame`, `export_to_video`).
  - `video_concat.py` — lossless `ffmpeg -f concat -safe 0 -i ... -c copy`.
  - `mock.py` — dependency-free deterministic adapter (writes valid PNG/MP4 stub + emits step progress) so end-to-end Rust↔Python IPC, DAG chaining, and cancellation are verified in `cargo test` without GPU weights.

---

## 5. Planned Task Packets

- **T-008:** Extend `Project` schema with `SystemConfig`, `WorkItem`, `WorkInput` chaining, `ModelTuning`, and DAG validation (`src/project.rs`, `src/queue.rs`).
- **T-009:** Split `workspace-panel` horizontally (adjustable splitter) with top **Project Tree** and bottom multi-line **Text Editor**.
- **T-010:** Work item creation/duplication/removal, input chaining UI (assets + prior work item outputs), and queue controls.
- **T-011:** Generalized Python worker (`worker/main.py`, `worker/common.py`, `worker/adapters/*` including `mock` adapter + Python unit tests).
- **T-012:** Rust `WorkerBridge` (`src/worker.rs`) + DAG queue runner executing work items off the UI thread with live progress and cancellation.
- **T-013:** Preview panel output rendering (display completed image outputs via Rune `Image` / `Pixels` and video output metadata).
