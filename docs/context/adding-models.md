# Adding New Model Support (Complete Touch-Point Playbook)

Load this file whenever asked to add support for a new image, video, audio, or local LLM model (or batch of models). Every layer below must be updated in lockstep so the unified registry, UI, preflight validator, Hugging Face cache, prompt expander, Python worker, and public docs stay consistent.

---

## 1. Distilled Context Docs (`docs/context/`) — Create First

Before writing code, distill the model's official `diffusers`/inference API and prompting guide into short-context reference docs:

1. **Inference spec (`docs/context/<model-slug>.md`)** (~45–85 lines, terse & factual — never mark shipped docs as `planned`):
   - Exact Hugging Face repo ID(s), license/gating status, and minimum `diffusers` / `transformers` / Python package versions.
   - Exact pipeline class (e.g., `Flux2KleinKVPipeline`, `Ideogram46Pipeline`, `WanPipeline` / `WanImageToVideoPipeline`, `ModularPipeline`) and working minimal Python snippet.
   - Supported dtypes (`bfloat16`/`float16`/`float32` VAE constraints), VRAM tiers, offload modes, and quantization (GGUF base-repo mapping, `bitsandbytes` NF4 scope).
   - Required/forbidden kwargs (`guidance_scale`, `true_cfg_scale`, `negative_prompt`, `reference_images`, frame grid `4n+1`/`8n+1`/`17n+5`, spatial grid `16`/`32` px).
2. **Prompting guide:**
   - Image models: add a section to [`docs/context/prompt-engineering.md`](prompt-engineering.md) (plus a dedicated JSON schema doc if structured).
   - Video / audio models: add to [`docs/context/video-prompting.md`](video-prompting.md), [`docs/context/wan22-prompting.md`](wan22-prompting.md), or [`docs/context/audio-prompting.md`](audio-prompting.md).
3. **Register in indexes:** [`docs/context/README.md`](README.md) and [`AGENTS.md`](../../AGENTS.md).

---

## 2. Rust Core Registry, Capabilities & Presets

1. **[`src/models.rs`](../../src/models.rs) (Unified Model Registry):**
   - Add Diffusers/Transformers `_class_name` / `architectures` / `model_type` entries to `adapter_from_pipeline_class()`.
   - Add strict repo-ID markers to `detect_supported_repo_id()` (check audio markers *before* video markers so V2A Foley models route to `AudioGeneration`).
   - Update `spatial_grid_step()`, `snap_video_frames()`, and `model_option_tooltip()`.
2. **[`src/project.rs`](../../src/project.rs):**
   - Add variant to `ModelAdapter` enum. **Serde wire-ID rule:** whenever `#[serde(rename_all = "snake_case")]` differs from `ModelAdapter::id()`, add explicit `#[serde(rename = "<id>")]` so serialized JSON matches Python's `ADAPTERS` key verbatim, and add it to the wire-ID parity test.
   - Update `ModelAdapter::is_valid_for_kind()`, `id()`, `label()`, `supported_categories(model_id)` (return `[VideoGeneration, AudioGeneration]` for joint audio-video models), and `capabilities(model_id)` (ensure every `uses_*` flag matches what Python actually honors — zero no-op sliders!).
   - Update `WorkItem::select_model()` / `VideoAudioConfig::select_model_with_adapter()` variant step defaults and `WorkItem::has_builtin_video_audio()` if the video model natively outputs synchronized audio.
3. **[`src/workspace.rs`](../../src/workspace.rs):**
   - Add Aspect Ratio (`16:9`, `9:16`, `1:1`) × Size (`Small`, `Medium`, `Large`) pixel-aligned presets in `dimensions_for_preset()`.
   - Update `steps_range()`, `guidance_range()`, `flow_shift_range()`, `video_timing_spec()`, `audio_steps_range()`, `audio_guidance_range()`, and `max_ref_dim_spec()`.
   - Add the new adapter + pixel grid (16 or 32) to `all_model_aspect_size_presets_are_valid_aligned_and_roundtrip`.
4. **[`src/hardware.rs`](../../src/hardware.rs):**
   - Add required-input, VRAM, offload, quantization, dtype, and grid checks in `evaluate_queue_compatibility()`.
   - Add auto-remediation rules in `auto_adjust_project_for_preflight()`.
5. **[`src/hf/suggested.rs`](../../src/hf/suggested.rs) & [`src/hf/cache.rs`](../../src/hf/cache.rs):**
   - If the model is ungated and starter-friendly, add it to the matching VRAM tier(s) in `src/hf/suggested.rs` (verifying `classify_model()` agrees).

---

## 3. Local LLM Prompt Expansion & Vision I2T (`src/prompt_expand/`)

1. **[`src/prompt_expand/guides.rs`](../../src/prompt_expand/guides.rs):**
   - Add the model's exact encoder word/token budget, reference token convention (`Picture 1`, `<image1>`, `image 1`, `<Picture i>`, etc.), negative-prompt eligibility (`effective_supports_negative`), and distilled runtime contract in `build_expansion_messages_with_context()` / `build_audio_expansion_messages()`.
   - Decouple model identity from `expand_neg` (branch on `supports_neg` / `model_id`, never on `expand_neg`).
   - Add structured response schema / validator in `src/prompt_expand/ideogram_json.rs` (or a new sibling module) if structured JSON is required.
2. **[`src/prompt_expand/vision.rs`](../../src/prompt_expand/vision.rs):**
   - Update `build_vision_describe_messages()` so Phase 0 Vision I2T tailors captions to the new model's prompting style.
3. **[`src/prompt_expand/mod.rs`](../../src/prompt_expand/mod.rs):**
   - Add unit tests verifying message routing, reference tags, and response parsing.

---

## 4. Python Worker Adapter & Dependencies

1. **Create `worker/adapters/<adapter_id>.py`:**
   - Implement the two-function (or three-function for audio-capable models) contract used by `PipelineManager` in `worker/main.py`:
     - `load_pipeline(model_id, system, emit_status, cancel_check)` -> returns loaded pipeline object.
     - `run_item(pipe, project_root, system, item, resolved_inputs, emit_status, emit_progress, cancel_check)` -> returns `output_path` (or `(output_path, extra_output_paths)` when `Num Images > 1` saves multiple variations via `save_generated_images`).
     - Optional `run_audio(pipe, project_root, system, item, video_path, video_meta, audio_inputs, emit_status, emit_progress, cancel_check)` -> returns `(wav_path, sample_rate)`.
   - Reuse helpers from `worker/common.py`: `opt_float`, `opt_int`, `resolve_device_and_dtype`, `apply_offload_and_memory`, `load_rgb_image`, `load_image_or_video_frame`, `fit_reference_image`, `save_generated_images`, `resolve_gguf_source`, `resolve_prompt_text`, `trim_audio_leading_frame`, `write_wav_file`, `step_callback_factory`.
   - Always use `opt_float` / `opt_int` for nullable `ModelTuning` fields (never `float(tuning.get(...))`).
2. **Register in [`worker/adapters/__init__.py`](../../worker/adapters/__init__.py) & [`worker/tests/test_worker.py`](../../worker/tests/test_worker.py):**
   - Map exact `ModelAdapter::id()` → module in `ADAPTERS` and add it to `test_all_registered_adapters_expose_load_and_run_callables`.
3. **Dependencies:** Update [`src/deps.rs`](../../src/deps.rs) (probes + installer) and [`docs/dependencies.md`](../dependencies.md) if new packages are required.

---

## 5. UI & In-App Knowledge Base

1. **[`src/ui/workspace/tuning_form.rs`](../../src/ui/workspace/tuning_form.rs) / [`audio_form.rs`](../../src/ui/workspace/audio_form.rs):**
   - Add curated repo ID(s) to the dropdown list and gate any new tuning controls behind `caps.*`.
2. **[`src/docs_kb.rs`](../../src/docs_kb.rs):**
   - Update the **Supported Models Deep Dive** (`models`) article (and `audio` / `hardware` / `diffusion` if relevant).

---

## 6. Public Repo Polish & Verification

Follow [`docs/context/repo-polish-checklist.md`](repo-polish-checklist.md):
- Update [`docs/dependencies.md`](../dependencies.md), [`README.md`](../../README.md), [`docs/architecture.md`](../architecture.md), and [`CHANGELOG.md`](../../CHANGELOG.md).
- Run the full verification suite:
  ```sh
  cargo fmt --check
  cargo clippy --all-targets -- -D warnings
  cargo test
  cargo run -- --tree target/tree.json --settle
  python3 -m compileall -q worker
  python3 -m unittest discover -s worker/tests -v
  ```
