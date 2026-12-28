# Adding New Model Support (Complete Touch-Point Playbook)

Load this file whenever asked to add support for a new image, video, audio, or local LLM model (or batch of models). Every layer below must be updated in lockstep so the unified registry, UI, size presets, LoRA/Character/MLX routing, preflight validator, Hugging Face cache, prompt expander, Python worker, and public docs stay consistent.

---

## 1. Distilled Context Docs (`docs/context/`) — Create First

Before writing code, distill the model's official `diffusers`/inference API and prompting guide into short-context reference docs:

1. **Inference spec (`docs/context/<model-slug>.md`)** (~45–85 lines, terse & factual — never mark shipped docs as `planned`):
   - Exact Hugging Face repo ID(s), license/gating status, and minimum `diffusers` / `transformers` / Python package versions.
   - Exact pipeline class (e.g., `Flux3DistilledModularPipeline`, `Flux2KleinKVPipeline`, `Ideogram46Pipeline`, `WanPipeline` / `WanImageToVideoPipeline`, `ModularPipeline`) and working minimal Python snippet.
   - Supported dtypes (`bfloat16`/`float16`/`float32` VAE constraints), VRAM tiers, offload modes, quantization (GGUF base-repo mapping, `bitsandbytes` NF4 scope), and native resolution limits (spatial grid `16`/`32` px, native max MP/resolution ceiling for `XL` vs. `Max` sizing).
   - Required/forbidden kwargs (`guidance_scale`, `true_cfg_scale`, `negative_prompt`, `reference_images`, frame grid `4n+1`/`8n+1`/`17n+5`).
2. **Prompting guide:**
   - Image models: add a section to [`docs/context/prompt-engineering.md`](prompt-engineering.md) (plus a dedicated JSON schema doc if structured).
   - Video / audio models: add to [`docs/context/video-prompting.md`](video-prompting.md), [`docs/context/wan22-prompting.md`](wan22-prompting.md), [`docs/context/minimax-h3-prompting.md`](minimax-h3-prompting.md), or [`docs/context/audio-prompting.md`](audio-prompting.md).
3. **Apple Silicon MLX (if applicable):** add the model family and verified MLX repos (`mflux`, `mlx-video`, `mlx-audio`, `diffusionkit`) to [`docs/context/apple-silicon-mlx.md`](apple-silicon-mlx.md).
4. **Register in indexes:** [`docs/context/README.md`](README.md) and [`AGENTS.md`](../../AGENTS.md) (keep adapter counts in `AGENTS.md` / `README.md` / `docs/architecture.md` in sync).

---

## 2. Rust Core Registry, Capabilities, Sizes & Preflight

1. **[`src/models.rs`](../../src/models.rs) (Unified Model Registry):**
   - **Detection:** Add Diffusers/Transformers `_class_name` / `architectures` / `model_type` entries (including `ModularPipeline` / `AutoBlocks` names from `modular_model_index.json`) to `adapter_from_pipeline_class()`. Add strict repo-ID markers to `detect_supported_repo_id()` (check audio markers *before* video markers so V2A Foley models route to `AudioGeneration`). If MLX checkpoints exist, verify `is_mlx_repo_id()` / `is_mlx_audio_repo()`.
   - **Grids & tooltips:** Update `spatial_grid_step()`, `snap_video_frames()`, and `model_option_tooltip()`.
   - **LoRA compatibility & search:** Update `adapter_supports_lora()`, `model_architecture_variant()` + `format_lora_target_label()` (whenever variants have incompatible hidden dims like 4B vs. 9B or 5B vs. 14B), `detect_adapter_from_hint()`, and `lora_search_hint_for_model()`. If built-in `+ LoRA` training is added, also update `lora_train_target_adapter()`, `lora_train_family_label()`, and `is_lora_train_distilled_checkpoint()`.
   - **Character Consistency (`+ Character`):** For image adapters, update `character_reference_support()` (`MultiRef` / `SingleRef` / `Img2ImgOnly`) and `character_model_priority()`.
2. **[`src/project/work_item.rs`](../../src/project/work_item.rs) & [`src/project/tests.rs`](../../src/project/tests.rs):**
   - Add variant to `ModelAdapter` enum. **Serde wire-ID rule:** whenever `#[serde(rename_all = "snake_case")]` differs from `ModelAdapter::id()`, add explicit `#[serde(rename = "<id>")]` (and legacy `#[serde(alias = "...")]` if needed) so serialized JSON matches Python's `ADAPTERS` key verbatim, and add the variant to the wire-ID parity test in `src/project/tests.rs`.
   - Update `ModelAdapter::is_valid_for_kind()`, `id()`, `label()`, `supported_categories(model_id)` (return `[VideoGeneration, AudioGeneration]` for joint audio-video models), `infer_for_audio_model()` (if selectable in a Video item's Audio dropdown), and `capabilities(model_id)` (ensure every `uses_*` flag matches what Python actually honors — zero no-op sliders!).
   - Update `WorkItem::select_model()` / `VideoAudioConfig::select_model_with_adapter()` default dimensions/steps/guidance/frames and `WorkItem::has_builtin_video_audio()` if the video model natively outputs synchronized audio.
3. **[`src/workspace.rs`](../../src/workspace.rs) (Mandatory Full Size Matrix & Tuning Ranges):**
   - **All 5 aspect ratios × all required size tiers in `dimensions_for_preset()`:** Every spatial model MUST define pixel-aligned (`16` or `32` px) dimensions for all 5 aspects (`16:9`, `4:3`, `1:1`, `3:4`, `9:16`) across **`Small`**, **`Medium`**, **`Large`**, and **`XL`** (strictly increasing area, unique per adapter for round-trip detection).
   - **`Max` tier rule (`size_presets_for_adapter()` / `size_presets_for_model()`):** Every spatial model automatically exposes `Small`, `Medium`, `Large`, and `XL`. **Only** add the adapter (or specific variant in `size_presets_for_model()`) to `&SizePreset::ALL` (exposing **`Max`**) when the model genuinely supports a native resolution ceiling higher than its `XL` tier (e.g., 4 MP `2560×1440`/`2048×2048`/`1440×2560`, 4K `4096×2304`/`4096×4096`/`2304×4096`, or 1080p/2K video `1920×1088`/`1088×1920`), and define strictly larger `Max` entries for all 5 aspects. Adapters capped at `XL` map `XLarge | Max` together in `dimensions_for_preset()`.
   - Update variant-aware tuning specs: `steps_range_for_model()`, `guidance_range_for_model()`, `flow_shift_range_for_model()`, `strength_range_for_model()`, `video_timing_spec_for_model()`, `audio_steps_range()`, `audio_guidance_range()`, `audio_duration_spec()`, and `max_ref_dim_spec()`.
   - Add `(adapter, sample_model_id, grid, expect_max)` to `all_model_aspect_size_presets_are_valid_aligned_and_roundtrip` so every exposed tier (including `XL` and `Max` where applicable) is verified for grid alignment, monotonic growth, and round-trip detection.
4. **[`src/hardware.rs`](../../src/hardware.rs):**
   - Add required-input, VRAM/RAM, offload, quantization, dtype, spatial/temporal grid, and any hard pipeline resolution/aspect/area checks in `evaluate_queue_compatibility()` (plus the embedded `item.audio.enabled` match arm if audio-capable, and the `is_spatial_image` list for high-res VAE Tiling/Slicing warnings).
   - Add MPS/MLX compatibility guards if the model has MLX or CUDA-only quantization behavior.
   - Add auto-remediation rules in `auto_adjust_project_for_preflight()`.
5. **[`src/hf/suggested.rs`](../../src/hf/suggested.rs), [`src/hf/variants.rs`](../../src/hf/variants.rs) & [`src/hf/cache.rs`](../../src/hf/cache.rs):**
   - If ungated and starter-friendly, add to matching VRAM/hardware tiers (CUDA & MPS) in `src/hf/suggested.rs` (verifying `classify_model()` agrees).
   - Update `src/hf/variants.rs` if the repo needs custom download exclusions (e.g. redundant single-file weights or `variants/*`), `modular_model_index.json` handling, or paired dual-expert GGUF selection.
   - Add cache classification tests in `src/hf/cache.rs`.

---

## 3. Local LLM Prompt Expansion & Vision I2T (`src/prompt_expand/`)

1. **[`src/prompt_expand/guides.rs`](../../src/prompt_expand/guides.rs):**
   - Add the model's exact encoder word/token budget, reference token convention in `format_reference_token()` (`Picture 1`, `<image1>`, `image 1`, `<Picture i>`, etc.), negative-prompt eligibility (`effective_supports_negative`), and distilled runtime contract in `build_expansion_messages_with_context()` (and `build_audio_expansion_messages()` if audio-capable).
   - Decouple model identity from `expand_neg` (branch on `supports_neg` / `model_id`, never on `expand_neg`).
   - Add structured response schema / validator in `src/prompt_expand/ideogram_json.rs` (or a new sibling module) if structured JSON is required.
2. **[`src/prompt_expand/vision.rs`](../../src/prompt_expand/vision.rs):**
   - Update reference-tag formatting and `build_vision_describe_messages()` so Phase 0 Vision I2T tailors captions to the new model's prompting style.
3. **[`src/prompt_expand/mod.rs`](../../src/prompt_expand/mod.rs):**
   - Add unit tests verifying message routing, reference tags, fingerprint stability, and response parsing.

---

## 4. Python Worker Adapter, MLX Runtime & Dependencies

1. **Create `worker/adapters/<adapter_id>.py`:**
   - Implement the contract invoked by `PipelineManager` in [`worker/main.py`](../../worker/main.py):
     - `load_pipeline(model_id: str, system: dict[str, Any], tuning: dict[str, Any]) -> Any`
     - `run_item(pipe: Any, project_root: Path, item: dict[str, Any], resolved_inputs: list[dict[str, Any]], system: dict[str, Any], is_cancelled: Callable[[], bool], on_progress: Callable[[int, int, str], None]) -> Path | list[Path]`
     - Optional `run_audio(pipe: Any, project_root: Path, item: dict[str, Any], audio_cfg: dict[str, Any], video_path: Path | None, video_meta: dict[str, Any], audio_resolved_inputs: list[dict[str, Any]], system: dict[str, Any], is_cancelled: Callable[[], bool], on_progress: Callable[[int, int, str], None], out_wav_path: Path) -> Path`
   - Reuse helpers from [`worker/common.py`](../../worker/common.py): `opt_float`, `opt_int`, `pick_device`, `pick_dtype`, `configure_torch_runtime`, `resolve_bnb_nf4`, `maybe_load_lora` (**always call before `apply_offload`**), `apply_offload`, `apply_vae_memory_opts`, `attach_stage_status_hooks`, `switch_pipeline_class` (instead of raw `from_pipe`), `load_reference_image`, `load_image_or_video_frame`, `save_generated_images`, `resolve_gguf_source`, `resolve_prompt_text`, `resolve_audio_prompt_text`, `make_step_callback`, `run_standalone_audio_item`, `trim_audio_leading_frame`, `cleanup_gpu`.
   - Always use `opt_float` / `opt_int` for nullable `ModelTuning` fields (never `float(tuning.get(...))`).
   - If the model adds any new load-time config field, include it in `PipelineManager._system_signature()` in [`worker/main.py`](../../worker/main.py).
2. **Apple Silicon native MLX (if applicable):** Wire `should_use_mlx()` / `load_mflux_pipeline()` / `run_mflux_image()` (or `mlx-video` / `mlx-audio`) in [`worker/mlx_runtime.py`](../../worker/mlx_runtime.py) and delegate at the top of `load_pipeline` / `run_item`.
3. **Register & test in [`worker/adapters/__init__.py`](../../worker/adapters/__init__.py) & [`worker/tests/test_worker.py`](../../worker/tests/test_worker.py):**
   - Map exact `ModelAdapter::id()` → module in `ADAPTERS` (and add `_ADAPTER_ALIASES` entry if CamelCase snake-splitting differs from `id()`).
   - Add the adapter to `test_all_registered_adapters_expose_load_and_run_callables` plus dedicated contract unit tests covering `load_pipeline`/`run_item` kwargs, CFG/negative-prompt rules, offload ordering, and cancellation.
4. **Dependencies:** Update [`src/deps.rs`](../../src/deps.rs) (probes + installer) and [`docs/dependencies.md`](../dependencies.md) if new packages are required.

---

## 5. UI, Execution Hooks & In-App Knowledge Base

1. **Simple Tuning & Tree UI ([`src/ui/workspace/tuning_form.rs`](../../src/ui/workspace/tuning_form.rs), [`audio_form.rs`](../../src/ui/workspace/audio_form.rs), [`tree/work_items.rs`](../../src/ui/workspace/tree/work_items.rs)):**
   - Model dropdowns auto-populate from cached HF models ([`src/hf/cache.rs`](../../src/hf/cache.rs)); gate any new tuning controls behind `caps.*`, add custom temporal-grid frame tooltips if needed, and update built-in audio badges/tooltips in `tree/work_items.rs` + [`src/app/execution.rs`](../../src/app/execution.rs) for joint video+audio models.
2. **Knowledge Base & User-Facing Lists:**
   - Update the **Supported Models Deep Dive** (`models`) article (and `diffusion` / `audio` / `hardware` / `loras` if relevant) in [`src/docs_kb.rs`](../../src/docs_kb.rs), plus [`src/ui/modals/tour.rs`](../../src/ui/modals/tour.rs) and [`docs/user-guide.md`](../user-guide.md).
3. **Demo Scenes & UI Tests:** Update [`src/scenes.rs`](../../src/scenes.rs) / [`src/app/tests.rs`](../../src/app/tests.rs) if adding new controls or showcasing the model.

---

## 6. Public Repo Polish & Verification

Follow [`docs/context/repo-polish-checklist.md`](repo-polish-checklist.md):
- Update [`docs/dependencies.md`](../dependencies.md), [`README.md`](../../README.md), [`docs/architecture.md`](../architecture.md), and [`CHANGELOG.md`](../../CHANGELOG.md).
- Run the full verification suite and inspect headless snapshots if any UI changed:
  ```sh
  cargo fmt --check
  cargo clippy --all-targets -- -D warnings
  cargo test
  cargo run -- --snap target/tuning.png --scene tuning
  cargo run -- --tree target/tree.json --settle
  python3 -m compileall -q worker
  python3 -m unittest discover -s worker/tests -v
  ```
