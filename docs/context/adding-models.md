# Adding New Model Support (Complete Touch-Point Playbook)

Load this file whenever asked to add support for a new image, video, audio, or local LLM model (or batch of models). Every layer below must be updated in lockstep so the UI, preflight validator, Hugging Face cache, prompt expander, Python worker, and public docs stay consistent.

---

## 1. Distilled Context Docs (`docs/context/`) — Create First

Before writing code, distill the model's official `diffusers`/inference API and prompting guide into short-context reference docs so both coding agents and the in-app Local LLM prompt expander can rely on verified facts:

1. **Inference spec (`docs/context/<model-slug>.md`)** (~80–160 lines, terse & factual):
   - Exact Hugging Face repo ID(s), license/gating status, and minimum `diffusers` / `transformers` / Python package versions.
   - Exact pipeline class (e.g. `Flux2KleinKVPipeline`, `Ideogram46Pipeline`, `WanImageToVideoPipeline`) and working minimal Python snippet.
   - Supported dtypes (`bfloat16`/`float16`/`float32` VAE constraints), VRAM tiers, offload modes (`enable_model_cpu_offload`, `enable_group_offload`, `enable_sequential_cpu_offload`), and quantization (GGUF, `bitsandbytes` NF4).
   - Required/forbidden kwargs (e.g., whether `guidance_scale`, `true_cfg_scale`, `negative_prompt`, `reference_images`, or frame-count alignment `4n+1` apply) and resolution/dimension alignment (multiple of 16 or 32 px).
   - Common failure modes and troubleshooting tips.
2. **Prompting guide (for Local LLM expansion):**
   - Image models: add a section to [`docs/context/prompt-engineering.md`](prompt-engineering.md) (and if the model uses a structured JSON schema, add a dedicated `docs/context/<model-slug>-json.md`).
   - Video / specialized models: add `docs/context/<model-slug>-prompting.md` (mirroring `wan22-prompting.md`).
3. **Register in indexes:**
   - Add entries to [`docs/context/README.md`](README.md) and [`AGENTS.md`](../../AGENTS.md).

---

## 2. Rust Core Registry, Capabilities & Presets

1. **[`src/project.rs`](../../src/project.rs):**
   - Add variant to `ModelAdapter` enum. **Serde wire-ID trap:** `#[serde(rename_all = "snake_case")]` splits on every capital letter (e.g., `MmAudio` → `mm_audio`, `AudioLdm2` → `audio_ldm2`, `MiniMaxH3` → `mini_max_h3`). Whenever `snake_case` differs from `ModelAdapter::id()`, add an explicit `#[serde(rename = "<id>")]` so serialized JSON matches Python's `ADAPTERS` key verbatim, and add the new variant to the serde wire-ID parity list in `project::tests::infer_for_model_routes_all_supported_families_cleanly`.
   - Update `ModelAdapter::id()`, `ModelAdapter::label()`, `ModelAdapter::supported_categories(model_id)` (return multiple categories like `[VideoGeneration, AudioGeneration]` for omni/joint models so they appear in every applicable dropdown), `ModelAdapter::infer_for_model(kind, model_id)`, and `ModelAdapter::infer_for_audio_model(model_id)` if audio-capable (ensure case-insensitive substring matching doesn't collide with existing models).
   - Update `ModelAdapter::capabilities(model_id)` (`uses_prompt`, `uses_negative_prompt`, `uses_guidance_scale`, `uses_true_cfg_scale`, `uses_flow_shift`, `uses_scheduler`, `uses_lora_weights`, `uses_prompt_format`, `uses_video_timing`, `is_audio_model`, `is_video_conditioned_audio`, etc.), plus `WorkItem::has_builtin_video_audio()` if the video model natively outputs synchronized audio.
   - If the model supports negative prompt expansion via Local LLM, verify `WorkItem::needs_prompt_expansion()` / `VideoAudioConfig::needs_prompt_expansion()`.
   - If the model introduces a new `PromptFormat` or tuning field, add it with `#[serde(default)]` for backwards compatibility with existing `project.json` files.
2. **[`src/workspace.rs`](../../src/workspace.rs):**
   - Add Aspect Ratio (`16:9`, `9:16`, `1:1`) × Size (`Small`, `Medium`, `Large`) pixel-aligned presets in `preset_dimensions_for_model()`.
   - Add guidance slider bounds/default, step slider bounds/default, and `max_reference_dim` presets.
   - Add the new adapter + pixel alignment (16 or 32) to `all_model_aspect_size_presets_are_valid_aligned_and_roundtrip` unit test.
3. **[`src/hardware.rs`](../../src/hardware.rs):**
   - Add VRAM / offload / quantization / dtype preflight rules in `evaluate_queue_compatibility()`.
   - Add auto-remediation rules in `auto_adjust_system_for_queue()` (for the preflight modal's one-click fix).
   - Add unit test coverage in `src/hardware.rs` tests.
4. **[`src/hf/cache.rs`](../../src/hf/cache.rs):**
   - Add pipeline class name(s) (from `model_index.json` / `modular_model_index.json` `_class_name` or `config.json` `architectures`/`model_type`) to `adapter_from_pipeline_class()` so HF Search `Supported only` filtering and local cache inspection recognize both official repos and custom-named fine-tunes.
   - Add repo-name keywords to `detect_supported_repo_id()` and `classify_model()` (keep audio markers checked before video markers so V2A Foley models like `HunyuanVideo-Foley` classify as `AudioGeneration`).
   - Add/update cache categorization & support unit tests if keyword ordering or manifest layout (`modular_model_index.json`) is subtle.

---

## 3. Local LLM Prompt Expansion & Vision I2T

1. **[`src/prompt_expand.rs`](../../src/prompt_expand.rs):**
   - Embed any new dedicated prompting guide with `include_str!("../docs/context/<guide>.md")` (if not already inside `prompt-engineering.md`).
   - Add match arm in `build_expansion_messages()` routing the new `ModelAdapter` to its guide, formatting rules, and negative-prompt rules.
   - If the model requires structured output validation (like Ideogram JSON) or JSON `{prompt, negative_prompt}` parsing, add its match arm in `parse_chat_completion_body()`.
   - Add match arm in `build_vision_describe_messages()` so Phase 0 Vision I2T tailors reference descriptions to the new model's prompting style.
   - Add unit tests verifying message routing and response parsing.

---

## 4. Python Worker Adapter & Dependencies

1. **Create `worker/adapters/<adapter_id>.py`:**
   - Implement `run_item(project_root, system, item, resolved_inputs, emit_status, emit_progress, cancel_check)` reusing helpers from `worker/common.py` (`load_pil_image`, `resize_to_multiple`, `apply_offload`, `resolve_device_and_dtype`, etc.).
   - Emit step progress (`emit_progress(step, total, msg)`) via pipeline `callback_on_step_end` and honor `cancel_check()` between steps.
   - Cache/reuse the loaded pipeline across consecutive items using the same `(adapter, model_id, device, dtype, offload, quant)` and free VRAM cleanly when switching models.
2. **Register in [`worker/adapters/__init__.py`](../../worker/adapters/__init__.py) & [`worker/tests/test_worker.py`](../../worker/tests/test_worker.py):**
   - Import the module and map the exact `ModelAdapter::id()` (which must match `serde_json::to_string(&adapter)`) → module in `ADAPTERS`.
   - Implement `run_audio(...)` as well as `run_item(...)` if the model supports audio generation or extraction, and add the adapter key to `expected` in `test_all_registered_adapters_expose_load_and_run_callables`.
3. **Python / system dependencies (if new packages or minimum versions are needed):**
   - Update [`src/deps.rs`](../../src/deps.rs) (`check_dependencies` probes + one-click installer package list).
   - Update [`docs/dependencies.md`](../dependencies.md) in the same change.
4. **Worker tests:**
   - Ensure `python3 -m compileall -q worker` and `python3 -m unittest discover -s worker/tests -v` pass (add unit tests for pure-Python helpers/validation where applicable).

---

## 5. UI & In-App Knowledge Base

1. **[`src/ui/workspace.rs`](../../src/ui/workspace.rs):**
   - Add recommended/fallback model ID entries in the model selector dropdown (around `model_picker_options` / adapter hints).
   - Wire any model-specific tuning controls (gated behind `caps.*` from `ModelAdapter::capabilities()`) in Simple Tuning mode with clear hover tooltips.
2. **[`src/docs_kb.rs`](../../src/docs_kb.rs):**
   - Add a concise section for the new model under the **Supported Models Deep Dive** (`models`) article (and any new concepts under `Prompting` / `Hardware` if applicable).

---

## 6. Public Repo Polish & Verification

Follow [`docs/context/repo-polish-checklist.md`](repo-polish-checklist.md):
- Update [`docs/dependencies.md`](../dependencies.md) (Models & Weights table + any new packages/env vars).
- Update [`README.md`](../../README.md) (Supported Models table + feature summary if major).
- Update [`docs/architecture.md`](../architecture.md) if pipeline phases or worker capabilities changed.
- Add an entry under `[Unreleased]` in [`CHANGELOG.md`](../../CHANGELOG.md).
- Run the full verification suite:
  ```sh
  cargo fmt --check
  cargo clippy --all-targets -- -D warnings
  cargo test
  cargo run -- --tree target/tree.json --settle
  python3 -m compileall -q worker
  python3 -m unittest discover -s worker/tests -v
  ```
