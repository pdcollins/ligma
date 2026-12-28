# Local LLM Prompt Expansion & Vision I2T (`src/prompt_expand/`)

Shipped task-by-task `llama-server` orchestration for **Phase 0 (Vision Image-to-Text)** and **Phase 1 (Primary + Audio Prompt Expansion)**. Always boots on loopback (`127.0.0.1:<free_port>`), runs all needed items in one batch, and shuts down before Phase 2 diffusion loads so 100% of VRAM is freed.

## Module Layout

- `src/prompt_expand/server.rs` — `ManagedServer` (wrapped via `worker/supervise.py`, 4s shutdown margin), `spawn_llama_server`, `wait_for_health`, `/v1/chat/completions` caller with `response_format` JSON Schema + HTTP 400 fallback retry, `expand_batch_prompts` (with topological upstream Clip N prompt continuity), `expand_single_work_item_prompt`, and `expand_single_audio_prompt`.
- `src/prompt_expand/story.rs` — Two-pass Story Director → Character Dataset Local LLM synthesis (`POST /api/v1/story-character`), extracting a Story Bible + Hero Portrait Prompt and synthesizing `8–64` Stage 2 shots in chunks of 8.
- `src/prompt_expand/vision.rs` — Recursive `resolve_cached_mmproj_path` (`*mmproj*.gguf`), 1024px image downscaling + base64 data URI encoding, `build_vision_describe_messages`, `describe_batch_references` (skips upstream images being regenerated in the same batch), and `describe_single_reference_image`.
- `src/prompt_expand/guides.rs` — Distilled runtime guides per model family & tier (`FLUX.3 Image Klein`, `FLUX.2-dev` 32B vs. `FLUX.2-klein` 9B/4B distilled vs. undistilled `base`, `Wan 2.2 I2V-A14B` 27B MoE vs. `TI2V-5B` vs. `Wan 2.1 1.3B`, `MiniMax-H3` 5-mode spec, `Qwen-Image` 20B vs. `2.1` 7B, `MlxAudio` Music vs. TTS, `SDXL`/`SD 1.5` Turbo), `effective_supports_negative` (delegating to `WorkItem`/`AudioWorkConfig` for `HunyuanVideo-1.5`, dual-CFG Wan A14B, and `true_cfg_scale`), exact encoder token/word budgets, ground-truth reference tokens (`Picture 1`, `<image1>`, `image 1`, `<Picture i>/<Video k>/<Audio j>`), adaptive stub-vs-tuner rules, and hardened `clean_llm_output`.
- `src/prompt_expand/ideogram_json.rs` — Strongly-typed canonical-key-order structs (`IdeogramT2iPrompt`, `IdeogramEditPrompt`), full constraint validator (`photo` XOR `art_style`, hex colors, `bbox` 0–1000 on T2I, zero `bbox` on Edit, compact length `<= 4,500` chars), and JSON Schema `response_format` builders.

## `llama-server` Launch Flags & Sampling

- **Text-only expansion:** `llama-server -m <gguf> --no-mmproj --host 127.0.0.1 --port <p> -c <ctx_size> -ngl <gpu_layers>` (default `-ngl auto`, `-c 8192`, `max_tokens 2048`).
- **Vision I2T:** `llama-server -m <gguf> --mmproj <mmproj_gguf> --image-max-tokens 1024 --host 127.0.0.1 --port <p> -c 8192 -ngl auto`. Fails fast if a cached Vision GGUF has no `*mmproj*.gguf`.
- **Chat completion request:** Sets `chat_template_kwargs: {"enable_thinking": false}`, `top_p: 0.9`, `min_p: 0.05`, `repeat_penalty: 1.05`, and `.http_status_as_error(false)` so 4xx/5xx server errors surface verbatim in Error Reports.
- **Output sanitization (`clean_llm_output`):** Strips `<think>...</think>`, `<thought>...</thought>`, unclosed `<think>` even at index `0`, orphaned `</think>`, conversational preambles/fences, and `"Prompt:"` / `"Expanded Prompt:"` labels while preserving double-quoted signage literals. Vision checks `finish_reason == "length"` and never leaks `reasoning_content`.

## Skip Caching & LAN RPCs

- **Content-hash skip caching:** `WorkItem::expansion_fingerprint` hashes prompt, `prompt_file`, `description`, `prompt_format`, inputs/descriptions, adapter/model, resolution, video timing, `guidance_scale`, `expand_negative_prompt`, and `llm_model_id`; unchanged items skip re-expansion automatically.
- **LAN Offloading:** Remote clients call `POST /api/v1/vision-describe`, `POST /api/v1/expand-prompt`, and `POST /api/v1/story-character` (Bearer-token authenticated, serialized behind `JobCoordinator::try_lock_llm_gpu()`, with client `server_bin` and `extra_args` stripped unconditionally on the server).
