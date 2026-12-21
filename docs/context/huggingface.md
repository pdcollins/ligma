# Hugging Face Auth, Cache Scanning, Variant Inspection & Hub Downloads (`src/hf/`)

Shipped pure-Rust Hugging Face subsystem (`src/hf/{auth.rs, cache.rs, hub.rs, suggested.rs, variants.rs}`) running all network/disk I/O off the Rune UI thread.

## Authentication (`src/hf/auth.rs`)

- **OAuth 2.0 + PKCE (primary):** Public OAuth 2.0 Authorization Code + PKCE (`S256`) loopback flow (`http://127.0.0.1:<ephemeral_port>/callback`, scopes `openid profile read-repos gated-repos`) configured via `HF_OAUTH_CLIENT_ID` (or runtime env override `LIGMA_HF_OAUTH_CLIENT_ID`). Stores access token in OS keychain (`ligma.huggingface`) plus refresh token & expiration metadata (`ligma.huggingface.oauth`), transparently rotating expired tokens via `POST https://huggingface.co/oauth/token` (`grant_type=refresh_token`).
- **Manual token fallback:** Compact collapsible **Or paste token ▸** section in the HF drawer and Welcome Tour for headless/CI or custom fine-grained tokens.
- **Token resolution order:**
  1. OS Keychain (`ligma.huggingface`, refreshing OAuth session automatically when within 5 minutes of expiry)
  2. `HF_TOKEN` environment variable
  3. Cached token file (`$HF_HOME/token` or `~/.cache/huggingface/token` via cross-platform `user_home_dir()`)
- **Verification:** `GET https://huggingface.co/api/whoami-v2` via `ureq` with `Authorization: Bearer <token>`. Never embeds credentials in `config.json` or `project.json`.

## Local Cache Scanning & Compatibility (`src/hf/cache.rs` + `src/models.rs`)

- **Hub root:** `resolve_hf_hub_dir(config.hf_cache_dir)` (`override/hub` → `$HF_HOME/hub` → `~/.cache/huggingface/hub`).
- **Folder parsing:** Scans `models--<org>--<repo>` directories, resolves symlinked `blobs/` sizes accurately without double-counting, records per-variant GGUF metadata (`gguf_variants`, summing multi-shard totals and detecting missing shards), companion Vision projectors (`mmproj_files`), and cached weight paths (`cached_weight_files`), and exposes `delete_cached_gguf_variant()` to remove a single quantization and prune unreferenced local/shared blobs (deleting the whole repo folder once no weight files remain).
- **Adapter & category detection:**
  1. Inspects `model_index.json` / `modular_model_index.json` `_class_name` → `models::adapter_from_pipeline_class()`.
  2. Inspects `config.json` `architectures` / `model_type` (e.g., `MusicGen`, `Bark`).
  3. Detects LoRA adapters (`ModelCategory::Lora`, kept separate from base-model dropdowns) via `.ligma-lora-meta.json`, `adapter_config.json`, `README.md` YAML frontmatter (`base_model`, `tags`, `instance_prompt`), `.safetensors` header metadata, or repo-ID tokens, resolving target adapter + architecture variant (`klein-9b` vs `klein-4b`, `wan-5b` vs `wan-14b`, `sd35-medium` vs `sd35-large`) and `supported` status.
  4. Falls through to strict `models::detect_supported_repo_id()` (GGUF diffusion, V2A Foley, `ModularPipeline` like `MiniMax-H3`, custom subclasses).
  5. Non-empty `.gguf` files → `ModelCategory::LocalInference` (`llama-server`).
- **Multi-capability models:** `supported_categories` populates `[VideoGeneration, AudioGeneration]` for `MiniMax-H3` and `LTX-2.x` (`Vid+Aud` badge).
- **Incomplete download detection & safe resume:** Detects unresolved `.incomplete` blobs (ignoring superseded ones whose completed blob exists, reporting `incomplete_bytes` and `incomplete_blob_count` with a one-click `clean_incomplete_blobs()` action) and missing weight shards (`incomplete: true`), persists the active `DownloadSelection` in `.ligma-download.json` across restarts, and reconstructs missing GGUF shard paths so **Incomplete · Resume** never falls back to a full-repo download on multi-variant GGUF repositories.

## Hub Search, Variant Inspection, Downloads & Suggested Models (`src/hf/hub.rs`, `src/hf/variants.rs`, `src/hf/suggested.rs`)

- **Search (`GET /api/models`):** Debounced via `rune::Latest`, normalizes pasted `https://huggingface.co/org/repo` URLs and merges exact `org/repo` lookups at the top of results, defaults to `Supported only` (`classify_hub_model()`), and supports category filters (`Image`, `Video`, `Audio`, `Text`).
- **Pre-download Variant Inspector (`src/hf/variants.rs`):** Clicking any search result, suggested model, or cached repo's **+ Add variant** fetches `GET /api/models/{repo_id}/tree/main?recursive=true` (falling back to `?blobs=true` and following `Link: rel="next"` pagination).
  - **GGUF repos:** Groups multi-shard GGUFs (`-00001-of-0000N.gguf`) by `(parent_dir, stem_without_shard)` into a single selectable variant with summed byte size while disambiguating duplicate quant names across subfolders/stems, buckets quants by bit width (`1b`–`16b`), detects companion `*mmproj*.gguf` projectors (default-included toggle + precision picker), computes local hardware fit (`VRAM` / `GPU+RAM` / `Too large`), and highlights a `★ Recommended` pick.
  - **Diffusers repos:** Detects redundant `.ckpt`, `.msgpack`, `.onnx*`, duplicate `.bin`, duplicate root single-file checkpoints, and `.fp16.safetensors` pairs to offer smaller targeted profiles alongside Full Repository.
- **Targeted Downloads:** Uses `DownloadSelection` (`FullRepo` or `Files`) — passing exact relative paths (or `--exclude` globs for large Diffusers profiles) to `hf download` CLI with `TQDM_POSITION=-1`, `HF_HUB_DISABLE_PROGRESS_BARS=0`, and `PYTHONUNBUFFERED=1` so `huggingface_hub` / `hf_xet` byte progress bars stay active on piped `stderr`, streaming chunked reads with ANSI stripping and Xet `Downloading bytes` / `Reconstructing` parsing; pure-Rust `ureq` HTTP fallback features byte-weighted progress, fast-resume skipping of matching completed shards, URL path-segment encoding, `validate_bundle_rel_path`, `.part` temp files, and `written == expected_len` verification.
- **Suggested Models (`src/hf/suggested.rs`):** Curated ungated starter models across `Unsupported`, `LowVram`, `MidVram`, `HighVram`, and `Workstation` tiers covering Image, Video (`LTX-Video`, `Wan2.2-TI2V-5B-Diffusers`, `CogVideoX-2b`), Audio (`AudioLDM 2`, `MusicGen`, `MMAudio`, `TangoFlux`), Text LLM (`Qwen3-*-GGUF`), and Vision I2T (`Qwen2.5-VL-7B-Instruct-GGUF`)—expanding through the same Variant Inspector with `preferred_quant()` hints so multi-quant GGUF suggestions never download the whole repo.
