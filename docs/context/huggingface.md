# Hugging Face Auth, Cache Scanning & Hub Downloads (`src/hf/`)

Shipped pure-Rust Hugging Face subsystem (`src/hf/{auth.rs, cache.rs, hub.rs, suggested.rs}`) running all network/disk I/O off the Rune UI thread.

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
- **Folder parsing:** Scans `models--<org>--<repo>` directories, resolves symlinked `blobs/` sizes accurately without double-counting, and collects selectable `.gguf` files (excluding `*mmproj*.gguf` projectors using UTF-8-safe byte checks).
- **Adapter & category detection:**
  1. Inspects `model_index.json` / `modular_model_index.json` `_class_name` → `models::adapter_from_pipeline_class()`.
  2. Inspects `config.json` `architectures` / `model_type` (e.g., `MusicGen`, `Bark`).
  3. Falls through to strict `models::detect_supported_repo_id()` (GGUF diffusion, V2A Foley, `ModularPipeline` like `MiniMax-H3`, custom subclasses).
  4. Non-empty `.gguf` files → `ModelCategory::LocalInference` (`llama-server`).
- **Multi-capability models:** `supported_categories` populates `[VideoGeneration, AudioGeneration]` for `MiniMax-H3` and `LTX-2.x` (`Vid+Aud` badge).
- **Incomplete download detection:** Detects unresolved `.incomplete` blobs (ignoring superseded ones whose completed blob exists) and missing weight shards (`incomplete: true`), showing an `Incomplete · Resume` action and pruning stale `.incomplete` files on completion.

## Hub Search, Downloads & Suggested Models (`src/hf/hub.rs`, `src/hf/suggested.rs`)

- **Search (`GET /api/models`):** Debounced via `rune::Latest`, defaults to `Supported only` (`classify_hub_model()`), and supports category filters (`Image`, `Video`, `Audio`, `Text`).
- **Downloads:** Prefers `hf download` CLI (streaming `tqdm` progress and honoring cooperative cancellation), with a pure-Rust `ureq` HTTP fallback featuring read timeouts, URL path-segment encoding, `validate_bundle_rel_path`, `.part` temp files, and `written == expected_len` verification.
- **Suggested Models (`src/hf/suggested.rs`):** Curated ungated starter models across `Unsupported`, `LowVram`, `MidVram`, `HighVram`, and `Workstation` tiers covering Image, Video (`LTX-Video`, `Wan2.2-TI2V-5B-Diffusers`, `CogVideoX-2b`), Audio (`AudioLDM 2`, `MusicGen`, `MMAudio`, `TangoFlux`), Text LLM (`Qwen3-*-GGUF`), and Vision I2T (`Qwen2.5-VL-7B-Instruct-GGUF`).
