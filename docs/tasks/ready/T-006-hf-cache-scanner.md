---
id: T-006
slug: hf-cache-scanner
branch: feat/T-006-hf-cache-scanner
assignee: local   # local | gemini
context:
  - docs/context/rune.md
  - docs/context/rune-api.md
  - docs/context/rust.md
  - docs/context/huggingface.md
files:
  - src/hf/mod.rs
  - src/hf/cache.rs
  - src/config.rs
  - src/main.rs
---

## Goal
Scan the local Hugging Face cache directory off the UI thread and display downloaded models inside the Hugging Face drawer, organized by use case (`Local Inference`, `Image Generation`, `Video Generation`).

## Constraints
- Follow `#![forbid(unsafe_code)]` and `AGENTS.md` rules.
- Depends on `T-002` (`AppConfig.hf_cache_dir`) and `T-005` (`hf-drawer`).
- Never scan the filesystem on the Rune UI thread; run cache scans via `rune::task::spawn` + `Waker` + `poll`.
- Compute disk sizes from `blobs/` (or deduplicated file metadata) so symlinked snapshots do not double-count storage; handle missing cache directories gracefully (return empty list, not an error).

## Design Spec
- `src/hf/cache.rs`:
  - `ModelCategory` enum (`Copy`, `Clone`, `Debug`, `PartialEq`, `Eq`, `Serialize`, `Deserialize`):
    - `LocalInference` (`"Local Inference"`)
    - `ImageGeneration` (`"Image Generation"`)
    - `VideoGeneration` (`"Video Generation"`)
    - `Other` (`"Other"`)
  - `CachedModel` struct: `repo_id: String`, `category: ModelCategory`, `size_bytes: u64`, `snapshot_count: usize`, `path: PathBuf`.
  - `resolve_hf_hub_dir(override_dir: Option<&Path>) -> PathBuf`: checks `override_dir` (appending `hub` if needed), then `$HF_HOME/hub`, then `~/.cache/huggingface/hub`.
  - `scan_hf_cache(hub_dir: &Path, overrides: &HashMap<String, ModelCategory>) -> Result<Vec<CachedModel>, CacheError>`:
    - Parses `models--<org>--<repo>` entries (`org/repo`).
    - Classifies each repo using `overrides` first, then `classify_model(repo_id, snapshot_files)`:
      - `VideoGeneration`: matches `wan`, `i2v`, `t2v`, `ti2v`, `video`, `ltx`, `cogvideo`, `hunyuanvideo`.
      - `ImageGeneration`: matches `flux`, `ideogram`, `qwen-image`, `sdxl`, `stable-diffusion`, or `model_index.json` (diffusers pipeline) without video markers.
      - `LocalInference`: matches `gguf` (non-image), `qwen`, `llama`, `mistral`, `gemma`, `phi`, or LLM `config.json` without `model_index.json`.
      - Fallback: `Other`.
    - Sums byte sizes under `<model_dir>/blobs` (falling back to snapshot regular files if `blobs/` absent).
  - Helper `format_bytes(bytes: u64) -> String` (e.g., `"12.8 GB"`, `"420 MB"`).
- `src/config.rs`:
  - Add optional `model_categories: HashMap<String, ModelCategory>` (with `#[serde(default)]`) so users/future UI can override auto-categorization cleanly.
- `src/main.rs`:
  - Trigger an async cache scan when opening the HF drawer (if not yet loaded) and on clicking **Refresh** (`key("hf-cache-refresh")`).
  - Render downloaded models inside `hf-drawer` in a scrollable region (`.min_h(0.0)` + bounded ancestor height) grouped under headings: **Local Inference**, **Image Generation**, **Video Generation** (and **Other** if non-empty), showing repo ID and human-readable disk size.
  - Report scan progress/counts in `status-bar` (e.g., `"HF cache: 4 models found"`).

## Success Criteria
- `scan_hf_cache` accurately parses synthetic temp HF cache dirs (`models--black-forest-labs--FLUX.2-klein-9b-kv`, `models--Wan-AI--Wan2.2-TI2V-5B-Diffusers`, `models--unsloth--Qwen-Image-Edit-2511-GGUF`, `models--Qwen--Qwen3-8B-GGUF`) into the expected `ModelCategory` buckets and computes blob sizes without double-counting symlinks.
- Missing HF cache directory returns an empty `Vec` without crashing or panicking.
- `hf-drawer` renders the three primary use-case sections (**Local Inference**, **Image Generation**, **Video Generation**) and updates cleanly when cache results arrive.
- `cargo test` covers cache parsing, classification heuristics, category overrides, and UI rendering.

## Verify
- `cargo fmt --check`
- `cargo clippy --all-targets -- -D warnings`
- `cargo test`
- `cargo run -- --snap target/T-006-hf-cache.png --scene hf`
- `cargo run -- --tree target/T-006.json --settle`
