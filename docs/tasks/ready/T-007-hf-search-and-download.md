---
id: T-007
slug: hf-search-and-download
branch: feat/T-007-hf-search-and-download
assignee: local   # local | gemini
context:
  - docs/context/rune.md
  - docs/context/rune-api.md
  - docs/context/rust.md
  - docs/context/huggingface.md
  - docs/dependencies.md
files:
  - Cargo.toml
  - docs/dependencies.md
  - src/hf/mod.rs
  - src/hf/hub.rs
  - src/hf/cache.rs
  - src/main.rs
---

## Goal
Add Hugging Face Hub model search (with live debounced autocomplete and use-case filtering) and background model downloads into the local HF cache directory, with live progress and cancellation reflected in the status bar.

## Constraints
- Follow `#![forbid(unsafe_code)]` and `AGENTS.md` rules.
- Depends on `T-005` (`ureq` + HF token resolution) and `T-006` (`ModelCategory` + `scan_hf_cache`).
- Never block the Rune UI thread with HTTP search or model downloads.
- Use `rune::Latest<T>` (or debounced request IDs) for search autocomplete so stale responses never overwrite newer queries.
- Never pass `HF_TOKEN` as a CLI argument; pass it only via HTTP `Authorization: Bearer` header or subprocess env var (`HF_TOKEN`).
- If adding any helper crate (e.g., `urlencoding`), update `docs/dependencies.md` in the same change.

## Design Spec
- `src/hf/hub.rs`:
  - `HubModelResult` struct: `repo_id: String`, `pipeline_tag: Option<String>`, `category: ModelCategory`, `downloads: u64`, `likes: u64`, `gated: bool`.
  - `search_models(query: &str, category_filter: Option<ModelCategory>, token: Option<&str>, limit: usize) -> Result<Vec<HubModelResult>, HubError>`:
    - Queries `GET https://huggingface.co/api/models?search=<encoded>&limit=<limit>&sort=downloads&direction=-1` (plus optional `pipeline_tag` filter when a single use-case filter is active: `text-generation` for Local Inference, `text-to-image` / `image-to-image` for Image Generation, `text-to-video` / `image-to-video` for Video Generation).
    - Maps results to `ModelCategory` (pure helper `parse_search_results(body: &str)` tested offline).
  - Background downloader (`DownloadJob` / `DownloadEvent::{Progress, Done, Cancelled, Error}`):
    - Downloads the selected `repo_id` into the resolved HF cache directory (`HF_HOME` set from `AppConfig.hf_cache_dir` if configured):
      - Strategy: spawn `hf download <repo_id>` (or `.venv/bin/hf` if present) with `HF_TOKEN` in env and cancellation via `Arc<AtomicBool>` + child `kill()`/`wait()`, OR stream repo tree files from `https://huggingface.co/api/models/<repo_id>/tree/main` into the standard HF cache layout (`models--<org>--<repo>/{blobs,snapshots,refs}`) if `hf` CLI is unavailable.
      - Report clear gated-repo error message (`401`/`403`) instructing the user to sign in and accept the model license on huggingface.co.
- `src/main.rs` (`hf-drawer` Search & Download section):
  - Category filter pills (`All`, `Local Inference`, `Image Generation`, `Video Generation`, `key("hf-filter-...")`).
  - Search input (`key("hf-search-input")`) triggering debounced autocomplete queries as the user types (when query length >= 2).
  - Results list (`key("hf-search-results")`) showing repo ID, category badge, gated indicator, and **Download** button (`key("hf-download-<idx>")`) — disabled/marked `"Downloaded"` if already in local cache.
  - While a download is active, show ongoing progress in `status-bar` (e.g., `"Downloading black-forest-labs/FLUX.2-klein-9b-kv..."`) and a **Cancel** button (`key("hf-download-cancel")`); on completion, automatically re-run `scan_hf_cache` so the model appears in the local cache list.

## Success Criteria
- Offline unit tests verify URL query construction, `parse_search_results` JSON decoding, pipeline-tag → `ModelCategory` mapping, and download state-machine transitions (`Idle` → `Downloading` → `Done`/`Cancelled`/`Error`).
- Typing in `hf-search-input` updates search state cleanly without blocking frame renders, and category filter pills narrow displayed results.
- Clicking Download dispatches background download work, updates `status-bar`, supports cancellation without leaking child processes/threads, and refreshes the downloaded models list on completion.
- Headless UI tests verify search input, category filter switching, and result/download button rendering.

## Verify
- `cargo fmt --check`
- `cargo clippy --all-targets -- -D warnings`
- `cargo test`
- `cargo run -- --snap target/T-007-hf-search.png --scene hf`
- `cargo run -- --tree target/T-007.json --settle`
