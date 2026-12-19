# T-006 — Summary

- **Branch:** `feat/T-006-hf-cache-scanner` (merged locally to `main`, not pushed)
- **Commits:** `dea27f4` feat(T-006): add async HF cache scanner and use-case categorized model list

## What changed
- Implemented `src/hf/cache.rs` with `ModelCategory` (`LocalInference`, `ImageGeneration`, `VideoGeneration`, `Other`), `resolve_hf_hub_dir`, `parse_cache_repo_id`, `classify_model`, deduplicated blob size calculation (`scan_hf_cache`), and `format_bytes`.
- Added `model_categories` override map to `AppConfig` (`src/config.rs`).
- Wired off-UI-thread cache scanning on opening the HF drawer and clicking `Refresh` (`hf-cache-refresh`), displaying downloaded models grouped under **Local Inference**, **Image Generation**, and **Video Generation** with disk sizes and `status-bar` counts.
- Added unit tests covering synthetic HF cache directories, missing directories, classification heuristics, overrides, and UI rendering.

## Verification
- `cargo fmt --check`: pass
- `cargo clippy --all-targets -- -D warnings`: pass
- `cargo test`: 19 passed
- Headless checks: `--snap target/T-006-hf-cache.png --scene hf` and `--tree target/T-006.json --settle` passed; visually inspected PNG.
