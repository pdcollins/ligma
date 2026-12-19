# T-007 — Summary

- **Branch:** `feat/T-007-hf-search-and-download` (merged locally to `main`, not pushed)
- **Commits:** `c2c5068` feat(T-007): add debounced HF Hub search autocomplete and cancellable background downloads

## What changed
- Implemented `src/hf/hub.rs` with pure RFC 3986 query encoding, Hugging Face `/api/models` search + JSON parsing (`parse_search_results`, handling boolean and string `gated` values), pipeline-tag to `ModelCategory` mapping, category filtering, and cancellable background downloads (`download_model_to_cache` preferring `hf download` via env vars `HF_HOME`/`HF_TOKEN` and falling back to a pure-Rust `ureq` HF cache writer).
- Wired debounced autocomplete search (`rune::Latest` with 250 ms debounce, idle-quiet and headless-safe) into `hf-drawer`, along with use-case filter pills (`All`, `Local`, `Image`, `Video`), `Get` / `Cached` result rows, an active download progress banner with `Cancel`, and automatic cache rescan on completion.
- Added offline unit tests for query encoding, search JSON parsing, category filtering, and UI download/cancel lifecycle.

## Verification
- `cargo fmt --check`: pass
- `cargo clippy --all-targets -- -D warnings`: pass
- `cargo test`: 23 passed
- Headless checks: `--snap target/T-007-hf-search.png --scene hf` and `--tree target/T-007.json --settle` passed; visually inspected PNG (caught and fixed headless poll clearing scene fixtures and placeholder truncation).
