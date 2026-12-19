# T-002 — Summary

- **Branch:** `feat/T-002-app-config-persistence` (merged locally to `main`, not pushed)
- **Commits:** `cf6008d` feat(T-002): add persistent AppConfig and async settings persistence

## What changed
- Added `serde` (`derive`) and `serde_json` to `Cargo.toml` and documented them in `docs/dependencies.md`.
- Implemented `src/config.rs` with cross-platform `default_config_path()` (macOS Application Support / Linux XDG config), `AppConfig` + `LinkedProject`, atomic temp-file + rename `save_to`, missing-file-safe `load_from`, and `link_project` / `unlink_project` helpers.
- Wired `setup` + `poll` + `rune::task::spawn` + `Waker` in `src/main.rs` so config loads/saves off the UI thread (skipped in headless runs for deterministic snapshots) and updated the top-pinned Settings drawer with config path and linked project count.

## Verification
- `cargo fmt --check`: pass
- `cargo clippy --all-targets -- -D warnings`: pass
- `cargo test`: 8 passed
- Headless checks: `--snap target/T-002-settings.png --scene settings` and `--tree target/T-002.json --settle` passed; visually inspected PNG (fixed path truncation inside config card).
