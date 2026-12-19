# T-005 — Summary

- **Branch:** `feat/T-005-hf-auth-and-menu` (merged locally to `main`, not pushed)
- **Commits:** `5ed08a3` feat(T-005): add Hugging Face menu and secure token auth via rune::credentials

## What changed
- Added `ureq = "3"` to `Cargo.toml` and documented it in `docs/dependencies.md`.
- Implemented `src/hf/mod.rs` and `src/hf/auth.rs` with OS keychain persistence (`rune::credentials::Credentials::system()`), read-only `HF_TOKEN` / `$HF_HOME/token` fallback resolution, pure `parse_whoami_username`, and off-UI-thread `whoami-v2` token verification.
- Added the `HF` rail item (`menu-hf`, below Settings and Projects) and `hf-drawer` authentication section using Rune's masked `SecretInput` (`hf-token-input`), clearing the in-memory token buffer immediately on Sign In.
- Added `"hf"` snapshot scene and unit tests for token parsing, keychain memory store round-trip, and UI auth flow.

## Verification
- `cargo fmt --check`: pass
- `cargo clippy --all-targets -- -D warnings`: pass
- `cargo test`: 16 passed
- Headless checks: `--snap target/T-005-hf.png --scene hf` and `--tree target/T-005.json --settle` passed with 0 a11y warnings; visually inspected PNG.
