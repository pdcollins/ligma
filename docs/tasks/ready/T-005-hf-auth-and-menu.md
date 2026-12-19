---
id: T-005
slug: hf-auth-and-menu
branch: feat/T-005-hf-auth-and-menu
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
  - src/hf/auth.rs
  - src/main.rs
---

## Goal
Add a Hugging Face (`HF`) option to the left main menu with secure token authentication (OS keychain via `rune::credentials`, plus `HF_TOKEN` / cached token detection) and `whoami` verification off the UI thread.

## Constraints
- Follow `#![forbid(unsafe_code)]` and `AGENTS.md` rules.
- Depends on `T-004` (extensible `MenuTab` rail with Settings at top and Projects below).
- Add a lightweight pure-Rust HTTP client crate (`ureq`) to `Cargo.toml` and update `docs/dependencies.md` in the same change.
- **Never** write HF tokens into `AppConfig` JSON, logs, or CLI arguments. Store user-entered tokens only in OS keychain via `rune::credentials::Credentials::system()`.
- **Never** call `Credentials::system()` or HTTP requests on the Rune UI thread; run all credential and network calls inside `rune::task::spawn` with `Waker` + `poll`.

## Design Spec
- `src/hf/auth.rs`:
  - `HfAuthState` enum: `SignedOut`, `Verifying`, `SignedIn { username: String, source: TokenSource }`, `Error(String)`.
  - `TokenSource` enum: `Keychain`, `EnvVar`, `CachedFile`.
  - Keychain service/key constants (e.g., service `"ligma.huggingface"`, account `"access_token"`).
  - `resolve_token() -> Option<(String, TokenSource)>`: checks keychain first, then `HF_TOKEN` env var, then `$HF_HOME/token` (or `~/.cache/huggingface/token`) read-only.
  - `verify_token(token: &str) -> Result<String, HfAuthError>`: calls `GET https://huggingface.co/api/whoami-v2` with `Authorization: Bearer <token>` and parses `name` from JSON response (extract parser into a pure function `parse_whoami_username(body: &str)` for offline unit tests).
  - `save_token(token: &str)` and `clear_token()` helpers using `Credentials::system()`.
- `src/main.rs`:
  - Extend `MenuTab` with `MenuTab::HuggingFace` (`key("menu-hf")`, `.label("Hugging Face")`, showing an HF glyph/badge below Projects).
  - HF drawer (`key("hf-drawer")`) Authentication section:
    - Shows current auth status (`Signed in as <username>` or `Not signed in`).
    - Token input field (`key("hf-token-input")`) + **Sign In** button (`key("hf-login-btn")`) when signed out; **Sign Out** button (`key("hf-logout-btn")`) when signed in.
    - Clears the in-memory token input buffer immediately after submitting login.
  - Updates `status-bar` during verification / sign-in / sign-out / auth errors.
  - Add an `"hf"` snapshot scene showing the HF drawer open.

## Success Criteria
- `menu-hf` opens and collapses `hf-drawer` below Settings and Projects in `menu-bar`.
- Pure unit tests verify `parse_whoami_username` (valid JSON, missing field, invalid JSON) and `HfAuthState` transitions without hitting the network.
- Token input buffer is cleared after submitting login, and no token is serialized into `AppConfig`.
- Headless UI tests verify `menu-hf` toggling and auth section rendering for signed-out and signed-in states.
- `docs/dependencies.md` documents the HTTP crate (`ureq`).

## Verify
- `cargo fmt --check`
- `cargo clippy --all-targets -- -D warnings`
- `cargo test`
- `cargo run -- --snap target/T-005-hf.png --scene hf`
- `cargo run -- --tree target/T-005.json --settle`
