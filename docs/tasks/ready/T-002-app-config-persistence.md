---
id: T-002
slug: app-config-persistence
branch: feat/T-002-app-config-persistence
assignee: local   # local | gemini
context:
  - docs/context/rune.md
  - docs/context/rune-api.md
  - docs/context/rust.md
  - docs/dependencies.md
files:
  - Cargo.toml
  - docs/dependencies.md
  - src/config.rs
  - src/main.rs
---

## Goal
Add persistent cross-platform application configuration (`AppConfig`) for non-project settings (theme, linked projects list, active/last project path, optional HF cache override) and wire it into the top-pinned Settings (gear) menu off the UI thread.

## Constraints
- Follow `#![forbid(unsafe_code)]` and `AGENTS.md` rules.
- Depends on `T-001` (shell layout & `menu-settings` drawer).
- Add minimal crates (`serde` with `derive`, `serde_json`) to `Cargo.toml` and update `docs/dependencies.md` in the same change.
- Never store secrets (such as HF tokens) in `AppConfig`.
- Never run disk I/O (`std::fs`) on the Rune UI thread; run config load/save via `rune::task::spawn` + `Waker` + `poll`, keeping `poll` idle-quiet.
- Gate OS-specific config directory logic with `#[cfg(target_os = "macos")]` (`~/Library/Application Support/ligma/config.json`) and `#[cfg(target_os = "linux")]` (`$XDG_CONFIG_HOME/ligma/config.json` or `~/.config/ligma/config.json`).

## Design Spec
- `src/config.rs`:
  - `AppConfig` struct (`Serialize`, `Deserialize`, `Clone`, `Debug`, `PartialEq`):
    - `schema_version: u32` (default `1`)
    - `dark_mode: bool` (default `true`)
    - `linked_projects: Vec<LinkedProject>` (`name: String`, `path: PathBuf`)
    - `last_project_path: Option<PathBuf>`
    - `hf_cache_dir: Option<PathBuf>`
  - `default_config_path() -> PathBuf` (cross-platform) and `load_from(path: &Path) -> Result<AppConfig, ConfigError>` / `save_to(path: &Path, cfg: &AppConfig) -> Result<(), ConfigError>` (atomic write via temp file in same dir + rename; creates parent dirs).
  - Helpers: `link_project(&mut self, name: String, path: PathBuf)` (deduplicates by path, moves most recent to top) and `unlink_project(&mut self, path: &Path)`.
- `src/main.rs`:
  - Load `AppConfig` asynchronously on startup (`setup` + `Waker` + `poll`) and apply `dark_mode` once loaded; update `status-bar` cleanly on load/save/error.
  - Keep the **Gear icon** pinned at the top of `menu-bar`. Inside the Settings drawer, expose global settings (Dark/Light theme switch persisted on change, read-only config file path display, and linked projects count).

## Success Criteria
- Missing config file cleanly returns `AppConfig::default()` without error.
- `save_to` + `load_from` round-trips all fields atomically in a temporary directory.
- `link_project` deduplicates paths and `unlink_project` removes matching entries.
- Toggling theme in the Settings drawer updates UI state and triggers an async save with status bar feedback.
- `docs/dependencies.md` lists `serde` and `serde_json`.

## Verify
- `cargo fmt --check`
- `cargo clippy --all-targets -- -D warnings`
- `cargo test`
- `cargo run -- --snap target/T-002-settings.png --scene settings`
- `cargo run -- --tree target/T-002.json --settle`
