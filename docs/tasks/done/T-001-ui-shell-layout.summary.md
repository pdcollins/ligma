# T-001 — Summary

- **Branch:** `feat/T-001-ui-shell-layout` (merged locally to `main`, not pushed)
- **Commits:** `58ab334` feat(T-001): implement VS Code / Antigravity shell layout

## What changed
- Replaced starter placeholders in `src/main.rs` with the VS Code / Antigravity application shell:
  - Centered top `title-bar` (`ligma - Untitled`).
  - Left `menu-bar` icon rail with top-pinned SVG Gear icon (`menu-settings`) toggling a collapsible `menu-drawer` with a Settings drawer stub and Dark/Light theme switch.
  - Vertically split `workspace-panel` (left) and `preview-panel` (right) inside `main-split`.
  - Bottom-anchored left-aligned `status-bar` (`Ready`).
- Added headless scenes (`default`, `settings`, `light`) and `rune::Runtime` layout/interaction tests.

## Verification
- `cargo fmt --check`: pass
- `cargo clippy --all-targets -- -D warnings`: pass
- `cargo test`: 3 passed
- Headless checks: `--snap target/T-001-default.png`, `--snap target/T-001-settings.png --scene settings`, and `--tree target/T-001.json --settle` passed; visually inspected both PNGs.
