---
id: T-001
slug: ui-shell-layout
branch: feat/T-001-ui-shell-layout
assignee: local   # local | gemini
context:
  - docs/context/rune.md
  - docs/context/rune-api.md
  - docs/context/rust.md
files:
  - src/main.rs
---

## Goal
Replace the starter placeholder UI with a VS Code / Antigravity-style application shell: centered title bar, collapsible left menu bar (starting with a top-pinned gear icon), vertically split workspace/preview main area, and bottom-anchored status bar.

## Constraints
- Follow `#![forbid(unsafe_code)]` and `AGENTS.md` rules.
- Keep changes minimal and scoped to `src/main.rs` (or a small `src/ui.rs` helper if needed).
- Remove old starter placeholders (`mode_bar`, `stage-prompt`, `stage-generation`, `stage-output`, `Backend: idle` pill, `Mode` enum).
- Respect Rune layout rules: explicit `.shrink()` / `.grow(1.0)` so panels don't overflow, `.min_h(0.0)` on vertical flex columns, `.label(...)` on icon-only buttons, and explicit `.key(...)` on every interactive/test-targeted region.
- Keep `poll` idle-quiet; no blocking I/O on the UI thread.

## Design Spec
- **Title bar** (`key("title-bar")`): Top full-width bar showing center-aligned `ligma - <project_name>` (use `"Untitled"` placeholder until a project is loaded).
- **Status bar** (`key("status-bar")`): Bottom anchored full-width bar showing left-aligned process status text (`state.status_text`, default `"Ready"`).
- **Menu bar / Main menu** (`key("menu-bar")` + `key("menu-drawer")`):
  - Left vertical icon rail with an extensible `MenuTab` enum (start with `MenuTab::Settings`, rendered with a gear icon/glyph pinned at the top, `key("menu-settings")`, `.label("Settings")`).
  - Clicking an icon toggles the collapsible drawer (`active_menu: Option<MenuTab>`): clicking the active tab collapses the drawer; clicking another switches tabs.
  - When `MenuTab::Settings` is open, show a clean Settings drawer stub (including the Light/Dark theme toggle).
- **Main area** (`key("main-split")`): Two panels split vertically side-by-side filling the remaining width/height:
  - Left panel (`key("workspace-panel")`): referred to as **workspace** (placeholder label for future editing controls).
  - Right panel (`key("preview-panel")`): referred to as **preview** (placeholder label for future output preview).
- **Window & scenes:** Bump default window size to a comfortable desktop shell size (e.g., `(1120.0, 720.0)`, `min_size: Some((720.0, 480.0))`) and expose scenes: `"default"` (drawer collapsed), `"settings"` (Settings drawer open), and `"light"` (light theme with drawer open).

## Success Criteria
- Old starter placeholder widgets (`mode-bar`, `stage-prompt`, `stage-generation`, `stage-output`) are removed.
- Title bar renders centered `ligma - Untitled`; status bar renders left-aligned status text anchored at the bottom.
- Clicking `menu-settings` opens `menu-drawer` and clicking it again collapses `menu-drawer`.
- `workspace-panel` sits to the left of `preview-panel` inside `main-split`, both bounded cleanly inside the viewport without overflow.
- Unit tests using `rune::Runtime` verify menu toggle/collapse, theme switch inside Settings, and spatial layout (`title-bar` above `main-split` above `status-bar`, `menu-bar` left of `workspace-panel` left of `preview-panel`).

## Verify
- `cargo fmt --check`
- `cargo clippy --all-targets -- -D warnings`
- `cargo test`
- `cargo run -- --snap target/T-001-default.png`
- `cargo run -- --snap target/T-001-settings.png --scene settings`
- `cargo run -- --tree target/T-001.json --settle`
- Inspect rendered PNGs to confirm alignment, spacing, and no clipping/overflow.
