---
id: T-004
slug: projects-menu-ui
branch: feat/T-004-projects-menu-ui
assignee: local   # local | gemini
context:
  - docs/context/rune.md
  - docs/context/rune-api.md
  - docs/context/rust.md
files:
  - src/main.rs
  - src/config.rs
  - src/project.rs
---

## Goal
Add a Projects (folder icon) section to the left main menu allowing users to view opened/linked projects, create a new project, open/link a project on disk, switch active projects, and save the active project—updating the title bar and status bar accordingly.

## Constraints
- Follow `#![forbid(unsafe_code)]` and `AGENTS.md` rules.
- Depends on `T-002` (`AppConfig.linked_projects`) and `T-003` (`src/project.rs`).
- Keep the **Gear icon** (`Settings`) pinned at the very top of `menu-bar`; place the **Folder icon** (`Projects`, `key("menu-projects")`, `.label("Projects")`) directly below it.
- Run all project create/load/save filesystem operations off the UI thread (`rune::task::spawn` + `Waker` + `poll`), never blocking the UI thread.
- Keep scrolling containers inside `col()` bounded with `.min_h(0.0)` and explicit parent height.

## Design Spec
- Extend `MenuTab` with `MenuTab::Projects`.
- Projects drawer (`key("projects-drawer")`):
  - **Active project bar:** Shows current project name & path (or `"No project open"`) plus a **Save** button (`key("project-save-btn")`) when a project is active.
  - **Linked projects list** (`key("linked-projects-list")`): Lists `AppConfig.linked_projects`; clicking an entry opens/switches to that project; includes an unlink (`×`) button per row.
  - **Create project form:** `text_input` for project name (`key("project-new-name")`) and directory path (`key("project-new-dir")`) + **Create** button (`key("project-create-btn")`).
  - **Open / link existing project:** `text_input` for directory or `project.json` path (`key("project-open-path")`) + **Open** button (`key("project-open-btn")`), plus `.on_drop_files(...)` on the drawer so dragging a project folder or `project.json` opens & links it.
- State synchronization:
  - Opening or creating a project sets `active_project`, updates the **title bar** to `ligma - <project_name>`, adds/promotes it in `AppConfig.linked_projects` + `last_project_path`, triggers async `AppConfig` save, and reports status in the **status bar** (e.g., `"Opened project: Demo"` or error message).
  - On app startup, if `AppConfig.last_project_path` is set and still exists, attempt to auto-open it off the UI thread (falling back gracefully to `"Untitled"` + status message if missing).
- Add a `"projects"` snapshot scene showing the Projects drawer open with sample linked projects.

## Success Criteria
- Gear icon remains above the Folder icon in `menu-bar`; clicking `menu-projects` opens the Projects drawer and clicking again collapses it.
- Opening/creating a project updates `title-bar` to `ligma - <project_name>`, updates `status-bar`, and persists the link to `AppConfig`.
- Unlinking a project removes it from the list and persists `AppConfig` without deleting files on disk.
- Unit tests (`rune::Runtime`) verify menu switching (Settings <-> Projects), title bar updates on active project change, and linked project list rendering.

## Verify
- `cargo fmt --check`
- `cargo clippy --all-targets -- -D warnings`
- `cargo test`
- `cargo run -- --snap target/T-004-projects.png --scene projects`
- `cargo run -- --tree target/T-004.json --settle`
- Inspect rendered PNG to verify sidebar list, forms, and title bar layout.
