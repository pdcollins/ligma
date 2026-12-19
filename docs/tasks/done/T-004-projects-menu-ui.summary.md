# T-004 — Summary

- **Branch:** `feat/T-004-projects-menu-ui` (merged locally to `main`, not pushed)
- **Commits:** `399ceef` feat(T-004): add Projects folder menu, async project create/open/save, and drag-and-drop

## What changed
- Added SVG Folder icon (`menu-projects`) directly below the top-pinned Settings Gear icon (`menu-settings`) in `menu-bar`.
- Built scrollable `projects-drawer` with active project card + Save action, linked projects list (open/switch + unlink), create-project form, open-from-disk form, and `.on_drop_files` folder/`project.json` drag-and-drop support.
- Wired async create/open/save project tasks off the UI thread, syncing `title-bar` (`ligma - <project_name>`), `status-bar`, and `AppConfig` (`linked_projects` + `last_project_path` auto-open on non-headless startup).
- Added `"projects"` snapshot scene and `Runtime` tests verifying rail order, tab switching, linked project rendering, and unlinking.

## Verification
- `cargo fmt --check`: pass
- `cargo clippy --all-targets -- -D warnings`: pass
- `cargo test`: 13 passed
- Headless checks: `--snap target/T-004-projects.png --scene projects` and `--tree target/T-004.json --settle` passed with 0 a11y warnings; visually inspected PNG.
