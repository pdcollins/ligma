# T-003 — Summary

- **Branch:** `feat/T-003-project-data-model` (merged locally to `main`, not pushed)
- **Commits:** `00d7c79` feat(T-003): add portable Project schema and atomic disk I/O

## What changed
- Created `src/project.rs` defining the portable `Project` (`project.json`, schema version `1`), `ProjectPrompts`, `ProjectModels`, `WorkflowRef`, and `ProjectHandle`.
- Enforced strict relative-path validation (`validate_relative_path`) rejecting absolute paths, drive letters, backslashes, and `..` traversal so projects stay portable across machines and OSes.
- Implemented `Project::create`, `Project::load` (by directory or direct `project.json`), atomic `Project::save`, and `Project::to_export_json`, with unit tests in temporary directories.

## Verification
- `cargo fmt --check`: pass
- `cargo clippy --all-targets -- -D warnings`: pass
- `cargo test`: 12 passed
