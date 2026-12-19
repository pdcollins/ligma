---
id: T-009
slug: workspace-horizontal-split-tree-editor
branch: feat/T-009-workspace-horizontal-split-tree-editor
assignee: local   # local | gemini
context:
  - docs/design/work-items-and-worker.md
  - docs/context/rune.md
  - docs/context/rune-api.md
  - docs/context/rust.md
files:
  - src/main.rs
---

## Goal
Split `workspace-panel` horizontally with an adjustable drag splitter: a scrollable Project Tree on top (System Config, Work Items with expandable children, Prompts, Assets, Outputs) and a multi-line Text Editor on the bottom for editing the selected item.

## Constraints
- Follow `#![forbid(unsafe_code)]` and `AGENTS.md` rules.
- Depends on `T-008`.
- Bound both top tree and bottom editor scroll areas with `.min_h(0.0)` and explicit ancestor heights.
- Horizontal splitter must use `Cursor::ResizeRow` and `.on_drag` updating `workspace_editor_split_frac` cleanly.

## Success Criteria
- `workspace-panel` renders `workspace-tree` above `workspace-horizontal-handle` above `workspace-editor`.
- Clicking a work item's Prompt, Negative Prompt, Inputs & Tuning JSON, or Project System Config in the tree loads it into the bottom multi-line text editor.
- Applying/saving edits in the bottom text editor updates the in-memory `Project` (with JSON validation feedback for config/tuning nodes) and persists via async project save.
- Headless tests and snapshots verify spatial ordering, tree selection, and editor syncing.

## Verify
- `cargo fmt --check`
- `cargo clippy --all-targets -- -D warnings`
- `cargo test`
- `cargo run -- --snap target/T-009-workspace.png --scene workspace`
- `cargo run -- --tree target/T-009.json --settle`
