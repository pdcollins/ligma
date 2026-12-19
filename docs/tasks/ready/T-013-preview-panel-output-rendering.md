---
id: T-013
slug: preview-panel-output-rendering
branch: feat/T-013-preview-panel-output-rendering
assignee: local   # local | gemini
context:
  - docs/design/work-items-and-worker.md
  - docs/context/rune.md
  - docs/context/rune-api.md
files:
  - src/main.rs
---

## Goal
Render the selected work item's (or selected output file's) generated artifact in `preview-panel`, showing decoded image previews cleanly scaled to fit and metadata/open-path info for video outputs.

## Constraints
- Follow `#![forbid(unsafe_code)]` and `AGENTS.md` rules.
- Depends on `T-009` and `T-012`.
- Decode image files off the UI thread (`rune::task::spawn` + `Waker`) so large PNGs never hitch frames.

## Success Criteria
- Selecting a completed image work item or file under `Outputs` loads and displays its image preview in `preview-panel` with dimensions and relative path metadata.
- Selecting a video output (`.mp4`) displays clip metadata, output path, and status without blocking or crashing.
- Missing outputs display a clear empty-state hint ("Output not generated yet — queue and run this work item").

## Verify
- `cargo fmt --check`
- `cargo clippy --all-targets -- -D warnings`
- `cargo test`
- `cargo run -- --snap target/T-013-preview.png --scene workspace`
