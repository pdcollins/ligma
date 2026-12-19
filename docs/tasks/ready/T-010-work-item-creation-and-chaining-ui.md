---
id: T-010
slug: work-item-creation-and-chaining-ui
branch: feat/T-010-work-item-creation-and-chaining-ui
assignee: local   # local | gemini
context:
  - docs/design/work-items-and-worker.md
  - docs/context/rune.md
  - docs/context/rune-api.md
files:
  - src/main.rs
  - src/project.rs
---

## Goal
Add UI controls in the workspace tree/toolbar to create, duplicate, delete, queue, and chain work items (binding inputs from project assets or prior work item outputs) and manage the execution queue.

## Constraints
- Follow `#![forbid(unsafe_code)]` and `AGENTS.md` rules.
- Depends on `T-008` and `T-009`.
- All buttons must include hover/press/pointer feedback and accessible labels.

## Success Criteria
- Users can add new Image, Video (I2V/FLF2V), or Concat work items from the workspace toolbar with sensible adapter/tuning defaults.
- Users can toggle work items into/out of the run queue, duplicate or delete work items, and chain an earlier work item's output as an input to a downstream item.
- Queue summary shows ordered count and exposes **Run Queue** / **Cancel** buttons.

## Verify
- `cargo fmt --check`
- `cargo clippy --all-targets -- -D warnings`
- `cargo test`
- `cargo run -- --snap target/T-010-queue.png --scene workspace`
