---
id: T-008
slug: work-item-and-system-config-schema
branch: feat/T-008-work-item-and-system-config-schema
assignee: local   # local | gemini
context:
  - docs/design/work-items-and-worker.md
  - docs/context/rust.md
files:
  - src/project.rs
  - src/queue.rs
  - src/main.rs
---

## Goal
Extend `Project` with project-level `SystemConfig` (offload/VRAM/Python runtime tuning), composable `WorkItem` definitions (prompts, model, tuning, ordered/typed `WorkInput`s referencing either project assets or other work item outputs), and topological DAG queue planning with cycle detection.

## Constraints
- Follow `#![forbid(unsafe_code)]` and `AGENTS.md` rules.
- Preserve backward compatibility with existing `project.json` files (`#[serde(default)]` on all new fields).
- Keep all project paths strictly relative (`validate_relative_path`).

## Success Criteria
- `Project` serializes/deserializes `system: SystemConfig`, `work_items: Vec<WorkItem>`, and `prompts_dir: String` cleanly, loading legacy v1 `project.json` without error.
- `WorkInput` supports both `AssetFile { path, role }` and `WorkItemOutput { work_item_id, role }` (`Reference`, `FirstFrame`, `LastFrame`, `VideoClip`).
- `src/queue.rs` resolves a queued set of work item IDs into a valid topological execution order, detects cycles and missing references, and resolves `WorkItemOutput` paths automatically.
- Unit tests cover round-trip JSON, relative-path rejection, multi-stage DAG chains (Headshot -> Composite -> FLF2V Bridges -> Concat), and cycle errors.

## Verify
- `cargo fmt --check`
- `cargo clippy --all-targets -- -D warnings`
- `cargo test`
