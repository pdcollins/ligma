---
id: T-012
slug: rust-worker-bridge-and-queue-runner
branch: feat/T-012-rust-worker-bridge-and-queue-runner
assignee: local   # local | gemini
context:
  - docs/design/work-items-and-worker.md
  - docs/context/python-worker.md
  - docs/context/rune.md
  - docs/context/rust.md
files:
  - src/worker.rs
  - src/queue.rs
  - src/main.rs
---

## Goal
Implement the Rust worker bridge (`src/worker.rs`) and queue executor to spawn the local Python worker off the UI thread, execute queued work items in topological DAG order, stream step progress into work item rows and the status bar, and support cancellation.

## Constraints
- Follow `#![forbid(unsafe_code)]` and `AGENTS.md` rules.
- Depends on `T-008`, `T-010`, and `T-011`.
- Never block the Rune UI thread with subprocess waits or stdio reads; wake UI via `Waker`.
- Pass `HF_TOKEN` (if resolved from keychain/env) via subprocess environment variable, never CLI args.

## Success Criteria
- Running a queued 2-stage chain (work item A -> work item B using `WorkItemOutput(A)`) via `worker/main.py` with the `mock` adapter produces both artifacts on disk in order, streams progress events, and marks both items `Completed`.
- Cancelling mid-run stops remaining queue items cleanly and terminates/resets without zombie child processes.
- UI **Run Queue** and **Cancel** buttons update per-item statuses and `status-bar` live.

## Verify
- `cargo fmt --check`
- `cargo clippy --all-targets -- -D warnings`
- `cargo test`
