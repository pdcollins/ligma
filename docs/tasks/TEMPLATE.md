---
id: T-000
slug: short-kebab-name
branch: feat/T-000-short-kebab-name
assignee: local   # local | gemini
context:
  - docs/context/rune.md
  - docs/context/rune-api.md
files:
  - src/main.rs
---

## Goal
One-sentence description of what to build.

## Constraints
- Follow `#![forbid(unsafe_code)]` and `AGENTS.md` rules.
- Keep changes minimal and scoped to the listed files.

## Success Criteria
- Concrete, testable behavior 1.
- Concrete, testable behavior 2.

## Verify
- `cargo fmt --check`
- `cargo clippy --all-targets -- -D warnings`
- `cargo test`
- (UI tasks) `cargo run -- --snap target/T-000.png` and `--tree target/T-000.json --settle`
