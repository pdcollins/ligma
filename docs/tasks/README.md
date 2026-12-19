# Task Queue & Worker Loop (`docs/tasks/`)

Minimal Git-native workflow for one looping worker (local LLM or Gemini). No external tracker required.

## Folders

- `INBOX.md` — Rough feature ideas added by the user. Workers do **not** read or implement directly from `INBOX.md`.
- `ready/` — Atomic task packets ready for a worker (prepared from `INBOX.md` using `TEMPLATE.md`).
- `done/` — Completed task packets and their short `<id>-<slug>.summary.md` summaries.

## Worker Loop

1. Sync: `git checkout main && git pull`
2. Pick one packet from `docs/tasks/ready/` (lowest ID first). If none exist, stop.
3. Read only the packet, its listed `context:` files in `docs/context/`, and `AGENTS.md`.
4. Branch: `git checkout -b feat/<id>-<slug>`
5. Implement in discrete commits as logical parts finish (~100–150 lines soft guidance, not a hard limit). Prefix messages with the task ID, e.g. `feat(T-001): ...`, `test(T-001): ...`.
6. Verify acceptance criteria and run:
   - `cargo fmt --check`
   - `cargo clippy --all-targets -- -D warnings`
   - `cargo test`
   - For UI changes: `cargo run -- --snap target/<id>.png` and `--tree target/<id>.json --settle`
7. Complete on the feature branch:
   - Move `docs/tasks/ready/<id>-<slug>.md` to `docs/tasks/done/<id>-<slug>.md`.
   - Write `docs/tasks/done/<id>-<slug>.summary.md` using `SUMMARY_TEMPLATE.md` (text only; do not commit generated PNGs/media).
   - Commit the move + summary.
8. Push feature branch: `git push -u origin feat/<id>-<slug>`
9. Merge to `main` and push:
   - `git checkout main && git pull`
   - `git merge --no-ff feat/<id>-<slug>`
   - `git push origin main`
10. Repeat from step 1.

## Rules

- Do not force-push `main` or rewrite pushed history.
- Do not merge to `main` if verification fails.
- Update `docs/dependencies.md` whenever a task adds, removes, or bumps a dependency, system package, Python package, env var, or model.
- Keep diffs focused on the current task packet; put follow-up ideas in `INBOX.md`.
