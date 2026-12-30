## Summary
<!-- Describe what this PR changes and why. -->

## Type of Change
- [ ] Bug fix
- [ ] New feature / model adapter
- [ ] Refactor / cleanup
- [ ] Documentation / README

## Checklist
- [ ] `cargo fmt --check` passes
- [ ] `cargo clippy --all-targets -- -D warnings` passes
- [ ] `cargo test` passes
- [ ] `python3 -m compileall -q worker && ruff check worker && python3 -m unittest discover -s worker/tests -v` passes
- [ ] No `unsafe` code, secrets, local paths, or model weights committed
- [ ] Updated `CHANGELOG.md` (`[Unreleased]`) and `docs/dependencies.md` if crates/packages/models/ports changed
- [ ] Followed `docs/context/adding-models.md` if adding a new model/adapter
- [ ] Followed `docs/context/repo-polish-checklist.md` (updated `README.md`, `src/docs_kb.rs`, and `docs/media/` screenshots/`tour.gif` if UI/features changed)

## Screenshots (if UI changed)
<!-- Attach headless `--snap` PNGs for visual changes. -->
