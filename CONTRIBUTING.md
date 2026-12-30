# Contributing to ligma

Thank you for considering contributing to **ligma**! We welcome bug reports, documentation improvements, new model adapters, UI refinements, and feature pull requests.

## Getting Started

1. Fork the repository and clone your fork locally.
2. Install prerequisites listed in [`docs/dependencies.md`](docs/dependencies.md) (Rust 2024 toolchain with `rustfmt` and `clippy`, plus `libxkbcommon` and `wayland` on Linux for windowed runs).
3. Create a feature branch from `main`:
   ```sh
   git checkout -b feat/my-change
   ```

## Coding Standards

- **No `unsafe` Rust:** `#![forbid(unsafe_code)]` is enforced crate-wide.
- **Cross-platform hygiene:** Keep code working on macOS, Linux, and Windows. Gate OS-specific code behind `#[cfg(target_os = "...")]`.
- **Never block the UI thread:** Subprocess execution, HTTP calls, model downloads, and disk I/O must run off the Rune UI thread (`rune::task::spawn`, `rune::Latest` + `Waker`).
- **Keep `poll` idle-quiet:** Return `true` only when visible UI state changed.
- **Pinned `rune` dependency:** Do not add `[patch.crates-io]`; keep `rune` pinned to a single commit revision in `Cargo.toml`.
- **Never commit secrets or weights:** Never commit tokens, `.venv/`, model weights, local paths, or generated `outputs/` media.
- **Follow the touch-point checklists:**
  - **Adding a new model or adapter?** Follow [`docs/context/adding-models.md`](docs/context/adding-models.md) so context docs, Rust `ModelAdapter`/presets/preflight/HF cache, `src/prompt_expand/`, the Python adapter, UI/KB, and public docs all stay in sync.
  - **Adding features, UI changes, or dependencies?** Follow [`docs/context/repo-polish-checklist.md`](docs/context/repo-polish-checklist.md) (`CHANGELOG.md`, `docs/dependencies.md`, `src/docs_kb.rs`, `README.md`, and refreshed `docs/media/` screenshots/`tour.gif` with no personal paths or hostnames).

## Verification Checklist (Before Opening a PR)

Run the full local suite — all checks run headlessly without a display server or GPU (or run `./scripts/pre-push-check.sh` to execute every check in one command):

```sh
./scripts/pre-push-check.sh
```

Or run individual checks manually:

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
python3 -m compileall -q worker
ruff check worker
python3 -m unittest discover -s worker/tests -v
```

For UI changes, also capture and inspect a headless snapshot:

```sh
cargo run -- --snap target/preview.png
cargo run -- --tree target/tree.json --settle
```

## Commit Conventions & Automated Releases

Merges to `main` automatically bump the SemVer tag (`vX.Y.Z`) and publish a GitHub Release via [`.github/workflows/release.yml`](.github/workflows/release.yml) based on Conventional Commit prefixes:

- `feat!:` / `fix!:` or `BREAKING CHANGE:` in commit body → **major** (`X+1.0.0`)
- `feat:` / `feat(scope):` → **minor** (`X.Y+1.0`)
- `fix:`, `perf:`, `refactor:`, `docs:`, `build:`, `chore:` (or other commits) → **patch** (`X.Y.Z+1`)
- Include `[skip release]` in the commit message to skip creating a release for trivial changes.

## License

By contributing, you agree that your contributions will be licensed under the [MIT License](LICENSE).
