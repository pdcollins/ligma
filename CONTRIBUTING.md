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
- **Cross-platform hygiene:** Keep code working on both macOS (Apple Silicon) and Linux. Gate OS-specific code behind `#[cfg(target_os = "...")]`.
- **Never block the UI thread:** Subprocess execution, HTTP calls, model downloads, and disk I/O must run off the Rune UI thread (`rune::task::spawn`, `rune::Latest` + `Waker`).
- **Keep `poll` idle-quiet:** Return `true` only when visible UI state changed.
- **Pinned `rune` dependency:** Do not add `[patch.crates-io]`; keep `rune` pinned to a single commit revision in `Cargo.toml`.
- **Never commit secrets or weights:** Never commit tokens, `.venv/`, model weights, local paths, or generated `outputs/` media.
- **Update docs & README media:**
  - If you add/remove/bump a dependency, crate, package, port, or model, update [`docs/dependencies.md`](docs/dependencies.md).
  - If you add major features or change flagship UI screens, refresh [`README.md`](README.md) and regenerate affected `docs/media/` screenshots (`cargo run -- --snap docs/media/<scene>.png --scene <scene>`), keeping synthetic names free of personal paths or hostnames.

## Verification Checklist (Before Opening a PR)

Run the full local suite — all checks run headlessly without a display server or GPU:

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
python3 -m unittest discover -s worker/tests -v
```

For UI changes, also capture and inspect a headless snapshot:

```sh
cargo run -- --snap target/preview.png
cargo run -- --tree target/tree.json --settle
```

## License

By contributing, you agree that your contributions will be licensed under the [MIT License](LICENSE).
