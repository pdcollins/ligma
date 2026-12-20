# Rust 2024 Cheat Sheet (for ligma)

Concise rules for this repo, distilled from Rune's `docs/rust-best-practices.md` and project defaults.

## Crate rules

- Edition: `2024` (default resolver `3`).
- `#![forbid(unsafe_code)]` at crate root and `[lints.rust] unsafe_code = "forbid"` in `Cargo.toml`.
- Keep modules small and cohesive (<800 non-test lines).
- Put tests next to code (`#[cfg(test)] mod tests`) or in sibling `tests.rs` files.
- Prefer pure functions and explicit enums over boolean-flag clusters.

## State & control flow

- Model multi-phase workflows (idle -> expanding -> generating -> done/error/cancelled) as one `enum`, with data scoped to the variant where it is valid.
- Prefer `match` exhaustiveness over `_ =>` catch-alls on internal enums.
- Use `Option` / `Result` combinators with lazy closures (`unwrap_or_else`, `ok_or_else`, `map_or_else`).

## Layout, ownership & allocations

- Avoid unnecessary `.clone()` in `view`; use `&'static str`, `Copy` enums, or `Arc<str>`/`Rc<str>` for shared text.
- Freeze immutable sequences as `Box<[T]>` / `Box<str>` / `Arc<[T]>`.
- Use `Vec::retain` and `VecDeque::pop_front` (not `Vec::remove(0)`).
- Box large cold `Error` payloads or oversized enum variants.
- In hot paths, reuse buffers (`clear` + reuse, `mem::take`) instead of reallocating per frame.
- Use `split_once` / iterators instead of `.split(...).collect::<Vec<_>>()`.
- Use `#[cold] #[inline(never)]` on rare error/slow helpers if needed.

## Strings & formatting

- Skip `format!` when a static string works.
- Prefer `is_ascii()` / `eq_ignore_ascii_case` for ASCII keys/extensions while keeping Unicode correctness for prompts and paths.
- Return `Cow<'_, str>` when a transform usually leaves input unchanged.

## Concurrency & I/O

- Never block the Rune UI thread with subprocess waits, `std::fs`, HTTP, or model loading.
- Bind `.lock()` / `.read()` / `.write()` results in a standalone `let` before `match` / `if let` / `while let` so the guard drops promptly.
- Run I/O and drop large buffers outside locks.
- Communicate with background workers via bounded channels + `rune::Waker` (or `rune::task::serve` / `rune::Latest`).
- Cross-platform paths: use `std::path::{Path, PathBuf}`, never hardcode `/Users/...`, `/home/...`, or shell strings.

## Cross-platform checks (macOS + Linux + Windows)

- Gate OS-specific APIs with `#[cfg(target_os = "macos")]` / `#[cfg(target_os = "linux")]` / `#[cfg(target_os = "windows")]` and ensure zero unused warnings on non-host targets.
- Check compilation, warnings, and tests:
  ```sh
  cargo check --all-targets
  cargo clippy --all-targets -- -D warnings
  cargo test
  ```
- Format with `cargo fmt`.
