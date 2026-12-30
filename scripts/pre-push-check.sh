#!/usr/bin/env bash
# Local pre-push verification script mirroring `.github/workflows/ci.yml`.
# Run before pushing (or before kicking off a `ci/preflight` shadow run).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if ! command -v cargo >/dev/null 2>&1 && [ -x /opt/homebrew/opt/rustup/bin/cargo ]; then
  export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
fi

echo "==> [1/7] cargo fmt --check"
cargo fmt --check

echo "==> [2/7] cargo clippy --all-targets -- -D warnings"
cargo clippy --all-targets -- -D warnings

echo "==> [3/7] cargo test"
cargo test

echo "==> [4/7] Headless UI tree smoke check (all scenes, zero Rune layout warnings)"
cargo build
python3 - <<'PY'
import json, pathlib, subprocess, sys

exe = "./target/debug/ligma.exe" if sys.platform == "win32" else "./target/debug/ligma"
scenes = [
    s.strip()
    for s in subprocess.check_output([exe, "--list-scenes"], text=True).splitlines()
    if s.strip()
]
assert scenes, "no scenes returned by --list-scenes"
for sc in scenes:
    out = pathlib.Path(f"target/tree-{sc}.json")
    subprocess.run([exe, "--scene", sc, "--tree", str(out), "--settle"], check=True)
    data = json.loads(out.read_text(encoding="utf-8"))
    warnings = data.get("warnings", [])
    if warnings:
        raise SystemExit(
            f"Scene `{sc}` emitted {len(warnings)} Rune layout warning(s):\n"
            + "\n".join(str(w) for w in warnings)
        )
print(f"Verified {len(scenes)} scenes with 0 Rune layout warnings.")
PY

echo "==> [5/7] python3 -m compileall -q worker"
python3 -m compileall -q worker

echo "==> [6/7] ruff check worker"
if command -v ruff >/dev/null 2>&1; then
  ruff check worker
elif command -v pipx >/dev/null 2>&1; then
  pipx run ruff check worker
else
  echo "Error: ruff is not installed (install with: brew install ruff  or  pip install ruff)" >&2
  exit 1
fi

echo "==> [7/7] Python worker unit tests (stdlib-only + .venv if present)"
python3 -m unittest discover -s worker/tests -v
if [ -x ".venv/bin/python" ]; then
  echo "==> Running worker unit tests in .venv (image/CV/PyTorch coverage)"
  .venv/bin/python -m unittest discover -s worker/tests -v
fi

echo "All local pre-push checks passed!"
