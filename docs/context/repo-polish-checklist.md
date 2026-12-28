# Repo Polish & Feature-Change Touch-Point Checklist

Load this file whenever adding features, changing UI layout/behavior, adding dependencies/settings/endpoints, or preparing a release. Keep the repository presented as a polished, public open-source project on every change.

---

## Quick Touch-Point Matrix

| If your change touches... | Also update in the same change |
| --- | --- |
| **Any user-facing feature or fix** | [`CHANGELOG.md`](../../CHANGELOG.md) (`[Unreleased]` section) |
| **New model / adapter** | Follow [`docs/context/adding-models.md`](adding-models.md) end-to-end |
| **UI layout, new pane/modal, or flagship workflow** | [`src/scenes.rs`](../../src/scenes.rs) → re-snap affected `docs/media/*.png` → visually inspect PNGs → regenerate `docs/media/tour.gif` → update [`README.md`](../../README.md) |
| **New concept, setting, shortcut, or workflow** | In-app Knowledge Base in [`src/docs_kb.rs`](../../src/docs_kb.rs) + hover tooltips in `src/ui/` |
| **Crate, OS package, Python package, env var, port, or model** | [`docs/dependencies.md`](../dependencies.md) (and [`src/deps.rs`](../../src/deps.rs) if auto-checked/installed) |
| **Module structure, worker protocol, or LAN API** | [`docs/architecture.md`](../architecture.md) (and `docs/context/*.md` if a pinned API changed) |
| **OS-specific code or bundled paths** | Gate with `#[cfg(target_os = "...")]` for **macOS, Linux, and Windows**; verify no unused warnings on non-host OSes; keep `worker/` lookup compatible with packaged `.app`/`.tar.gz`/`.zip` layouts |
| **CI, build prerequisites, or release packaging** | [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml), [`.github/workflows/release.yml`](../../.github/workflows/release.yml), [`CONTRIBUTING.md`](../../CONTRIBUTING.md), [`README.md`](../../README.md) |
| **Commit message on `main`** | Use Conventional Commits to drive automatic SemVer tagging in `release.yml`: `feat!:` / `BREAKING CHANGE:` (major), `feat:` (minor), `fix:` / other (patch), or `[skip release]` to skip |

---

## README Writing Standards

Keep [`README.md`](../../README.md) concise, scannable, and focused on **what an end user cares about**:

- **Simple, user-facing prose**: Highlight core workflows — multi-modal generation (image, video, audio), guided editing, local AI prompt expansion & reference understanding, immutable queue/variations/history restore, built-in Hugging Face integration, and LAN client/server offloading.
- **No implementation noise**: Avoid dense parenthetical technical details in `README.md` (polling intervals, token bit-lengths, internal filenames like `.ligma-remote-job.json`, media backend names, raw 20-package Python lists, or pipeline class names). Put those details in [`docs/architecture.md`](../architecture.md), [`docs/dependencies.md`](../dependencies.md), [`CHANGELOG.md`](../../CHANGELOG.md), and [`src/docs_kb.rs`](../../src/docs_kb.rs).
- **Skip obvious baseline capabilities**: Don't spend top-level bullets on features users naturally expect and can already see in screenshots (e.g., built-in image/video/audio previews).
- **Supported Models collapsed & categorized**: Keep the Supported Models list inside a collapsed `<details>` block organized cleanly by category (**Image**, **Video**, **Audio**, **Local LLMs**).

---

## Refreshing Screenshots & `docs/media/tour.gif`

Showcase scenes live in [`src/scenes.rs`](../../src/scenes.rs) and use the `"Orange Cat by the Fireplace"` demo project + [`docs/media/demo-orange-cat.jpg`](../media/demo-orange-cat.jpg) so screenshots stay cohesive, visually populated, and free of personal paths, usernames, or hostnames.

1. Build and re-render all 14 showcase scenes headlessly (no display server required):
   ```sh
   cargo build
   ./target/debug/ligma --snap docs/media/workspace-tuning.png --scene tuning
   ./target/debug/ligma --snap docs/media/character-studio.png --scene character-studio
   ./target/debug/ligma --snap docs/media/story-studio.png --scene story
   ./target/debug/ligma --snap docs/media/lora-train.png --scene lora-train
   ./target/debug/ligma --snap docs/media/post-process.png --scene post-process
   ./target/debug/ligma --snap docs/media/concat.png --scene concat
   ./target/debug/ligma --snap docs/media/audio-tuning.png --scene audio-tuning
   ./target/debug/ligma --snap docs/media/networking.png --scene networking
   ./target/debug/ligma --snap docs/media/outputs-history.png --scene outputs-history
   ./target/debug/ligma --snap docs/media/huggingface.png --scene hf
   ./target/debug/ligma --snap docs/media/hf-loras.png --scene hf-loras
   ./target/debug/ligma --snap docs/media/knowledge-base.png --scene help
   ./target/debug/ligma --snap docs/media/preflight-warnings.png --scene preflight
   ./target/debug/ligma --snap docs/media/light-theme.png --scene light
   ```
2. **Inspect every re-rendered PNG** to check for clipped text, overlapping controls, empty preview panes, or personal info leakage.
3. Regenerate `docs/media/tour.gif` (10 frames) and `docs/media/social-banner.png` when flagship UI screens change (using `.venv/bin/python` or system Python with Pillow):
   ```sh
   .venv/bin/python -c "
   from PIL import Image
   frames = [
       'docs/media/workspace-tuning.png',
       'docs/media/character-studio.png',
       'docs/media/story-studio.png',
       'docs/media/lora-train.png',
       'docs/media/post-process.png',
       'docs/media/audio-tuning.png',
       'docs/media/networking.png',
       'docs/media/huggingface.png',
       'docs/media/knowledge-base.png',
       'docs/media/light-theme.png',
   ]
   imgs = [Image.open(f).convert('RGB').resize((960, 600), Image.Resampling.LANCZOS).quantize(colors=256, method=Image.Quantize.MEDIANCUT) for f in frames]
   imgs[0].save('docs/media/tour.gif', save_all=True, append_images=imgs[1:], duration=2200, loop=0, optimize=True)
   "
   ```

---

## Privacy & Open-Source Hygiene Checks

Before committing or cutting a release:
- Never commit secrets, API tokens, `.venv/`, model weights, `outputs/`, personal usernames, `/Users/<name>` or `/home/<name>` paths, or real machine hostnames (use synthetic names like `studio-user`, `Desktop RTX`, `studio-laptop`, `/projects/orange-cat-fireplace`).
- Never leave stale `"Planned"` / `"Future"` markers in docs for already-shipped features.
- Keep `#![forbid(unsafe_code)]` enforced and `rune` pinned to a single commit rev in `Cargo.toml`.

---

## Standard Verification Suite

Run all checks before finishing any task:

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo run -- --tree target/tree.json --settle
python3 -m compileall -q worker
python3 -m unittest discover -s worker/tests -v
```
