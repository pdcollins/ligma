# Dependencies & Install Guide

Single source of truth for everything needed to build and run **ligma** on **macOS** and **Arch Linux**.
Keep this file updated in the same commit/task whenever a crate, system package, Python package, or model is added, bumped, or removed.

Status legend: **Required** (needed today) · **Planned** (not wired in code yet) · **Optional**.

---

## Quick Walk-Through Order

1. System tools (OS packages)
2. Rust toolchain & `cargo test`
3. *(Planned)* Python `.venv` & PyTorch/diffusers
4. *(Planned)* Local model weights & cache env

---

## 1. System Tools & Runtime Libraries

| Dependency | Status | macOS | Arch Linux | Purpose |
| --- | --- | --- | --- | --- |
| `git` | Required | Xcode Command Line Tools (`xcode-select --install`) | `sudo pacman -S git` | Clone repo & fetch pinned Rune git dependency |
| C compiler / linker | Required | Xcode Command Line Tools | `sudo pacman -S base-devel` | Compiling/linking Rust binaries |
| `libxkbcommon` | Required (windowed) | — | `sudo pacman -S libxkbcommon` | Loaded via `dlopen` by Rune on Linux (not needed for `--snap`) |
| `wayland` | Required (windowed) | — | `sudo pacman -S wayland` | Loaded via `dlopen` by Rune on Linux (not needed for `--snap`) |
| `ffmpeg` | Planned (video) | `brew install ffmpeg` | `sudo pacman -S ffmpeg` | Encoding/inspecting WAN MP4 output (or via `imageio-ffmpeg`) |

Verify:
```sh
git --version
# macOS:
xcode-select -p
# Arch Linux:
pacman -Q libxkbcommon wayland
```

---

## 2. Rust Toolchain & Crates (Required)

- **Edition:** `2024` (Rune upstream tests on `1.99.1`; verified locally on `1.100.1`).
- **Components:** `clippy`, `rustfmt`.

Install via `rustup`:
```sh
# macOS (Homebrew alternative — binaries live in /opt/homebrew/opt/rustup/bin):
brew install rustup && rustup-init -y
# or official script on macOS / Arch Linux:
# Arch Linux: sudo pacman -S rustup && rustup default stable
rustup component add clippy rustfmt
```

> If `cargo` / `rustc` are not on `PATH` after Homebrew `rustup` install on macOS, add `/opt/homebrew/opt/rustup/bin` to your `PATH`.

### Crate dependencies (`Cargo.toml`)

| Crate | Version / Pin | Status | Notes |
| --- | --- | --- | --- |
| `rune` | `git = "https://github.com/anomalyco/rune"`, `rev = "477074258972d2fed0321a2c11b7a625d91f47d7"`, `default-features = true` | Required | GPU UI framework, layout, text, headless CLI (`--snap`/`--tree`). No `[patch.crates-io]` needed. |

Verify:
```sh
rustc --version
cargo --version
cargo test
cargo run -- --snap target/ligma.png
```

*(Optional)* Check headless output exists at `target/ligma.png`.

---

## 3. Python Worker Environment (Planned)

Not wired yet. Will live in repo-local `.venv/` (gitignored).

- **Python:** `3.10+` (macOS: `brew install python` or system Python; Arch: `sudo pacman -S python`).

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```

| Package | Status | Purpose |
| --- | --- | --- |
| `torch` | Planned | Tensor & GPU backend (`mps` on macOS Apple Silicon; `cuda` or `rocm` on Arch Linux) |
| `diffusers` | Planned | `FluxPipeline` (image) and `WanPipeline` (video) |
| `transformers` | Planned | Text encoders and optional local prompt expansion |
| `accelerate` | Planned | Device placement & `enable_model_cpu_offload()` |
| `imageio` + `imageio-ffmpeg` | Planned (video) | Exporting WAN frames to MP4 via `export_to_video` |

### Platform GPU check

```sh
# macOS (Apple Silicon):
pip install torch diffusers transformers accelerate
python -c "import torch; print('mps:', torch.backends.mps.is_available())"

# Arch Linux (NVIDIA CUDA — pick wheel matching your CUDA version at pytorch.org):
pip install torch diffusers transformers accelerate
python -c "import torch; print('cuda:', torch.cuda.is_available())"

# Arch Linux (AMD ROCm — install ROCm-enabled torch wheel per pytorch.org):
python -c "import torch; print('rocm/cuda:', torch.cuda.is_available())"
```

---

## 4. Models & Weights (Planned, Never Committed)

Keep weights outside Git (e.g., default `~/.cache/huggingface` or custom `HF_HOME`).

| Model ID / Tool | Mode | Status | Notes |
| --- | --- | --- | --- |
| `black-forest-labs/FLUX.1-schnell` | Image (FLUX) | Planned | Fast 4-step draft default (`guidance_scale=0.0`). May require Hugging Face login/license acceptance (`hf auth login` / `HF_TOKEN`). |
| `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` | Video (WAN) | Planned | Smaller starter video checkpoint for local dev (`export_to_video`, 16 fps). |
| Local prompt-expansion LLM | Prompt expansion | Optional | Candidate: local Ollama / `llama.cpp` server or small `transformers` instruct model (TBD). |

---

## 5. Environment Variables (Optional / Planned)

| Variable | Status | Purpose |
| --- | --- | --- |
| `HF_HOME` | Planned | Override Hugging Face model cache directory |
| `HF_TOKEN` | Planned (gated models) | Auth token for gated checkpoints (never commit to Git) |

---

## Maintenance Checklist

When adding or changing any dependency:
1. Update the relevant table above (exact version/rev, OS install command, status).
2. Add or update the verification command for it.
3. Update `docs/context/*.md` if a library API or pinned version changed.
