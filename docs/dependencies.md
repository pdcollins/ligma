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
| `llama.cpp` (`llama-server` / `llama-cli`) | Planned (prompt expansion) | `brew install llama.cpp` | Build with `-DGGML_CUDA=ON` / `HIP` / `VULKAN`, or AUR `llama.cpp-*` | Local GGUF LLM server/CLI spawned per prompt-expansion task |
| Ollama *(alternative)* | Optional | `brew install ollama` | `sudo pacman -S ollama` | Alternative local LLM runner (`keep_alive: 0`) |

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
| `rune` | `git = "https://github.com/anomalyco/rune"`, `rev = "477074258972d2fed0321a2c11b7a625d91f47d7"`, `default-features = true`, `features = ["native-file-dialog"]` | Required | GPU UI framework, layout, text, OS native folder/file dialogs (`NSOpenPanel` / XDG FileChooser portal), app icon, headless CLI (`--snap`/`--tree`). No `[patch.crates-io]` needed. |
| `serde` | `1` (`features = ["derive"]`) | Required | Serialization/deserialization for `AppConfig` and portable `project.json` manifests. |
| `serde_json` | `1` | Required | JSON reading/writing for `AppConfig`, `Project`, and Hugging Face API payloads. |
| `ureq` | `3` | Required | Blocking pure-Rust HTTP/TLS client (run off UI thread) for Hugging Face Hub `whoami`, model search, downloads, and LAN client↔server job streaming. |

Verify:
```sh
rustc --version
cargo --version
cargo test
cargo run -- --snap target/ligma.png
```

*(Optional)* Check headless output exists at `target/ligma.png`.

---

## 3. Python Worker Environment (Required for Local Generation)

Lives in repo-local `.venv/` (gitignored). You can install everything automatically from inside **ligma** via **Settings → Runtime Dependencies → Install Required Dependencies** (which creates `.venv/`, detects CUDA/ROCm/MPS, installs PyTorch + `diffusers` + `transformers` + `accelerate` + `pillow` + `gguf` + `opencv-python` + `imageio` + `imageio-ffmpeg` + `bitsandbytes`, and verifies each package), or install manually below:

- **Python:** `3.10+` (macOS: `brew install python` or system Python; Arch: `sudo pacman -S python`).

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```

| Package | Status | Purpose |
| --- | --- | --- |
| `torch` | Planned | Tensor & GPU backend (`mps` on macOS Apple Silicon; `cuda` or `rocm` on Arch Linux) |
| `huggingface_hub[cli]` | Planned | Model downloads (`snapshot_download`, `hf_hub_download`), `hf` CLI, user auth |
| `diffusers` (`main` git) | Planned | `Flux2KleinKVPipeline`, `Ideogram46Pipeline`, `QwenImageEditPlusPipeline`, `WanImageToVideoPipeline` / `WanPipeline` (`pip install git+https://github.com/huggingface/diffusers.git`) |
| `transformers` (`>=5.18.0` for Ideogram 4.6; `>=4.51.3` for Qwen-Image-Edit) | Planned | Text/VLM encoders (`Qwen3`, `Qwen3-VL`, `Qwen2.5-VL`, `UMT5-XXL`) and optional prompt expansion |
| `accelerate` | Planned | Device placement, `enable_model_cpu_offload()`, `enable_group_offload()`, `enable_sequential_cpu_offload()` |
| `Pillow` | Planned | RGB image loading, resizing to 16/32 px grids, and saving PNG outputs |
| `gguf` | Planned (Qwen-Image-Edit) | Loading GGUF-quantized transformers via `GGUFQuantizationConfig` |
| `opencv-python` | Planned (Ideogram 4.6) | Image preprocessing required by `Ideogram46Pipeline` |
| `bitsandbytes` | Optional (≤16 GB VRAM) | 4-bit NF4 quantization (`BitsAndBytesConfig`) for `Ideogram-4.6-dev` / `FLUX.2-klein` on 12–16 GB GPUs |
| `imageio` + `imageio-ffmpeg` | Required (video) | Exporting WAN frames to MP4 via `export_to_video` |
| `ftfy` | Required (video) | Unicode prompt text normalization required by Diffusers `WanImageToVideoPipeline` / `WanPipeline` |
| `mlx-lm` *(alternative)* | Optional (macOS only) | Apple Silicon-only prompt-expansion alternative |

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
| `black-forest-labs/FLUX.2-klein-9b-kv` | Image (T2I & multi-ref edit) | Planned | 4-step distilled KV-cache model (`Flux2KleinKVPipeline`, ~29 GB BF16 full GPU; supports CPU offload/quant). |
| `black-forest-labs/FLUX.1-schnell` | Image (T2I fallback) | Optional | Lightweight 4-step FLUX.1 fallback (`FluxPipeline`, `guidance_scale=0.0`). |
| `ideogram-ai/Ideogram-4.6-dev` | Image (T2I, typography, surgical edit) | Planned | **Gated** non-commercial license (`Ideogram46Pipeline`, ~38 GB BF16; 12 GB VRAM via leaf-level group offload or 4-bit `bitsandbytes`). Optional 4-step LoRA: `akhaliq/Ideogram-4.6-dev-TurboTime`. |
| `Qwen/Qwen-Image-Edit-2511` + `unsloth/Qwen-Image-Edit-2511-GGUF` | Image (instruction edit) | Planned | Apache 2.0 (`QwenImageEditPlusPipeline`); load K-quant transformer GGUF (`Q4_K_M` 12.8 GB floor) + base VAE/Qwen2.5-VL. |
| `Wan-AI/Wan2.2-TI2V-5B-Diffusers` | Video (T2V & I2V) | Planned | 5B dense, 720p (`704x1280`), 121 frames / 24 fps (`WanImageToVideoPipeline` / `WanPipeline`, FP32 `AutoencoderKLWan`). |
| `Wan-AI/Wan2.2-I2V-A14B-Diffusers` | Video (I2V MoE) | Planned | 14B active MoE (dual `guidance_scale` / `guidance_scale_2`), 480p/720p, 81 frames / 16 fps. |
| `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` | Video (dev starter) | Optional | Lightweight 1.3B T2V checkpoint for smoke tests (`480x832`, 81 frames / 16 fps). |
| Local prompt-expansion LLM | Prompt expansion | Planned | GGUF via `llama-server` / `llama-cli` (or Ollama / `mlx-lm`); unloaded before diffusion loads. |

---

## 5. Environment Variables (Optional / Planned)

| Variable | Status | Purpose |
| --- | --- | --- |
| `HF_HOME` | Planned | Override Hugging Face model cache directory |
| `HF_TOKEN` | Planned (gated models) | Auth token for gated checkpoints (prefer `rune::credentials::Credentials::system()` for desktop persistence; never commit) |
| `HF_CLIENT_ID` | Planned (OAuth PKCE) | Public OAuth app Client ID if browser sign-in is added (no client secret) |
| `LLAMA_SERVER_BIN` | Optional | Override path to `llama-server` binary if not on `PATH` |
| `PYTORCH_CUDA_ALLOC_CONF` | Planned (CUDA) | Set `expandable_segments:True` before `import torch` to reduce VRAM fragmentation across changing resolutions/ref counts |

---

## 6. LAN Client / Server Networking (Built-in, Pure Rust)

No extra crates or daemons are required for LAN Server Mode or `.ligma-bundle` project/job bundling.

| Port / Tool | Protocol | Default | Purpose |
| --- | --- | --- | --- |
| LAN Execution API | TCP | `47820` (configurable) | HTTP/1.1 API (`0.0.0.0:<port>`) for `/api/v1/info`, `/api/v1/queue`, job bundle upload, status polling, and output download. |
| LAN Auto-Discovery | UDP | `47821` | Broadcast discovery beacon (`LIGMA_DISCOVER_V1`) so laptops automatically find desktop servers on the local network. |
| `ufw` / `firewalld` + `pkexec` | Optional (Linux) | — | Used by Settings → **Initialize LAN** to open TCP `47820` & UDP `47821` if a local Linux firewall is active. |

---

## Maintenance Checklist

When adding or changing any dependency:
1. Update the relevant table above (exact version/rev, OS install command, status).
2. Add or update the verification command for it.
3. Update `docs/context/*.md` if a library API or pinned version changed.
