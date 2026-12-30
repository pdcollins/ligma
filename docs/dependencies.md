# Dependencies & Install Guide

Single source of truth for everything needed to build and run **ligma** on **macOS**, **Linux** (Arch, Ubuntu/Debian, Fedora), and **Windows**.
Keep this file updated in the same commit/task whenever a crate, system package, Python package, or model is added, bumped, or removed.

Status legend: **Required** (needed to build/run) · **Optional** (extra features or hardware tiers).

---

## Quick Walk-Through Order

1. System tools (OS packages)
2. Rust toolchain & `cargo test`
3. Python `.venv` & PyTorch/`diffusers` (one-click inside Settings → Runtime Dependencies, or manual)
4. Local model weights & optional `llama-server` GGUF models

---

## 1. System Tools & Runtime Libraries

| Dependency | Status | macOS | Arch Linux | Ubuntu / Debian | Windows | Purpose |
| --- | --- | --- | --- | --- | --- | --- |
| `git` | Required | Xcode Command Line Tools (`xcode-select --install`) | `sudo pacman -S git` | `sudo apt install git` | [Git for Windows](https://git-scm.com/download/win) | Clone repo & fetch pinned Rune git dependency |
| C compiler / linker | Required | Xcode Command Line Tools | `sudo pacman -S base-devel` | `sudo apt install build-essential` | Visual Studio Build Tools (MSVC) | Compiling/linking Rust binaries |
| `libxkbcommon` | Required (Linux windowed) | — | `sudo pacman -S libxkbcommon` | `sudo apt install libxkbcommon0` | — | Loaded via `dlopen` by Rune on Linux (not needed for `--snap`) |
| `wayland` | Required (Linux windowed) | — | `sudo pacman -S wayland` | `sudo apt install libwayland-client0` | — | Loaded via `dlopen` by Rune on Linux (not needed for `--snap`) |
| `ffmpeg` | Required (video / audio mux / concat) | `brew install ffmpeg` | `sudo pacman -S ffmpeg` | `sudo apt install ffmpeg` | `winget install Gyan.FFmpeg` | Video + audio MP4 muxing (`Replace`/`Mix`), lossless clip concatenation, `ffprobe` duration/fps inspection |
| `gstreamer` + plugins | Optional (Linux native MP4 preview) | — (built-in `AVFoundation`) | `sudo pacman -S gstreamer gst-plugins-base gst-plugins-good gst-plugins-bad gst-libav` | `sudo apt install gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-plugins-bad gstreamer1.0-libav` | — (built-in `Media Foundation`) | Loaded via `dlopen` by Rune on Linux for native hardware-accelerated MP4 video+audio preview |
| `llama.cpp` (`llama-server`) | Optional (Prompt Expansion & Vision I2T) | `brew install llama.cpp` | Build with `-DGGML_CUDA=ON` / `HIP` / `VULKAN`, or AUR `llama.cpp-*` | Build from `llama.cpp` or download release binary | Download release binary from `ggml-org/llama.cpp` | Local GGUF LLM server spawned per Vision I2T / prompt-expansion task |
| Ollama *(alternative)* | Optional | `brew install ollama` | `sudo pacman -S ollama` | `curl -fsSL https://ollama.com/install.sh \| sh` | [ollama.com](https://ollama.com) | Alternative local LLM runner (`keep_alive: 0`) |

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
# Linux / macOS official installer: https://rustup.rs
# Arch Linux: sudo pacman -S rustup && rustup default stable
rustup component add clippy rustfmt
```

> If `cargo` / `rustc` are not on `PATH` after Homebrew `rustup` install on macOS, add `/opt/homebrew/opt/rustup/bin` to your `PATH`.

### Crate dependencies (`Cargo.toml`)

| Crate | Version / Pin | Status | Notes |
| --- | --- | --- | --- |
| `rune` | `git = "https://github.com/anomalyco/rune"`, `rev = "477074258972d2fed0321a2c11b7a625d91f47d7"`, `default-features = true`, `features = ["native-file-dialog", "ogg-audio"]` | Required | GPU UI framework, layout, text, OS native folder/file dialogs (`NSOpenPanel` / XDG FileChooser portal / Win32), native MP4 video & audio player (`rune::Player`, `AVFoundation` / `Media Foundation` / `GStreamer` + `ogg-audio`), app icon, headless CLI (`--snap`/`--tree`). No `[patch.crates-io]` needed. |
| `serde` | `1` (`features = ["derive"]`) | Required | Serialization/deserialization for `AppConfig`, `project.json` manifests, and LAN API payloads. |
| `serde_json` | `1` | Required | JSON reading/writing for `AppConfig`, `Project`, Hugging Face API, and JSONL worker IPC. |
| `ureq` | `3` | Required | Blocking pure-Rust HTTP/TLS client (run off UI thread) for Hugging Face Hub `whoami`, model search, downloads, `llama-server` calls, and LAN client↔server job streaming. |

Verify:
```sh
rustc --version
cargo --version
cargo test
cargo run -- --snap target/ligma.png
```

---

## 3. Python Worker Environment (Required for Local Generation)

Lives in repo-local `.venv/` when running inside a git checkout (`./worker/main.py` present), or automatically falls back to your OS app-data directory for packaged installs:
- **macOS:** `~/Library/Application Support/ligma/.venv` (config: `~/Library/Application Support/ligma/config.json`)
- **Linux:** `$XDG_DATA_HOME/ligma/.venv` or `~/.local/share/ligma/.venv` (config: `$XDG_CONFIG_HOME/ligma/config.json` or `~/.config/ligma/config.json`)
- **Windows:** `%LOCALAPPDATA%\ligma\.venv` (config: `%APPDATA%\ligma\config.json`)

You can install or update everything automatically from inside **ligma** via **Settings → Runtime Dependencies → Install Required Dependencies** (and **Check** / **Update** anytime). The installer creates `.venv/`, detects CUDA (Linux & Windows `cu126`), ROCm (Linux), or Apple Silicon MPS, pins `torch`/`torchvision`/`torchaudio` via a temporary `constraints.txt`, installs PyTorch + `torchaudio` + `diffusers` (git `main`) + `transformers` + `accelerate` + `peft` + `pillow` + `gguf` + `opencv-python-headless` + `spandrel` + `spandrel-extra-arches` + `safetensors` + `sentencepiece` + `protobuf` + `numpy` + `imageio` + `imageio-ffmpeg` + `av` + `ftfy` + `bitsandbytes` (Linux & Windows CUDA) + `soundfile` + `scipy` + `torchsde` + `librosa` + `einops` + `pyyaml` + `tiktoken` + macOS MLX packages (`mlx`, `mflux`, `mlx-audio`, `mlx-video-with-audio`) + optional `--no-deps` `mmaudio`, `hunyuanvideo_foley` (+ `audiotools`), and `tangoflux` (+ `datasets`), and verifies each package. Manual setup:

- **Python:** `3.10+` (macOS: `brew install python` or system Python; Arch: `sudo pacman -S python`; Ubuntu: `sudo apt install python3 python3-venv`; Windows: `winget install Python.Python.3.12`).

```sh
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
```

| Package | Status | Purpose |
| --- | --- | --- |
| `torch` + `torchvision` | Required (local gen) | Tensor & GPU backend (`mps` on macOS Apple Silicon; `cuda` or `rocm` on Linux; `cuda` on Windows) plus vision transforms |
| `huggingface_hub[cli]` | Required (local gen) | Model downloads (`snapshot_download`, `hf_hub_download`), `hf` CLI, user auth |
| `diffusers` (`main` git) | Required (local gen) | Image, video & audio pipelines: `Flux3DistilledModularPipeline`, `Flux3ModularPipeline`, `Flux2KleinKVPipeline`, `Flux2Pipeline`, `FluxPipeline`, `FluxKontextPipeline`, `Ideogram46Pipeline`, `QwenImageEditPlusPipeline`, `QwenImage21Pipeline`, `QwenImagePipeline`, `ZImagePipeline`, `StableDiffusionXLPipeline`, `StableDiffusion3Pipeline`, `StableDiffusionPipeline`, `HiDreamImagePipeline`, `WanImageToVideoPipeline`, `LTX2Pipeline`, `LTXPipeline`, `HunyuanVideo15Pipeline`, `CogVideoXPipeline`, `StableAudioPipeline`, `AudioLDM2Pipeline`, `MusicLDMPipeline` (`pip install git+https://github.com/huggingface/diffusers.git`) |
| `transformers` (`>=5.18.0` for Ideogram 4.6 / Qwen-Image-2.1; `>=4.51.3` for Qwen-Image-Edit) | Required (local gen) | Text/VLM encoders (`Qwen3`, `Qwen3-VL`, `Qwen2.5-VL`, `Mistral 3`, `Llama-3.1`, `UMT5-XXL`, `T5-XXL`, `CLIP`) and native audio models (`MusicgenForConditionalGeneration`, `BarkModel`) |
| `torchaudio` + `soundfile` + `scipy` + `torchsde` + `librosa` + `av` | Required (audio / omni-ref) | Audio tensor I/O, WAV writing, reference resampling, `StableAudioPipeline` SDE sampling, `AudioLDM2Pipeline`/`MusicLDMPipeline` audio helpers, and `PyAV` (`av`) media decoding for `MiniMax-H3` video/audio references (installed automatically by one-click `.venv` installer) |
| `mmaudio` / `hunyuanvideo_foley` / `tangoflux` | Optional (V2A Foley / Flow Audio) | Installed automatically by the one-click `.venv` installer using `--no-deps` alongside compatible runtime deps (`open-clip-torch`, `timm`, `torchdiffeq`, `tensordict`, `loguru`, `easydict`, `audiotools`, `datasets`, etc.) so modern PyTorch/Diffusers/Transformers/NumPy/Protobuf versions stay intact |
| `einops` + `pyyaml` + `tiktoken` | Required (local gen) | Tensor rearrangements, YAML configs, and fast tokenizer conversion across diffusion and audio adapters (installed automatically by one-click `.venv` installer) |
| `safetensors` + `sentencepiece` + `protobuf` + `numpy` | Required (local gen) | Safe tensor serialization, T5/UMT5/Mistral tokenization, and numerical array processing across PyTorch/OpenCV/audio pipelines |
| `peft` | Required (LoRA) | Installed automatically by the one-click `.venv` installer; required by Diffusers `load_lora_weights()` for LoRA adapters |
| `accelerate` | Required (local gen) | Device placement, `enable_model_cpu_offload()`, `enable_group_offload()`, `enable_sequential_cpu_offload()` |
| `Pillow` | Required (local gen) | RGB image loading, resizing to 16/32 px grids, and saving PNG outputs |
| `gguf` | Required (Qwen-Image-Edit / Wan GGUF / FLUX GGUF) | Loading GGUF-quantized transformers via `GGUFQuantizationConfig` |
| `opencv-python-headless` | Required (Ideogram 4.6 / Video Post-Process / Character Studio) | Image preprocessing (`Ideogram46Pipeline`), OpenCV YuNet 5-point face detection & yaw estimation, SFace ONNX (`opencv/face_recognition_sface`, ~37 MB auto-cached) identity consistency scoring (plus optional manual `pip install onnxruntime` for InsightFace ArcFace `w600k_r50.onnx`), optical-flow video stabilization, and video frame utilities (headless build avoids Qt/GUI bloat) |
| `spandrel` + `spandrel-extra-arches` | Optional (Video Post-Process) | Pure-PyTorch loader for 40+ super-resolution & face restoration models (SPAN, Real-ESRGAN, 4x-UltraSharp, AnimeVideo v3, Anime 6B, CodeFormer, GFPGAN) with zero `basicsr` / CUDA compilation (installed automatically by one-click `.venv` installer) |
| `bitsandbytes` | Optional (≤16 GB VRAM) | 4-bit NF4 quantization (`BitsAndBytesConfig`) for `Ideogram-4.6-dev`, `FLUX.2`, `FLUX.1`, `SD 3.5`, `HiDream-I1`, and `HunyuanVideo` v1 on 12–16 GB GPUs (CUDA on Linux/Windows; note `HunyuanVideo-1.5` does not use NF4) |
| `imageio` + `imageio-ffmpeg` | Required (video) | Exporting WAN frames to MP4 via `export_to_video` |
| `ftfy` | Required (video) | Unicode prompt text normalization required by Diffusers `WanImageToVideoPipeline` / `WanPipeline` |
| `mlx` + `mflux` + `mlx-audio` + `mlx-video-with-audio` | Optional (macOS Apple Silicon) | Native Apple Silicon MLX acceleration for FLUX.3 Image Klein, FLUX.2-klein, FLUX.1, Qwen-Image/Edit, Z-Image-Turbo, SeedVR2 upscaling, LTX-2, Wan 2.x, and MLX Audio (`Kokoro`, `Qwen3-TTS`, `Dia`, `Chatterbox`, `F5-TTS`, `Stable Audio`, `MiniMax Music`) with native 4/8-bit quantization (installed automatically by the one-click `.venv` installer on macOS MPS) |
| `diffusionkit` | Optional (macOS Apple Silicon) | Optional Apple MLX/CoreML pipeline for `argmaxinc/mlx-stable-diffusion-3.5-*` and `argmaxinc/mlx-FLUX.1-*` |
| `mlx-lm` *(alternative)* | Optional (macOS only) | Apple Silicon-only prompt-expansion alternative |

### Platform GPU check

```sh
# macOS (Apple Silicon):
python -c "import torch; print('mps:', torch.backends.mps.is_available())"

# Linux / Windows (NVIDIA CUDA or AMD ROCm):
python -c "import torch; print('cuda:', torch.cuda.is_available())"
```

---

## 4. Models & Weights (Downloaded Locally, Never Committed)

Keep weights outside Git (default `~/.cache/huggingface` or custom `HF_HOME`).

| Model ID / Tool | Mode | Status | Notes |
| --- | --- | --- | --- |
| `black-forest-labs/flux-3-image-klein` / `flux-3-image-klein-base` | Image (T2I, 10-ref edit & layout) | Supported (**Gated** — FLUX Kommunity License) | 5.6B flow-matching DiT + Qwen3-VL-4B (`Flux3DistilledModularPipeline` / `Flux3ModularPipeline` & native Apple Silicon `mflux`); 16-step distilled (no CFG) or 50-step Base (`guidance_scale=3.5`), up to 10 refs, `0–1000` bbox JSON, LoRA, GGUF/NF4 (~20.3 GB BF16 excluding redundant BFL single-file/`variants/*` weights). |
| `black-forest-labs/FLUX.2-klein-4B` | Image (starter T2I) | Supported (Welcome Tour) | Lightweight open 4-step starter model recommended by the Welcome Tour. |
| `black-forest-labs/FLUX.2-klein-9b-kv` | Image (T2I & multi-ref edit) | Supported | 4–8 step distilled KV-cache model (`Flux2KleinKVPipeline`, ~29 GB BF16 full GPU; supports CPU/group offload). |
| `black-forest-labs/FLUX.1-dev` / `FLUX.1-schnell` / `FLUX.1-Kontext-dev` | Image (T2I, Img2Img & Edit) | Supported (`dev`/`Kontext` **Gated**) | 12B rectified-flow models (`FluxPipeline`, `FluxImg2ImgPipeline`, `FluxKontextPipeline`); supports 4-bit NF4, GGUF, LoRA. |
| `black-forest-labs/FLUX.2-dev` / `diffusers/FLUX.2-dev-bnb-4bit` | Image (32B T2I) | Supported (**Gated**) | 32B DiT + Mistral 3 encoder (`Flux2Pipeline`); 4-bit NF4 + offload recommended on ≤24 GB GPUs. |
| `stabilityai/stable-diffusion-xl-base-1.0` (+ `RealVisXL`, `Juggernaut-XL`, `SDXL-Turbo`) | Image (T2I & Img2Img) | Supported | Fast ~3.5B open ecosystem (6–8 GB VRAM), negative prompts, schedulers, img2img `strength`, LoRA. |
| `stabilityai/stable-diffusion-3.5-large` / `large-turbo` / `medium` | Image (T2I & Img2Img) | Supported (**Gated**) | 2.5B–8.1B MMDiT-X (`StableDiffusion3Pipeline`), negative prompts, flow shift, 4-bit NF4, LoRA. |
| `stable-diffusion-v1-5/stable-diffusion-v1-5` (+ community fine-tunes) | Image (T2I & Img2Img) | Supported | Ultra-lightweight 512–768 px (`StableDiffusionPipeline`), 4–6 GB VRAM, schedulers, LoRA. |
| `Tongyi-MAI/Z-Image-Turbo` / `Tongyi-MAI/Z-Image` | Image (T2I & Img2Img) | Supported | Apache 2.0 6B single-stream DiT (`ZImagePipeline`); 8-step turbo photorealism & bilingual text, base CFG + negative prompt. |
| `Qwen/Qwen-Image-2.1` / `Qwen/Qwen-Image-2512` / `Qwen/Qwen-Image` | Image (T2I & multi-ref edit) | Supported | Apache 2.0; `2.1` (`QwenImage21Pipeline`) unifies T2I + up to 10-ref editing; `2512`/base (`QwenImagePipeline`) supports `true_cfg_scale` + GGUF. |
| `Qwen/Qwen-Image-Edit-2511` + `unsloth/Qwen-Image-Edit-2511-GGUF` | Image (instruction edit) | Supported | Apache 2.0 (`QwenImageEditPlusPipeline`); loads K-quant transformer GGUF (`Q4_K_M` 12.8 GB floor) + base VAE/Qwen2.5-VL. |
| `ideogram-ai/Ideogram-4.6-dev` | Image (T2I, typography, surgical edit) | Supported (**Gated**) | Non-commercial license (`Ideogram46Pipeline`, ~38 GB BF16; 12 GB VRAM via leaf-level group offload or 4-bit `bitsandbytes`). Optional 4-step LoRA: `akhaliq/Ideogram-4.6-dev-TurboTime`. |
| `HiDream-ai/HiDream-I1-Full` / `Dev` / `Fast` | Image (17B T2I) | Supported | MIT-licensed sparse DiT (`HiDreamImagePipeline`), 4-bit NF4, LoRA. |
| `Wan-AI/Wan2.2-TI2V-5B-Diffusers` | Video (T2V, I2V & FLF2V) | Supported | 5B dense, 720p (`704x1280`), 121 frames / 24 fps (`WanImageToVideoPipeline` / `WanPipeline`, FP32 `AutoencoderKLWan`). |
| `Wan-AI/Wan2.2-I2V-A14B-Diffusers` | Video (I2V MoE) | Supported | 14B active MoE (dual `guidance_scale` / `guidance_scale_2`), 480p/720p, 81 frames / 16 fps. |
| `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` | Video (dev starter) | Supported | Lightweight 1.3B T2V checkpoint for smoke tests (`480x832`, 81 frames / 16 fps). |
| `MiniMaxAI/MiniMax-H3` | Video + Audio (`t2va`, `fl2va`, `ref2va`) | Supported (Community License) | Omni-modal `ModularPipeline` (`17n+5` frames @ 24 fps, 5–15s, 32 px grid, 32 kHz stereo audio, guidance-distilled). Selectable for both Video generation and post-video Audio extraction (`ref2va`). Requires `diffusers >= 0.44` & `av`; 24+ GB VRAM + 64+ GB RAM recommended with `ComponentsManager` CPU offload. |
| `Lightricks/LTX-2.5-Diffusers` / `diffusers/LTX-2.3-Diffusers` / `Lightricks/LTX-Video` | Video & Audio-Video (T2V, I2V) | Supported | Fast `8n+1` frames on 32 px grid (`LTX2Pipeline` synchronized video + stereo audio MP4, also selectable in Audio dropdowns; lightweight 2B `LTXPipeline`). |
| `hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-*` / `tencent/HunyuanVideo` | Video (T2V, I2V) | Supported | `HunyuanVideo15Pipeline` / `HunyuanVideoPipeline`, `4n+1` frames, 480p/720p, VAE tiling, 4-bit NF4. |
| `zai-org/CogVideoX-5b` / `CogVideoX-5b-I2V` / `CogVideoX-2b` / `CogVideoX1.5-5B` | Video (T2V, I2V) | Supported | `CogVideoXPipeline` / `CogVideoXImageToVideoPipeline`, `4n+1` frames, 8/16 fps, 12–16 GB VRAM friendly. |
| `stabilityai/stable-audio-open-1.0` / `stable-audio-open-small` | Audio (SFX, Ambience & Music) | Supported (**Gated**) | `StableAudioPipeline`, 44.1 kHz stereo, negative prompts, up to 47s (`1.0`) or 11s (`small`), video-inferred duration. |
| `cvssp/audioldm2` / `audioldm2-large` / `audioldm2-music` / `ucsd-reach/musicldm` | Audio (SFX, Ambience & Music) | Supported (Ungated) | `AudioLDM2Pipeline` / `MusicLDMPipeline`, 16 kHz, negative prompts, 4–8 GB VRAM friendly. |
| `facebook/musicgen-small` / `medium` / `large` / `stereo-*` / `melody` | Audio (Music & Melody Ref) | Supported (Ungated) | `MusicgenForConditionalGeneration` / `MusicgenMelodyForConditionalGeneration`, 32 kHz, optional audio melody reference. |
| `hkchengrex/MMAudio` | Audio (Video-to-Audio Foley) | Supported (Optional `mmaudio` pkg) | Synchronizes Foley directly to rendered video frames + text + negative prompt (`44.1 kHz`). |
| `tencent/HunyuanVideo-Foley` | Audio (Video-to-Audio Foley) | Supported (Optional pkg) | High-fidelity 48 kHz video-synchronized Foley (`hunyuanvideo_foley`). |
| `declare-lab/TangoFlux` | Audio (Fast Flow SFX) | Supported (Optional `tangoflux` pkg) | 44.1 kHz rectified-flow text-to-audio in ~25–50 steps. |
| `suno/bark-small` / `suno/bark` | Audio (Speech & Vocals) | Supported (Ungated) | `BarkModel`, 24 kHz expressive speech, voice presets (`v2/en_speaker_*`), non-verbal cues (`[laughs]`, `[sighs]`, `[gasps]`, `[clears throat]`). |
| `mlx-community/Kokoro-82M-bf16`, `Qwen3-TTS-*`, `Dia-*`, `Chatterbox-*`, `F5-TTS-*`, `MiniMax-Music-*` | Audio (Apple Silicon MLX) | Supported (macOS Apple Silicon) | Native MLX speech/TTS, voice cloning, and music via `mlx-audio` (`ModelAdapter::MlxAudio`), plus MLX ports of `FLUX.3 Image Klein`, `FLUX.2-klein`, `FLUX.1`, `Qwen-Image/Edit`, `Z-Image-Turbo`, `LTX-2`, `Wan 2.x`, `Stable Audio`, and `SeedVR2` via `mflux` / `mlx-video`. |
| Local GGUF Prompt Expansion LLM | Prompt Expansion (Phase 1) | Optional | GGUF via `llama-server`; expands image, video, and audio prompts (with parent video visual context); unloaded before diffusion loads. |
| Local GGUF Vision I2T LLM (`*mmproj*.gguf`) | Reference Description (Phase 0) | Optional | Multimodal GGUF + projector via `llama-server --mmproj`; unloaded before Phase 1 / diffusion. |

---

## 5. Environment Variables (Optional)

| Variable | Status | Purpose |
| --- | --- | --- |
| `HF_HOME` | Optional | Override Hugging Face model cache directory |
| `HF_TOKEN` | Optional (gated models) | Auth token for gated checkpoints (prefer 1-click OAuth 2.0 PKCE sign-in stored in `rune::credentials::Credentials::system()` via the Hugging Face drawer; never commit) |
| `HF_OAUTH_CLIENT_ID` / `LIGMA_HF_OAUTH_CLIENT_ID` | Optional (HF OAuth) | Override the Hugging Face OAuth 2.0 PKCE application client ID used by browser sign-in |
| `LLAMA_SERVER_BIN` | Optional | Override path to `llama-server` binary if not on `PATH` |
| `PYTORCH_CUDA_ALLOC_CONF` | Optional (CUDA) | Set `expandable_segments:True` (default in `SystemConfig`) to reduce VRAM fragmentation across changing resolutions/ref counts |
| `PYTORCH_ENABLE_MPS_FALLBACK` | Optional (macOS MPS) | Automatically defaulted to `1` on macOS / MPS so PyTorch ops lacking Metal kernels fall back cleanly to CPU instead of raising `NotImplementedError` (override with `0` to debug) |

---

## 6. LAN Client / Server Networking (Built-in, Pure Rust)

No extra crates or daemons are required for LAN Server Mode or `.ligma-bundle` project/job bundling.

| Port / Tool | Protocol | Default | Purpose |
| --- | --- | --- | --- |
| LAN Execution API | TCP | `47820` (configurable) | Authenticated HTTP/1.1 API (`0.0.0.0:<port>`, `Authorization: Bearer <token>`) serving `/api/v1/info`, `/api/v1/queue`, `/api/v1/vision-describe`, `/api/v1/expand-prompt`, `POST /api/v1/story-character`, `POST /api/v1/jobs`, `GET /api/v1/jobs/<id>`, `POST /api/v1/jobs/<id>/cancel`, `POST /api/v1/jobs/<id>/items/<item_id>/cancel`, `DELETE /api/v1/jobs/<id>`, and `GET /api/v1/jobs/<id>/output?path=<rel>`. |
| LAN Auto-Discovery | UDP | `47821` | Broadcast discovery beacon (`LIGMA_DISCOVER_V1`) so laptops automatically find desktop servers on the local network. |
| `ufw` / `firewalld` + `pkexec` | Optional (Linux) | — | Used by Settings → **Initialize LAN** to open TCP `47820` & UDP `47821` if a local Linux firewall is active (Windows Firewall / macOS prompts are checked automatically). |

> **Platform telemetry note:** Live GPU utilization & VRAM/`GMEM` bars in the bottom-right Resource Monitor sample NVIDIA GPUs via `nvidia-smi` (Linux/Windows), AMD ROCm GPUs via header-aware `rocm-smi` CSV & `/sys/class/drm` sysfs (Linux), and Apple Silicon unified-memory GPU/`GMEM` + CPU via `ioreg` & `ps` (macOS, no `sudo`). Host CPU and RAM telemetry work on all platforms (macOS, Linux, Windows).

---

## Maintenance Checklist

When adding or changing any dependency:
1. Update the relevant table above (exact version/rev, OS install command, status).
2. Add or update the verification command for it.
3. Update `docs/context/*.md` if a library API or pinned version changed.
