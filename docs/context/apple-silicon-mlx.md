# Apple Silicon MPS & Native MLX Inference

Reference for `ligma`'s Apple Silicon unified-memory execution across **PyTorch MPS** and native **MLX** (`mflux`, `mlx-video`, `mlx-audio`, `DiffusionKit`).

## Unified-Memory Architecture & Offloading

Apple Silicon shares one physical RAM pool between CPU and Metal GPU (~75% default wired ceiling via `iogpu.wired_limit_mb`). Traditional CUDA CPU offloading (`SequentialCpu`, `GroupLeaf`, `ModelCpu`) copies tensors within the same RAM pool and is bypassed on MPS/MLX. Instead, `ligma` uses:

| Mechanism | Backend | Behavior |
| --- | --- | --- |
| `OffloadMode::StagedUnload` / `staged_from_pretrained` / `run_modular_pipeline_staged` | PyTorch MPS & MLX (all adapters) | **PyTorch MPS / StagedUnload:** initializes heavy components as 0-byte `meta` skeletons (or unloaded `ModularPipeline` specs), materializes only the active stage (`text_encoder` → `transformer` → `transformer_2` → `vae`/`audio_vae`) via official `from_pretrained(..., low_cpu_mem_usage=True)`, and **evicts inactive heavy components completely out of RAM + Metal** between stages (`evict_module_to_meta` / `unload_components` + `gc.collect()` + `torch.mps.empty_cache()`), spilling LoRA/GGUF-modified weights to a temp safetensors directory when needed. Cuts `MiniMax-H3` peak RAM from ~134 GB → ~70–77 GB and `Wan 2.2 A14B` from ~65 GB → ~28 GB. **MLX:** enables `--low-ram` stage unloading + `mx.clear_cache()` between stages. |
| `PYTORCH_ENABLE_MPS_FALLBACK=1` | PyTorch MPS | Auto-defaulted on macOS / `DeviceMode::Mps` before `import torch` so ops without Metal kernels fall back cleanly to CPU instead of raising `NotImplementedError`. |
| `resolve_optimal_memory_fraction` (`torch.mps.set_per_process_memory_fraction`) | PyTorch MPS & CUDA | Defaults `cuda_memory_fraction` to `None` (Auto), dynamically computing an optimal cap from live CUDA VRAM (`0.90`–`0.97`) or macOS unified RAM + `torch.mps.recommended_max_memory()` (`0.80`–`0.90`, reserving 15% / 4–20 GiB for macOS even if `iogpu.wired_limit_mb` is raised). Explicit `0.1..=1.0` overrides in `SystemConfig` are still honored. |
| macOS VM pressure & swap watchdog (`src/worker.rs`) | Rust host supervisor | Samples `sysctl kern.memorystatus_vm_pressure_level`, `sysctl vm.swapusage`, `vm_stat`, and `ps -o rss=` every 1 s during worker execution; immediately kills a runaway worker on Critical VM pressure (`level >= 4`) or runaway swap (`>= 32 GiB`, or `>= 12–24 GiB` under pressure) before macOS hits VM compressor segment exhaustion / `watchdogd` kernel panic. |
| `mx.set_wired_limit` & `mx.set_cache_limit` | MLX | Configured by `worker/mlx_runtime.py` from `SystemConfig::{mlx_wired_limit_gb, mlx_cache_limit_gb}`, clamped safely to `mx.metal.device_info()["max_recommended_working_set_size"]`. |
| Native MLX quantization (`4-bit MLX`, `8-bit MLX`) | MLX | Replaces CUDA-only `bitsandbytes` NF4 (`BnbNf4` is blocked in preflight and guarded by `resolve_bnb_nf4()` on MPS). |

## Automatic MLX Routing (`worker/mlx_runtime.py`)

`should_use_mlx(model_id, system)` activates the native MLX engine on macOS when **any** of the following holds:
1. `system.device == "mlx"` (explicit user selection).
2. `model_id` is an MLX repository (`mlx-community/`, `mflux-community/`, `argmaxinc/mlx-`, or contains `-mlx`/`_mlx`).
3. `system.device == "auto"` and `system.quantization` is `mlx_4bit` or `mlx_8bit`.

On non-macOS hosts, MLX repos, `DeviceMode::Mlx`, and `Mlx4Bit`/`Mlx8Bit` quantization emit Critical preflight warnings and raise clear errors if invoked.

## Supported MLX Model Families & Packages

| Family | `ligma` Adapter | Python Package | Verified MLX Repos / Targets |
| --- | --- | --- | --- |
| **FLUX.3 Image Klein** (5.6B Distilled / Base) | `flux3_klein` | `mflux` | `mflux-community/flux-3-image-klein-mflux-q{8,6,4}`, `black-forest-labs/flux-3-image-klein`, `black-forest-labs/flux-3-image-klein-base` |
| **FLUX.2-klein** (4B / 9B) | `flux2_klein_kv` | `mflux` | `mflux-community/FLUX.2-klein-4B-mlx-{4,8}bit`, `mflux-community/FLUX.2-klein-9B-mlx-{4,8}bit`, or standard `black-forest-labs/FLUX.2-klein-*` |
| **FLUX.1** (`schnell` / `dev` / `Kontext`) | `flux1` | `mflux` / `diffusionkit` | `mflux-community/FLUX.1-{schnell,dev}-mlx-{4,8}bit`, `argmaxinc/mlx-FLUX.1-*`, or standard `black-forest-labs/FLUX.1-*` |
| **Qwen-Image / 2.1 / 2512** | `qwen_image` | `mflux` | `mflux-community/Qwen-Image-*-mlx-*`, `mlx-community/Qwen-Image-*`, or standard `Qwen/Qwen-Image*` |
| **Qwen-Image-Edit** | `qwen_image_edit` | `mflux` | `mflux-community/Qwen-Image-Edit-*`, `mlx-community/Qwen-Image-Edit-*`, or standard `Qwen/Qwen-Image-Edit*` |
| **Z-Image / Z-Image-Turbo** | `z_image` | `mflux` | `mflux-community/Z-Image-Turbo-mlx-{4,8}bit`, `mlx-community/Z-Image-*`, or standard `Tongyi-MAI/Z-Image*` |
| **SD 3.5** | `sd35` | `diffusionkit` (optional) | `argmaxinc/mlx-stable-diffusion-3.5-*`, `mlx-community/stable-diffusion-3.5-*` |
| **LTX-2** (Video + Audio) | `ltx_video` | `mlx-video-with-audio` (`mlx_video`) | `mlx-community/LTX-2-dev-{bf16,4bit,8bit}` (synchronized MP4 + WAV) |
| **Wan 2.2 / 2.1** (Video) | `wan22` | `mlx-video-with-audio` (`mlx_video.wan_2`) | `mlx-community/Wan2.2-*`, `mlx-community/Wan2.1-*` |
| **SeedVR2** (3B / 7B VSR) | `video_post_process` | `mflux` | Native MLX `SeedVR2` frame upscaling (used automatically on macOS when `mflux` is installed) |
| **MLX Audio (TTS / Voice / SFX / Music)** | `mlx_audio` | `mlx-audio` (`mlx_audio`) | `mlx-community/Kokoro-82M-bf16`, `mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit`, `mlx-community/Dia-*`, `mlx-community/Chatterbox-*`, `mlx-community/F5-TTS-*`, `mlx-community/MiniMax-Music-*` |
| **Stable Audio / MusicGen (MLX)** | `stable_audio`, `musicgen` | `mlx-audio` (`mlx_audio`) | `mlx-community/stable-audio-*`, `mlx-community/musicgen-*` |

## Minimal API Contracts

```python
# mflux (image & SeedVR2 upscaling)
from mflux.models.flux2.variants import Flux2Klein
from mflux.models.common.config import ModelConfig
model = Flux2Klein(model_config=ModelConfig.flux2_klein_9b(), quantize=8)
img = model.generate_image(seed=42, prompt="...", num_inference_steps=4, width=1024, height=1024)
img.save("out.png")

# mlx-audio (Kokoro / Qwen3-TTS / Stable Audio)
from mlx_audio.tts.utils import load_model
model = load_model("mlx-community/Kokoro-82M-bf16")
for res in model.generate(text="...", voice="af_heart", speed=1.0):
    wav = res.audio

# mlx-video (LTX-2 synchronized video + audio)
from mlx_video.generate_dev import generate_video_dev
generate_video_dev(model_repo="mlx-community/LTX-2-dev-bf16", prompt="...", height=512, width=768, num_frames=65, fps=24, output_path="out.mp4")
```

## Install (macOS Apple Silicon Only)

Installed automatically as optional packages by Settings → Runtime Dependencies on macOS MPS, or manually:

```sh
pip install -U mlx mflux mlx-audio mlx-video-with-audio
```
