# Wan 2.2 Video Local Inference (`diffusers` + PyTorch)

Inference reference for local video generation using **Wan 2.2** (`WanPipeline` for pure T2V; `WanImageToVideoPipeline` for I2V/FLF2V; `worker/adapters/wan22.py`). For prompt structure, negative prompts, and multi-clip continuity, see [wan22-prompting.md](wan22-prompting.md).

## Checkpoints & Capabilities

| Model ID | Mode | Architecture | Target Res / Grid | Default Frames / FPS | Notes |
| --- | --- | --- | --- | --- | --- |
| `Wan-AI/Wan2.2-TI2V-5B-Diffusers` | T2V + I2V | 5B dense + high-compression 16×16×4 VAE | 720p (`704x1280`, **32 px** grid) | `121` frames / `24 fps` (~5s) | Best consumer-GPU Wan 2.2 default (`expand_timesteps=True`; first frame only) |
| `Wan-AI/Wan2.2-I2V-A14B-Diffusers` (or `-GGUF`) | I2V + FLF2V | MoE (14B active / 27B total: high-noise + low-noise experts) | 480p / 720p (**16 px** grid) | `81` frames / `16 fps` (~5s) | Supports dual `guidance_scale` + `guidance_scale_2`, `last_image` FLF2V, and paired High/Low-Noise GGUF quants |
| `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` | T2V | 1.3B dense (Wan 2.1) | `480x832` (**16 px** grid) | `81` frames / `16 fps` (~5s) | Lightweight dev/smoke-test starter |

Key rules:
- **FP32 VAE:** Load `AutoencoderKLWan` in `torch.float32` while keeping the transformer/text encoder in `torch.bfloat16` for stable color/temporal decode.
- **Frame count formula:** `num_frames` must satisfy **`4n + 1`** (e.g., `49`, `81`, `121`).
- **Pipeline choice:** Use `WanImageToVideoPipeline` when conditioning on a start frame (`image=pil_img`); use `WanPipeline` for pure text-to-video (`Wan2.2-TI2V-5B` or `Wan2.1-T2V-1.3B`).
- **FLF2V (`last_image`):** Supported on channel-concat checkpoints (`Wan2.2-I2V-A14B` Diffusers/GGUF, `Wan2.1-FLF2V-14B`). `Wan2.2-TI2V-5B` uses `expand_timesteps=True`, where `diffusers` currently ignores `last_image` (first frame only). Always provide `image` (First Frame) alongside `last_image`.
- **GGUF quantization (`worker/adapters/wan22.py`):** Supports both single-transformer Wan GGUFs (`Wan2.2-TI2V-5B-GGUF`, `Wan2.1-*-GGUF`) and dual-expert MoE GGUF repos (`QuantStack/Wan2.2-I2V-A14B-GGUF`, `bullerwins/Wan2.2-I2V-A14B-GGUF`, `Wan2.2-T2V-A14B-GGUF`) via `WanTransformer3DModel.from_single_file(..., quantization_config=GGUFQuantizationConfig(compute_dtype=dtype))`. Dual-expert repos auto-pair matching High-Noise (`transformer`) and Low-Noise (`transformer_2`) `.gguf` files both during HF download (`src/hf/variants.rs`) and runtime loading.
- **Dual CFG on MoE (`A14B`):** `guidance_scale` governs the high-noise expert and `guidance_scale_2` governs the low-noise expert.
- **Distilled/Lightning workflows (`CFG=1.0`):** When running 4–8 step Lightning LoRAs at `guidance_scale=1.0`, `negative_prompt` is bypassed mathematically — encode constraints directly in the positive prompt (see [wan22-prompting.md](wan22-prompting.md)).

## Install Prerequisites

```sh
pip install -U git+https://github.com/huggingface/diffusers.git transformers torch accelerate pillow imageio imageio-ffmpeg
# System ffmpeg is also recommended for inspecting/remuxing MP4s (brew install ffmpeg / sudo pacman -S ffmpeg)
```

## Loading & Inference (`Wan2.2-TI2V-5B` I2V Example)

```python
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from PIL import Image
from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
from diffusers.utils import export_to_video

MODEL_ID = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"  # or "Wan-AI/Wan2.2-I2V-A14B-Diffusers"

vae = AutoencoderKLWan.from_pretrained(MODEL_ID, subfolder="vae", torch_dtype=torch.float32)
pipe = WanImageToVideoPipeline.from_pretrained(
    MODEL_ID,
    vae=vae,
    torch_dtype=torch.bfloat16,  # on macOS MPS verify bf16 or fall back to fp16
)
pipe.enable_model_cpu_offload()  # or enable_group_offload(leaf_level) / pipe.to("cuda")
pipe.vae.enable_tiling()
pipe.vae.enable_slicing()

start_frame = Image.open("start.png").convert("RGB")
with torch.inference_mode():
    frames = pipe(
        image=start_frame,
        prompt=prompt,
        negative_prompt=negative_prompt,  # active when guidance_scale > 1.0
        height=704,                       # multiple of 32 for TI2V-5B; 16 for I2V-A14B
        width=1280,
        num_frames=121,                   # 4n + 1 (e.g., 81 or 121)
        guidance_scale=5.0,               # for A14B MoE also tune guidance_scale_2
        num_inference_steps=50,
        generator=torch.Generator("cpu").manual_seed(42),
        callback_on_step_end=None,        # emit JSONL progress events to Rust UI
    ).frames[0]

export_to_video(frames, "outputs/wan22_out.mp4", fps=24)  # 24 fps for TI2V-5B; 16 fps for A14B / Wan2.1
```

For pure text-to-video without a reference frame, swap `WanImageToVideoPipeline` → `WanPipeline` and omit `image=`.

## VRAM, Offloading & Multi-Clip Chaining

- **Memory order:** `pipe.to("cuda")` (≥24–32 GB for 5B; ≥48–80 GB for A14B) → `pipe.enable_model_cpu_offload()` (16–24 GB) → `pipe.enable_group_offload(..., offload_type="leaf_level", non_blocking=True, low_cpu_mem_usage=True)` (≤12–16 GB).
- **Zero-copy group offloading (`low_cpu_mem_usage=True`):** Always pass `low_cpu_mem_usage=True` to `enable_group_offload` / `apply_group_offloading` (even with `use_stream=False`) so Diffusers keeps zero-copy CPU weight references (`keep_cpu_copies=True`) instead of copying weights back GPU→CPU into newly allocated CPU buffers on every leaf forward (which causes massive glibc heap arena growth / OOM on item #2 when reusing heavy 14B GGUF pipelines) or pinning 30–40+ GB of RAM upfront when `use_stream=True`.
- **Pipeline switching (`switch_pipeline_class`):** Never call raw `WanImageToVideoPipeline.from_pipe(pipe)` / `WanPipeline.from_pipe(pipe)` without preserving per-component dtypes — Diffusers' `from_pipe` defaults to `torch.float32` (doubling UMT5-XXL/transformer memory) and drops `model_cpu` offload hooks, while passing `dtype=bfloat16` downcasts the FP32 `AutoencoderKLWan` VAE. Use `worker/common.py::switch_pipeline_class()`.
- Always enable `pipe.vae.enable_tiling()` and `pipe.vae.enable_slicing()` to prevent decode OOM on 81–121 frame clips.
- **Multi-clip extension:** Extract `frames[-1]` (last frame of Clip N) as a `PIL.Image`, pass it as `image=` for Clip N+1, and follow the continuity matrix in [wan22-prompting.md](wan22-prompting.md).
- **Cleanup between reused items & when switching models:** Release `raw_frames` / `frames` immediately after export, run `cleanup_gpu()` (`gc.collect()`, `empty_cache()`, Linux `malloc_trim(0)`) between reused items, and strip group/accelerate hooks before unloading.
