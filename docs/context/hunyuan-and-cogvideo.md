# HunyuanVideo-1.5 / HunyuanVideo & CogVideoX (`diffusers`)

Distilled inference reference for Tencent's `HunyuanVideo` family and Zhipu AI's `CogVideoX` / `CogVideoX1.5` in Hugging Face `diffusers`.

## 1. Repositories & Licenses

| Family | Primary HF Repos | Pipeline Classes | Params | Frame Rule | Grid |
| --- | --- | --- | --- | --- | --- |
| **HunyuanVideo-1.5** | `hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v`, `...-720p_i2v`, `...-480p_i2v`, `tencent/HunyuanVideo-1.5` | `HunyuanVideo15Pipeline` / `HunyuanVideo15ImageToVideoPipeline` | ~8.3B | `4n + 1` (e.g. 49, 61, 81, 121) | 16 px |
| **HunyuanVideo (v1)** | `hunyuanvideo-community/HunyuanVideo`, `tencent/HunyuanVideo` | `HunyuanVideoPipeline` | 13B | `4n + 1` (e.g. 49, 61, 81) | 16 px |
| **CogVideoX / 1.5** | `zai-org/CogVideoX-5b`, `zai-org/CogVideoX-5b-I2V`, `zai-org/CogVideoX-2b`, `zai-org/CogVideoX1.5-5B`, `zai-org/CogVideoX1.5-5B-I2V` | `CogVideoXPipeline` / `CogVideoXImageToVideoPipeline` | 2B–5B | `4n + 1` (49 standard, 81 on 1.5) | 16 px |

## 2. Minimal Verified Diffusers Usage

```python
import torch
from diffusers import (
    HunyuanVideo15Pipeline,
    HunyuanVideo15ImageToVideoPipeline,
    HunyuanVideoPipeline,
    CogVideoXPipeline,
    CogVideoXImageToVideoPipeline,
)
from diffusers.utils import export_to_video

# HunyuanVideo-1.5 T2V / I2V
hv = HunyuanVideo15Pipeline.from_pretrained(
    "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v", torch_dtype=torch.bfloat16
)
hv.enable_model_cpu_offload()
hv.vae.enable_tiling()
frames = hv(prompt="...", num_frames=61, num_inference_steps=30).frames[0]
export_to_video(frames, "hunyuan15.mp4", fps=24)

# CogVideoX 5B (T2V or I2V)
cog = CogVideoXPipeline.from_pretrained("zai-org/CogVideoX-5b", torch_dtype=torch.bfloat16)
cog.enable_sequential_cpu_offload()
cog.vae.enable_tiling()
cog.vae.enable_slicing()
cframes = cog(prompt="...", num_frames=49, num_inference_steps=50, guidance_scale=6.0).frames[0]
export_to_video(cframes, "cogvideox.mp4", fps=8)
```

## 3. VRAM, Offload & Quantization

- **HunyuanVideo-1.5 (~8.3B):** Full BF16 ~24–28 GB; **12–16 GB GPUs** work well with `SequentialCpu` / `GroupLeaf` offload + VAE tiling/slicing (supports negative prompts natively; no `guidance_scale` slider or NF4).
- **HunyuanVideo v1 (13B):** Full BF16 ~32–40 GB; **12–16 GB GPUs** require `SequentialCpu` / `GroupLeaf` offload or 4-bit NF4 + VAE tiling/slicing (uses `guidance_scale`, no negative prompt).
- **CogVideoX-2b:** ~8–12 GB with `ModelCpu`; **CogVideoX-5b / 1.5-5B:** ~18–24 GB full BF16, fits cleanly in **12–16 GB** with `SequentialCpu` + `vae.enable_tiling()` + `vae.enable_slicing()`.
- **Dtype:** `bfloat16` recommended (CogVideoX-2b also supports `float16`; 5B/1.5/Hunyuan strongly prefer `bfloat16`).

## 4. Parameter Rules & Pitfalls

- **HunyuanVideo-1.5 I2V checkpoints** (`_i2v` in repo ID) must load `HunyuanVideo15ImageToVideoPipeline` directly and expect a `first_frame` / `reference` image.
- **CogVideoX I2V checkpoints** (`-i2v` in repo ID) load `CogVideoXImageToVideoPipeline` directly; T2V repos (`CogVideoX-5b`, `CogVideoX-2b`) load `CogVideoXPipeline`.
- **CogVideoX FPS:** `CogVideoX` v1 defaults to `8 fps` (49 frames ≈ 6s); `CogVideoX1.5` uses `16 fps` (81 frames ≈ 5s). `HunyuanVideo-1.5` uses `15–24 fps`.
- **VAE Tiling + Slicing:** Always keep enabled on ≤16 GB VRAM to prevent decode OOM spikes.
