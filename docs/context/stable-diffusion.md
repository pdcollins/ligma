# Stable Diffusion XL (SDXL), SD 3.5 & SD 1.5 (`diffusers`)

Distilled inference reference for Stability AI's three classic & MMDiT image families in `diffusers`.

## 1. Repositories & Licenses

| Family | Primary HF Repos | Pipeline Classes | Params | Resolution Sweet Spot | Gating |
| --- | --- | --- | --- | --- | --- |
| **SDXL** | `stabilityai/stable-diffusion-xl-base-1.0`, `SG161222/RealVisXL_V5.0`, `RunDiffusion/Juggernaut-XL-v9`, `stabilityai/sdxl-turbo` | `StableDiffusionXLPipeline` / `StableDiffusionXLImg2ImgPipeline` | ~3.5B | 1024×1024 (~1 MP, 8/16 px grid) | Open (CreativeML Open RAIL++) |
| **SD 3.5** | `stabilityai/stable-diffusion-3.5-large`, `stabilityai/stable-diffusion-3.5-large-turbo`, `stabilityai/stable-diffusion-3.5-medium` | `StableDiffusion3Pipeline` / `StableDiffusion3Img2ImgPipeline` | 2.5B–8.1B | 1024×1024 (16 px grid) | **Gated** (Stability Community License) |
| **SD 1.5** | `stable-diffusion-v1-5/stable-diffusion-v1-5`, community fine-tunes (`DreamShaper`, `Realistic_Vision`) | `StableDiffusionPipeline` / `StableDiffusionImg2ImgPipeline` | ~0.9B | 512×512–768×768 (8/16 px grid) | Open (CreativeML Open RAIL-M) |

## 2. Minimal Verified Diffusers Usage

```python
import torch
from diffusers import (
    StableDiffusionXLPipeline,
    StableDiffusionXLImg2ImgPipeline,
    StableDiffusion3Pipeline,
    StableDiffusionPipeline,
)

# SDXL (T2I -> zero-copy Img2Img reuse via from_pipe)
sdxl = StableDiffusionXLPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0", torch_dtype=torch.float16, use_safetensors=True
)
sdxl.enable_model_cpu_offload()
img = sdxl(prompt="...", negative_prompt="...", height=1024, width=1024, num_inference_steps=30, guidance_scale=7.0).images[0]
img2 = StableDiffusionXLImg2ImgPipeline.from_pipe(sdxl)(prompt="...", image=img, strength=0.7, num_inference_steps=30).images[0]

# SD 3.5 Large / Medium / Large-Turbo
sd35 = StableDiffusion3Pipeline.from_pretrained("stabilityai/stable-diffusion-3.5-large", torch_dtype=torch.bfloat16)
sd35.enable_model_cpu_offload()
img3 = sd35(prompt="...", negative_prompt="...", height=1024, width=1024, num_inference_steps=28, guidance_scale=4.5).images[0]

# SD 1.5
sd15 = StableDiffusionPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5", torch_dtype=torch.float16)
sd15.enable_model_cpu_offload()
img4 = sd15(prompt="...", negative_prompt="...", height=512, width=512, num_inference_steps=30, guidance_scale=7.5).images[0]
```

## 3. VRAM, Dtypes & Offload

- **SD 1.5:** ~3–4 GB VRAM full GPU (runs comfortably on 4–6 GB GPUs and Apple Silicon MPS). Prefer `float16`.
- **SDXL:** ~7–8 GB VRAM full GPU (`float16` / `bfloat16`). Use `ModelCpu` on 6–8 GB GPUs; `None` works on 12+ GB. `vae_tiling` + `vae_slicing` prevent OOM above 1024×1024.
- **SD 3.5 Medium (2.5B + T5-XXL + 2×CLIP):** ~12–16 GB full GPU (`ModelCpu` fits in 10–12 GB).
- **SD 3.5 Large (8.1B + T5-XXL + 2×CLIP):** ~24–28 GB full GPU BF16; use `SequentialCpu`/`GroupLeaf` or **4-bit NF4** (`bitsandbytes`) + `ModelCpu` on 12–16 GB GPUs. Prefer `bfloat16` (T5-XXL overflows in `float16`).

## 4. Parameter Rules & Schedulers

- **SDXL & SD 1.5:**
  - Support `negative_prompt`, `guidance_scale` (`5.0–9.0`, default `7.0–7.5`), `strength` (`0.1–1.0` for img2img), and `load_lora_weights`.
  - Supported schedulers: `euler_a` (`EulerAncestralDiscreteScheduler`), `dpmpp_2m` (`DPMSolverMultistepScheduler` with `use_karras_sigmas=True`), `unipc` (`UniPCMultistepScheduler`), or pipeline default.
  - `sdxl-turbo`: 1–4 steps, `guidance_scale=0.0`.
- **SD 3.5:**
  - `large` / `medium`: 28–40 steps, `guidance_scale=4.5` (`3.5–7.0`), `negative_prompt` supported, `FlowMatchEulerDiscreteScheduler` (`shift=3.0`).
  - `large-turbo`: 4 steps, `guidance_scale=0.0` (no negative prompt).
- **Safety checker:** Disable legacy NSFW black-frame filter on SD 1.5 (`safety_checker=None`) only if explicitly desired, or keep standard pipeline defaults; `ligma` passes `requires_safety_checker=False` only when loading checkpoints lacking a checker.
