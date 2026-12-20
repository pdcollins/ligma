# FLUX.1 (dev / schnell / Kontext) & FLUX.2-dev (`diffusers`)

Distilled reference for Black Forest Labs' `FLUX.1` (`FluxPipeline` / `FluxImg2ImgPipeline` / `FluxKontextPipeline`) and `FLUX.2-dev` (`Flux2Pipeline`). For `FLUX.2-klein-9b-kv`, see [flux2-klein.md](flux2-klein.md).

## 1. Repositories & Licenses

| Repo ID | Pipeline | Params | Steps | Guidance | License / Gating |
| --- | --- | --- | --- | --- | --- |
| `black-forest-labs/FLUX.1-dev` | `FluxPipeline` / `FluxImg2ImgPipeline` | 12B | 28–50 | `3.5` (guidance-distilled) | Non-commercial (**Gated**) |
| `black-forest-labs/FLUX.1-schnell` | `FluxPipeline` / `FluxImg2ImgPipeline` | 12B | 4 | `0.0` | Apache 2.0 (Open) |
| `black-forest-labs/FLUX.1-Kontext-dev` | `FluxKontextPipeline` | 12B | 28 | `2.5` | Non-commercial (**Gated**) |
| `black-forest-labs/FLUX.2-dev` | `Flux2Pipeline` | 32B | 28–50 | `4.0` | Non-commercial (**Gated**) |
| `diffusers/FLUX.2-dev-bnb-4bit` | `Flux2Pipeline` (pre-quantized) | 32B (NF4) | 28–50 | `4.0` | Non-commercial (**Gated** base) |

## 2. Minimal Verified Diffusers Usage

```python
import torch
from diffusers import FluxPipeline, FluxKontextPipeline, Flux2Pipeline

# FLUX.1-dev / FLUX.1-schnell (T2I)
pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-dev", torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()
img = pipe(prompt="...", height=1024, width=1024, num_inference_steps=28, guidance_scale=3.5).images[0]

# FLUX.1-Kontext-dev (in-context image editing)
kpipe = FluxKontextPipeline.from_pretrained("black-forest-labs/FLUX.1-Kontext-dev", torch_dtype=torch.bfloat16)
kpipe.enable_model_cpu_offload()
edited = kpipe(image=ref_img, prompt="Change the jacket to red leather", guidance_scale=2.5, num_inference_steps=28).images[0]

# FLUX.2-dev (32B DiT + Mistral 3 text encoder)
f2 = Flux2Pipeline.from_pretrained("black-forest-labs/FLUX.2-dev", torch_dtype=torch.bfloat16)
f2.enable_model_cpu_offload()
img2 = f2(prompt="...", height=1024, width=1024, num_inference_steps=28, guidance_scale=4.0).images[0]
```

## 3. Memory, Quantization & Offload

- **FLUX.1 (12B + T5-XXL + CLIP-L):** Full BF16 ~32–34 GB VRAM.
  - **24 GB VRAM:** `ModelCpu` offload works smoothly.
  - **12–16 GB VRAM:** `SequentialCpu` / `GroupLeaf` offload, or **4-bit NF4** (`bitsandbytes` on transformer + T5) + `ModelCpu` (~10–12 GB peak).
- **FLUX.2-dev (32B + Mistral 3):** Full BF16 ~62–80 GB VRAM.
  - **24 GB VRAM:** Use `diffusers/FLUX.2-dev-bnb-4bit` or enable **4-bit NF4** + `ModelCpu` / `GroupLeaf` offload.
  - **12–16 GB VRAM:** Requires 4-bit NF4 + `SequentialCpu` / `GroupLeaf` offload and ≥48 GB host RAM.
- **Grid:** Width and height must be multiples of **16 px**.
- **Dtype:** `bfloat16` strongly recommended (T5-XXL / Mistral 3 overflow in `float16`).

## 4. Parameter Rules & Pitfalls

- **`FLUX.1-schnell`:** Always use `guidance_scale=0.0` and `4` steps (`max_sequence_length=256`).
- **`FLUX.1-dev` / `Kontext` / `FLUX.2-dev`:** Guidance-distilled—do **not** pass `negative_prompt` (ignored by default unless true CFG > 1.0).
- **I2I on `FLUX.1-dev` / `schnell`:** Convert resident `FluxPipeline` via `FluxImg2ImgPipeline.from_pipe(pipe)` with `image=ref` and `strength` (`0.1–1.0`, default `0.75`).
- **`FLUX.1-Kontext-dev`:** Takes a single `image=ref` (no `strength` kwarg); supports multi-turn surgical edits while preserving identity, pose, and lighting.
- **LoRA:** `pipe.load_lora_weights(repo_or_path)` works on all FLUX.1 & FLUX.2-dev pipelines.
