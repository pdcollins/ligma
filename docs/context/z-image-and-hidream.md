# Z-Image / Z-Image-Turbo & HiDream-I1 (`diffusers`)

Distilled inference reference for Tongyi-MAI's `Z-Image` (`ZImagePipeline`) and HiDream-ai's `HiDream-I1` (`HiDreamImagePipeline`).

## 1. Repositories & Licenses

| Family | Primary HF Repos | Pipeline Classes | Params | Steps | Guidance | License |
| --- | --- | --- | --- | --- | --- | --- |
| **Z-Image-Turbo** | `Tongyi-MAI/Z-Image-Turbo` | `ZImagePipeline` / `ZImageImg2ImgPipeline` | 6B | 8 (NFEs) | `0.0` (CFG-free) | Apache 2.0 (Open) |
| **Z-Image (Base)** | `Tongyi-MAI/Z-Image` | `ZImagePipeline` / `ZImageImg2ImgPipeline` | 6B | 30–50 | `4.0–5.0` | Apache 2.0 (Open) |
| **HiDream-I1-Full** | `HiDream-ai/HiDream-I1-Full` | `HiDreamImagePipeline` | 17B | 50 | `5.0` | MIT (Open; Llama-3.1 text encoder gated unless open mirror) |
| **HiDream-I1-Dev** | `HiDream-ai/HiDream-I1-Dev` | `HiDreamImagePipeline` | 17B | 28 | `0.0` (distilled) | MIT |
| **HiDream-I1-Fast** | `HiDream-ai/HiDream-I1-Fast` | `HiDreamImagePipeline` | 17B | 16 | `0.0` (distilled) | MIT |

## 2. Minimal Verified Diffusers Usage

```python
import torch
from diffusers import ZImagePipeline, ZImageImg2ImgPipeline, HiDreamImagePipeline

# Z-Image-Turbo (6B single-stream DiT, 8 steps, photorealism + EN/ZH text)
zpipe = ZImagePipeline.from_pretrained("Tongyi-MAI/Z-Image-Turbo", torch_dtype=torch.bfloat16)
zpipe.enable_model_cpu_offload()
img = zpipe(prompt="...", height=1024, width=1024, num_inference_steps=8, guidance_scale=0.0).images[0]

# Z-Image Img2Img (zero-copy via from_pipe)
zi2i = ZImageImg2ImgPipeline.from_pipe(zpipe)
edited = zi2i(prompt="...", image=ref_img, strength=0.6, num_inference_steps=8, guidance_scale=0.0).images[0]

# HiDream-I1-Full / Dev / Fast (17B sparse MoE DiT)
hpipe = HiDreamImagePipeline.from_pretrained("HiDream-ai/HiDream-I1-Full", torch_dtype=torch.bfloat16)
hpipe.enable_model_cpu_offload()
himg = hpipe(prompt="...", height=1024, width=1024, num_inference_steps=50, guidance_scale=5.0).images[0]
```

## 3. VRAM, Offload & Quantization

- **Z-Image / Z-Image-Turbo (6B + Qwen3-4B text encoder):**
  - Full BF16 ~16–20 GB VRAM; fits in **12–16 GB VRAM** with `ModelCpu` or `GroupLeaf` offload, and runs fast on Apple Silicon MPS.
  - Grid: multiples of **16 px** (~1 MP: `1024×1024`, `1280×720`, `720×1280`).
  - Dtype: `bfloat16` recommended.
- **HiDream-I1 (17B DiT + Llama-3.1-8B + T5-XXL + CLIP-L/G):**
  - Full BF16 ~45–55 GB VRAM; `ModelCpu` needs ~28–34 GB; **12–16 GB GPUs** require `SequentialCpu` / `GroupLeaf` offload or **4-bit NF4** (`bitsandbytes`) + `ModelCpu` and ≥48 GB host RAM.
  - Grid: multiples of **16 px**. Dtype: `bfloat16`.

## 4. Parameter Rules & Pitfalls

- **`Z-Image-Turbo`:** Always keep `guidance_scale=0.0` and ~8 steps (do **not** rely on negative prompts in Turbo; `Z-Image` base uses `guidance_scale ~4.5` + `negative_prompt`).
- **`Z-Image` Img2Img:** Uses `strength` (`0.1–1.0`, default `0.65`) when a reference image is provided.
- **`HiDream-I1`:** `Full` supports `negative_prompt` + `guidance_scale=5.0` (50 steps); `Dev` (28 steps) and `Fast` (16 steps) are guidance-distilled (`guidance_scale=0.0`). Pass `max_sequence_length=256` (50–140 words) so detailed prompts are not clipped at 128 tokens.
- **LoRA:** Both `ZImagePipeline` and `HiDreamImagePipeline` support `load_lora_weights`.
