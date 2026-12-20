# Qwen-Image-Edit-2511 GGUF Local Inference (`diffusers` + PyTorch)

Inference reference for instruction-based image editing using `unsloth/Qwen-Image-Edit-2511-GGUF` (quantized from `Qwen/Qwen-Image-Edit-2511`, Apache 2.0) with `diffusers.QwenImageEditPlusPipeline` (`worker/adapters/qwen_image_edit.py`).

## Architecture & GGUF Structure

| Component | Class | BF16 Size | Notes |
| --- | --- | --- | --- |
| Transformer | `QwenImageTransformer2DModel` (60 layers, 24 heads, dim 128) | ~20.4B (~40.9 GB) | **Only component inside the `.gguf` file** |
| Text / Vision Encoder | `Qwen2_5_VLForConditionalGeneration` | ~8.3B (~16.6 GB) | Reads prompt + reference images; requires `transformers>=4.51.3` |
| VAE | `AutoencoderKLQwenImage` | ~126M (~250 MB) | Scale factor `8` → **16 px** grid (`2x2` patching) |
| Scheduler | `FlowMatchEulerDiscreteScheduler` | — | Rectified flow scheduler |

- **Crucial GGUF rule:** `.gguf` files in `unsloth/Qwen-Image-Edit-2511-GGUF` hold **only the transformer**. Load VAE, `Qwen2.5-VL`, tokenizer/processor, and scheduler from `Qwen/Qwen-Image-Edit-2511`.
- **Supported quants in `diffusers`:** Standard K-quants only (`Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, etc.). Do **not** use `IQ` or `T` quants (ComfyUI-GGUF only).

| Quant | Size | Guidance |
| --- | --- | --- |
| `Q2_K` / `Q3_K_*` | 7.7–10.6 GB | Emergency 12 GB fallback; faces & fine details degrade |
| `Q4_K_M` (`Q4_0`–`Q4_1`) | 11.9–12.8 GB | **Recommended minimum floor** (12–16 GB VRAM with offload) |
| `Q5_K_S` / `Q5_K_M` | 14.4–15.4 GB | Strong quality sweet spot for 16–24 GB VRAM |
| `Q6_K` / `Q8_0` | 17.9 / 22.4 GB | Near-lossless for 24–48 GB+ VRAM |

## Behavioral Rules & Pitfalls

1. **Instruction editing (1–3 refs, EN/ZH):** Pass `image=[img1, ...]` and direct edit commands (not mask inpainting). Compared to `2509`, `2511` cuts drift, improves multi-person consistency, and includes built-in lighting/viewpoint/material-swap behaviors.
2. **`true_cfg_scale` vs `guidance_scale` (Critical):** On standard `2511` weights, `guidance_scale` (default `1.0`) is **ignored**. To enable CFG you **must** pass both **`true_cfg_scale=4.0`** (`2.5`–`5.0`) **and** a non-`None` **`negative_prompt`** (even `" "` activates CFG).
3. **Auto-resolution:** When `height`/`width` are `None`, dimensions default to ~`1024*1024` matching the aspect ratio of **`image[-1]`** (the **last** reference image), snapped to multiples of **16**.

## Install & Load

```sh
pip install -U "transformers>=4.51.3" gguf accelerate pillow
pip install -U git+https://github.com/huggingface/diffusers.git
```

Always pass `config=BASE_REPO` and `subfolder="transformer"` to `from_single_file(...)`, or `diffusers` fails / falls back to an SD1.5 config:

```python
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from diffusers import (
    QwenImageEditPlusPipeline,
    QwenImageTransformer2DModel,
    GGUFQuantizationConfig,
)

BASE_REPO = "Qwen/Qwen-Image-Edit-2511"
GGUF_PATH = "/path/to/qwen-image-edit-2511-Q4_K_M.gguf"  # or HF blob URL / hf_hub_download path

transformer = QwenImageTransformer2DModel.from_single_file(
    GGUF_PATH,
    quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
    torch_dtype=torch.bfloat16,
    config=BASE_REPO,
    subfolder="transformer",
)

pipe = QwenImageEditPlusPipeline.from_pretrained(
    BASE_REPO,
    transformer=transformer,
    torch_dtype=torch.bfloat16,
)
pipe.enable_model_cpu_offload()
pipe.vae.enable_tiling()
pipe.vae.enable_slicing()
```

## Inference Call

```python
with torch.inference_mode():
    output = pipe(
        image=[image1, image2],           # PIL.Image.Image | list[PIL.Image.Image] (RGB)
        prompt=prompt.strip(),            # str | list[str]
        negative_prompt=" ",              # required for true_cfg_scale > 1
        true_cfg_scale=4.0,               # active CFG (2.5–5.0)
        guidance_scale=1.0,               # ignored on standard 2511
        num_inference_steps=40,           # 40 recommended (25–50)
        height=None,                      # multiple of 16; auto-sized from image[-1] if None
        width=None,
        num_images_per_prompt=1,
        generator=torch.Generator("cpu").manual_seed(42),
        max_sequence_length=1024,
        output_type="pil",
        callback_on_step_end=None,
        callback_on_step_end_tensor_inputs=["latents"],
    )
result = output.images[0]
```

## VRAM, Offloading & Recipes

Even with `Q4_K_M` (12.8 GB), `Qwen2.5-VL` adds ~16 GB in BF16, so `pipe.to("cuda")` OOMs on 16–24 GB GPUs.

| VRAM Budget | Recommended Setup | Notes |
| --- | --- | --- |
| **8–12 GB** | `Q3_K_M`/`Q4_K_M` + `pipe.enable_sequential_cpu_offload()` + VAE tiling/slicing | Slowest (layerwise PCIe transfers), lowest peak VRAM |
| **16–24 GB** | `Q4_K_M`/`Q5_K_M` + `pipe.enable_model_cpu_offload()` + VAE tiling/slicing | Sweet spot: unloads `text_encoder` before denoising |
| **32–48 GB+** | `Q6_K`/`Q8_0` + `pipe.to("cuda")` | Fastest; supports `torch.compile(pipe.transformer)` (~2.4x) |

Rules & recipes:
- Always wrap inference in `with torch.inference_mode():` and use `torch.Generator("cpu")` when offloading.
- Never combine `torch.compile` with CPU offloading (`accelerate` hook conflict).
- **Pre-encode embeddings** for seed/step sweeps: call `pipe.encode_prompt(prompt=..., image=refs, device="cuda", num_images_per_prompt=1, max_sequence_length=1024)` (and again for `" "`), then pass `prompt_embeds`, `prompt_embeds_mask`, `negative_prompt_embeds`, `negative_prompt_embeds_mask`.
- **Safe ref resize:** Convert to `"RGB"` and cap `max_dim=1024` snapped to multiples of **16** before passing to `pipe(...)`.
- **Lightning LoRA (4–8 steps):** Load adapter via `pipe.load_lora_weights(...)` and set `num_inference_steps=4` (or `8`) with `true_cfg_scale=1.0`.
- **Cleanup between models:** `del pipe, transformer, output; gc.collect(); torch.cuda.empty_cache()`.

## Troubleshooting

- **Edits ignored:** Confirm `true_cfg_scale=4.0` (not just `guidance_scale`) **and** `negative_prompt=" "` (not `None`).
- **`from_single_file` wrong architecture / SD1.5 error:** Pass `config="Qwen/Qwen-Image-Edit-2511"` and `subfolder="transformer"`.
- **OOM before step 1 (prompt encoding):** Switch `to("cuda")` → `enable_model_cpu_offload()` and downscale refs ≤1024 px.
- **OOM at final step (VAE decode):** Enable `pipe.vae.enable_tiling()` and `pipe.vae.enable_slicing()`.
- **Unexpected aspect ratio:** Default matches `image[-1]` (last ref); pass explicit `height` and `width` (multiples of 16) to override.
