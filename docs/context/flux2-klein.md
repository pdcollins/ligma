# FLUX.2-klein-9b-kv Local Inference (`diffusers` + PyTorch)

Inference reference for local image generation and multi-reference editing using `black-forest-labs/FLUX.2-klein-9b-kv` / `FLUX.2-klein-4B` and `diffusers.Flux2KleinKVPipeline` (`worker/adapters/flux2_klein.py`).

## Architecture & Behavior

| Component | Class / Type | Notes |
| --- | --- | --- |
| Transformer | `Flux2Transformer2DModel` (9B) | Flow-matching MMDiT denoiser on packed VAE latents |
| Text Encoder | `Qwen3ForCausalLM` (8B) | Prompt embeddings (`enable_thinking=False` internally) |
| Tokenizer | `Qwen2TokenizerFast` | `max_sequence_length=512` |
| VAE | `AutoencoderKLFlux2` | Scale factor `8`, `2x2` patchifying → **16 px** grid |
| Scheduler | `FlowMatchEulerDiscreteScheduler` | Rectified flow Euler scheduler |

Key rules:
- **Step-distilled (`num_inference_steps=4`):** `is_distilled=True`. No CFG (`guidance_scale`) and no `negative_prompt`. Slightly bumping to `5`–`8` steps can help fine anatomy/text; high counts (`20`–`50`) degrade output.
- **KV-caching:** Step 0 encodes reference image(s) passed via `image=` and caches their attention `K/V` projections; steps `1..N-1` reuse them (~2–2.5x speedup on multi-ref edits).
- **Unified T2I + editing:** Omit `image` (`None`) for T2I; pass a `PIL.Image.Image` or `list[PIL.Image.Image]` for single/multi-reference editing, pose/style/wardrobe transfer.
- **LoRA support & built-in `+ LoRA` training:** Both `Flux2KleinKVPipeline` and `Flux2KleinPipeline` support `load_lora_weights` + `set_adapters` (multi-LoRA stacking with per-adapter scale and `weight_name`). Always call `maybe_load_lora` **before** `apply_offload`. Keep `9B` LoRAs paired with `9B` / `9b-kv` / `base-9B` and `4B` LoRAs paired with `4B` / `base-4B` (hidden dims differ). Built-in LoRA training (`worker/lora_train/flux2_klein.py`, `WorkItemKind::LoraTrain`) caches VAE latents (patchified + batch-norm normalized via `vae.bn.running_mean`/`running_var`) and Qwen3 caption embeddings to CPU before loading `Flux2Transformer2DModel` (BF16 or 4-bit NF4 QLoRA), injects PEFT LoRA via exact double-/single-stream Linear regexes (`to_q/k/v/to_out.0`, `add_q/k/v/to_add_out`, `to_qkv_mlp_proj`, `single_transformer_blocks.*.attn.to_out`, and optional `ff`/`ff_context` MLP projections), trains rectified flow-matching velocity (`vel = noise - x_0`, `timestep = sigma`), and saves Diffusers + `modelspec` `.safetensors` atomically. Train on `FLUX.2-klein-base-9B` / `base-4B` for best results (loads cleanly on `9b-kv` at 4 steps).
- **No built-in prompt upsampling:** `caption_upsample_temperature` is only on `Flux2Pipeline`. Expand prompts before calling `pipe(...)` (see [prompt-engineering.md](prompt-engineering.md)).

## Install & Load

```sh
pip install -U git+https://github.com/huggingface/diffusers.git transformers torch accelerate pillow
```

```python
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # set before import torch

import torch
from diffusers import Flux2KleinKVPipeline

pipe = Flux2KleinKVPipeline.from_pretrained(
    "black-forest-labs/FLUX.2-klein-9b-kv",
    torch_dtype=torch.bfloat16,  # BF16 on CUDA Ampere+; on macOS MPS verify bf16 or fall back to fp16
)
```

## Inference Signature & Parameters

```python
with torch.inference_mode():
    result = pipe(
        image=None,                          # PIL.Image.Image | list[PIL.Image.Image] | None (RGB)
        prompt=prompt.strip(),               # str | list[str]
        height=1024,                         # int | None (multiple of 16; ~1 MP safest)
        width=1024,                          # int | None (multiple of 16)
        num_inference_steps=4,               # int (default 4; optional 5–8)
        sigmas=None,                         # list[float] | None
        num_images_per_prompt=1,             # int
        generator=torch.Generator("cpu").manual_seed(42),  # CPU generator when offloading
        latents=None,                        # pre-sampled noise to hold constant across prompts
        prompt_embeds=None,                  # pre-computed via pipe.encode_prompt(...)
        output_type="pil",                   # "pil" | "np" | "latent"
        return_dict=True,
        attention_kwargs=None,
        callback_on_step_end=None,           # hook for worker JSONL progress events
        callback_on_step_end_tensor_inputs=["latents"],
        max_sequence_length=512,
        text_encoder_out_layers=(9, 18, 27),
    )
image = result.images[0]
```

Parameter traps:
- Always convert reference PIL images with `.convert("RGB")` to avoid RGBA/grayscale errors.
- `height` and `width` must be divisible by **16** (multiples of 32/64 like `1024x1024`, `1344x768`, `768x1344`, `1152x896` are safest); generate ~1 MP and upscale afterward if needed.
- **Do not pass** `guidance_scale`, `negative_prompt`, `negative_prompt_embeds`, `strength`, or `caption_upsample_temperature` to `Flux2KleinKVPipeline`.
- For `num_images_per_prompt > 1`, pass a list of generators: `[torch.Generator("cpu").manual_seed(s + i) for i in range(n)]`.

## Pipeline Variants

| Pipeline Class | Checkpoint | Steps | CFG / Negative | Use Case |
| --- | --- | --- | --- | --- |
| `Flux2KleinKVPipeline` | `black-forest-labs/FLUX.2-klein-9b-kv` | 4 | No (distilled) | Fastest multi-ref editing & T2I |
| `Flux2KleinPipeline` | `black-forest-labs/FLUX.2-klein-9B` | 4 | Ignored if distilled | Klein T2I / editing without KV cache |
| `Flux2KleinPipeline` | `black-forest-labs/FLUX.2-klein-base-9B` | ~50 | Yes (`guidance_scale=4.0`, `negative_prompt_embeds`) | LoRA tuning, diversity, CFG control |
| `Flux2Pipeline` | `black-forest-labs/FLUX.2-dev` | ~50 | Yes (`2.5`–`4.0`) + `caption_upsample_temperature` | 32B flagship (Mistral3 text encoder) |
| `FluxPipeline` *(legacy)* | `black-forest-labs/FLUX.1-schnell` | 4 | `guidance_scale=0.0` | Lightweight FLUX.1 T2I fallback |

## VRAM, Offloading & Lifecycle

Full BF16 `FLUX.2-klein-9b-kv` needs **~29 GB VRAM** to stay resident on GPU (`pipe.to("cuda")`). Offload modes are mutually exclusive:

| VRAM Budget | Strategy | Notes |
| --- | --- | --- |
| 8–16 GB | `pipe.enable_sequential_cpu_offload()` or FP8 (`torchao`, Ada+ `sm_89+`) / 4-bit (`bitsandbytes` / `SDNQConfig`) | Sequential offload is very slow (per-layer PCIe transfers); quantization avoids it |
| 20–24 GB | `pipe.enable_model_cpu_offload()` | Moves `text_encoder` (~16 GB) and `transformer` (~18 GB) individually; much faster |
| ≥ 32 GB | `pipe.to("cuda")` | Maximum speed |

Rules:
- Always enable `pipe.vae.enable_tiling()` and `pipe.vae.enable_slicing()` to curb VAE decode spikes.
- Never call offload helpers on a `device_map=...` pipeline without `pipe.reset_device_map()` first.
- Never combine `torch.compile` (or FORA) with `enable_model_cpu_offload()` or `enable_sequential_cpu_offload()`.
- Keep `pipe` resident across prompt/seed loops; when unloading or switching models, run `gc.collect()` **before** `torch.cuda.empty_cache()` (or `torch.mps.empty_cache()`):
  ```python
  del pipe, result
  gc.collect()
  torch.cuda.empty_cache()
  ```

## Safe Reference Loader & Progress Callback

```python
from PIL import Image

def load_reference(path: str, max_dim: int = 1024) -> Image.Image:
    with Image.open(path) as im:
        img = im.convert("RGB")
        img.load()
    w, h = img.size
    scale = min(max_dim / max(w, h), 1.0)
    nw = max(16, (int(w * scale) // 16) * 16)
    nh = max(16, (int(h * scale) // 16) * 16)
    return img.resize((nw, nh), Image.Resampling.LANCZOS) if (nw, nh) != (w, h) else img

def on_step_end(pipe, step_idx, timestep, callback_kwargs):
    # Emit JSONL progress event to Rust UI here
    return callback_kwargs
```

## Troubleshooting

- **CUDA OOM:** Enable VAE tiling + slicing, downscale refs & target `height`/`width` to ~1 MP (multiples of 16), and step down `to("cuda")` → `enable_model_cpu_offload()` → quantization / `enable_sequential_cpu_offload()`.
- **Very slow (>30s/image):** Caused by `enable_sequential_cpu_offload()`; switch to `enable_model_cpu_offload()` (≥24 GB) or 4-bit/FP8 quantization (<24 GB).
- **`TypeError` on `guidance_scale` / `negative_prompt`:** Distilled `Flux2KleinKVPipeline` rejects CFG args; remove them or switch to `FLUX.2-klein-base-9B`.
- **Distorted anatomy/artifacts at 4 steps:** Try `num_inference_steps=6`–`8`, keep dimensions divisible by 16 at ~1 MP, and verify RGB refs.
