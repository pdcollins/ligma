# Ideogram-4.6-dev Local Inference (`diffusers` + PyTorch)

Inference reference for `ideogram-ai/Ideogram-4.6-dev` using `diffusers.Ideogram46Pipeline` (`worker/adapters/ideogram46.py`, 32 px spatial grid). For structured JSON prompt schemas and NL→JSON conversion, see [ideogram-4.6-json.md](ideogram-4.6-json.md).

## Architecture & Behavior

`ideogram-ai/Ideogram-4.6-dev` is a 9.3B open-weight flow-matching T2I and surgical image-editing model (Ideogram 4.6 Non-Commercial license: free for non-commercial use and companies < US\$1M annual revenue; **gated on Hugging Face**).

| Component | Details | Role |
| --- | --- | --- |
| Transformer | 9.3B single-stream DiT (34 layers) | Joint sequence over text, reference-image, and output tokens |
| Text / Vision Encoder | `Qwen3-VL-8B-Instruct` | Concatenates hidden states from **13 intermediate layers** |
| VAE | Ideogram 4.6 VAE | Encodes reference images into `4x4` latent patches (512 ch/token) |
| Magic-Prompt LoRA *(optional)* | 2.9 GB Qwen3-VL LoRA | Rewrites plain prompts into structured JSON captions |

Key rules:
- **12-step CFG-free default (`V4_6_TURBO_12`):** Pipeline defaults already use 12 steps with no CFG (single transformer pass per step).
- **Critical editing argument:** Pass **`reference_images=[[img1, img2, ...]]`** (nested list — one list per prompt), **not** `image=img` or a flat list. Refer to inputs by index in the prompt (`"image 1"`, `"image 2"`, ...).
- **Chained multi-turn edits:** Designed for surgical edits ("change X, keep everything else the same") fed back sequentially without identity/color drift.
- **Strict size & token bounds (invalid sizes raise `ValueError`):**
  - Every side: **256–8192 px**, aspect ratio **≤ 6:1**, total area **≤ 4096×4096 px**.
  - Output `height`/`width`: **multiples of 16**. Pass explicitly for T2I; omit both for editing to match reference 1.
  - References: auto-resized to **multiples of 32 px** and capped at **20,480 reference tokens total**.
- **Prompt determinism:** Non-deterministic magic-prompt rewriting changes outputs even with a fixed `generator` seed.

## Checkpoints & Gated Access

| Checkpoint | Precision | Size | Diffusers Support | Notes |
| --- | --- | --- | --- | --- |
| `ideogram-ai/Ideogram-4.6-dev` | `bf16` | ~38 GB | **Yes** (`Ideogram46Pipeline`) | Use group offload or 4-bit `bitsandbytes` on ≤16 GB VRAM |
| `ideogram-ai/Ideogram-4.6-dev-fp8` | `fp8` | ~21 GB | **No** (`ideogram-oss/ideogram4.6` CLI) | Needs Ada/Hopper `sm_89+` for native FP8 |
| `ideogram-ai/Ideogram-4.6-dev-nf4` | `nf4` | ~14 GB | **No** (`ideogram-oss/ideogram4.6` CLI) | Keeps `adaln_modulation` in BF16 to prevent color shift |

Accept the license on `https://huggingface.co/ideogram-ai/Ideogram-4.6-dev` and authenticate (`hf auth login` or `HF_TOKEN`; see [huggingface.md](huggingface.md)), or loading fails with `404` / `GatedRepoError`.

## Install Prerequisites

Requires `diffusers` from `main` and `transformers>=5.18.0` (needed for `tie_last_hidden_states` / `Qwen3-VL`):

```sh
pip install -U git+https://github.com/huggingface/diffusers.git
pip install -U "transformers>=5.18.0" accelerate opencv-python pillow
# Optional (4-bit NF4 on 12–16 GB VRAM):
pip install -U bitsandbytes
```

## VRAM Strategies & Load Recipes

Neither the BF16 transformer (~18.6 GB) nor `Qwen3-VL-8B` (~16 GB) fits whole in 12 GB VRAM, so `pipe.to("cuda")` and `pipe.enable_model_cpu_offload()` OOM in unquantized BF16 on 12 GB cards (e.g., Ampere `sm_86` RTX 3080 Ti, which supports native BF16/TF32 but not native FP8). With ≥48–64 GB host RAM, the ~38 GB BF16 checkpoint stays resident in RAM for fast non-blocking streaming.

| GPU VRAM | Recommended Strategy | Notes |
| --- | --- | --- |
| **12 GB** | Option A: `enable_group_offload(..., offload_type="leaf_level", non_blocking=True)` (BF16) **or** Option B: 4-bit `bitsandbytes` + `enable_model_cpu_offload()` | Always enable VAE tiling/slicing; cap refs ≤1024 px (≤768 px for 3+ refs); omit `use_stream=True` near ceiling |
| **16–24 GB** | 4-bit `bitsandbytes` + `enable_model_cpu_offload()` or `leaf_level` group offload (BF16) | `ideogram-oss/ideogram4.6` CLI also runs `fp8`/`nf4` on 24 GB |
| **48–80 GB+** | `pipe.to("cuda")` | Fastest; zero offload overhead |

### Option A: Full BF16 via Leaf-Level Group Offload (12 GB+ VRAM, High Host RAM)

```python
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from diffusers import Ideogram46Pipeline

torch.backends.cuda.matmul.allow_tf32 = True  # Ampere+ FP32 speedup
torch.backends.cudnn.allow_tf32 = True

pipe = Ideogram46Pipeline.from_pretrained(
    "ideogram-ai/Ideogram-4.6-dev",
    torch_dtype=torch.bfloat16,
)
pipe.enable_group_offload(
    onload_device=torch.device("cuda"),
    offload_device=torch.device("cpu"),
    offload_type="leaf_level",
    non_blocking=True,
)
pipe.vae.enable_tiling()
pipe.vae.enable_slicing()
```

### Option B: 4-Bit NF4 `bitsandbytes` + Model Offload (Fastest on 12–16 GB VRAM)

Quantizes the transformer (~5.5 GB) and `Qwen3-VL` (~5 GB) so each fits whole in 12 GB VRAM:

```python
from diffusers import Ideogram46Pipeline, BitsAndBytesConfig as DiffusersBnBConfig
from transformers import BitsAndBytesConfig as TransformersBnBConfig

bnb_dit = DiffusersBnBConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    llm_int8_skip_modules=["adaln_modulation"],  # preserves color fidelity on edits
)
bnb_vlm = TransformersBnBConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

pipe = Ideogram46Pipeline.from_pretrained(
    "ideogram-ai/Ideogram-4.6-dev",
    torch_dtype=torch.bfloat16,
    quantization_config={"transformer": bnb_dit, "text_encoder": bnb_vlm},
)
pipe.enable_model_cpu_offload()
pipe.vae.enable_tiling()
pipe.vae.enable_slicing()
```

## T2I, Multi-Ref Editing & Chained Loops

```python
from PIL import Image

def load_reference(path: str, max_dim: int = 1024) -> Image.Image:
    with Image.open(path) as im:
        img = im.convert("RGB")
        img.load()
    w, h = img.size
    scale = min(max_dim / max(w, h), 1.0)
    nw = max(32, (int(w * scale) // 32) * 32)
    nh = max(32, (int(h * scale) // 32) * 32)
    return img.resize((nw, nh), Image.Resampling.LANCZOS) if (nw, nh) != (w, h) else img

# Text-to-image (pass plain text OR raw JSON string without markdown fences):
with torch.inference_mode():
    img = pipe(
        prompt=prompt,
        height=1024,
        width=1024,
        generator=torch.Generator("cpu").manual_seed(0),
    ).images[0]

# Multi-reference edit (omit height/width to inherit ref1 dimensions):
ref1 = load_reference("portrait.png", max_dim=1024)
ref2 = load_reference("jacket.png", max_dim=1024)
with torch.inference_mode():
    edited = pipe(
        prompt="Put the denim jacket from image 2 onto the person in image 1, keep everything else the same.",
        reference_images=[[ref1, ref2]],
        generator=torch.Generator("cpu").manual_seed(0),
    ).images[0]
```

- **Chained multi-turn edits:** Keep `pipe` resident and feed `current` back as `reference_images=[[current]]` with one focused edit per pass.
- **4-step distillation LoRA (~3x speedup):**
  ```python
  pipe.load_lora_weights(
      "akhaliq/Ideogram-4.6-dev-TurboTime",
      weight_name="ideogram_4_6_turbotime_transfer.safetensors",
  )
  pipe.fuse_lora(components=["transformer"])
  # Run with num_inference_steps=4, guidance_scale=1.0
  ```
- **Cleanup when switching models:** `del pipe, img; gc.collect(); torch.cuda.empty_cache()`.

## Troubleshooting

- **`404` / `GatedRepoError`:** Accept the license on Hugging Face and set `HF_TOKEN` / `hf auth login`.
- **`ImportError` (`Ideogram46Pipeline` / `Qwen3VL`):** Install `diffusers` from `main` and `transformers>=5.18.0`.
- **Reference ignored or `TypeError`:** Must be `reference_images=[[img]]` (nested list of RGB `PIL.Image`), not `image=img` or `[img]`.
- **Size `ValueError`:** Sides `256`–`8192`, aspect ≤ `6:1`, area ≤ `4096*4096`, `height`/`width` multiples of `16`.
- **OOM on 12 GB VRAM:** Never use `to("cuda")` or `enable_model_cpu_offload()` on unquantized BF16; use `leaf_level` group offload (without `use_stream=True`) or 4-bit `bitsandbytes`, enable VAE tiling/slicing, and cap refs at `768`–`1024 px`.
