# Qwen-Image & Qwen-Image-2.1 (`diffusers`)

Distilled inference reference for Alibaba Qwen's T2I and unified generation/editing models: `Qwen-Image-2.1` (`QwenImage21Pipeline`) and `Qwen-Image` / `Qwen-Image-2512` (`QwenImagePipeline`). For instruction-only `Qwen-Image-Edit-2511`, see [qwen-image-edit.md](qwen-image-edit.md).

## 1. Repositories & Licenses

| Repo ID | Pipeline | Params | Capabilities | License |
| --- | --- | --- | --- | --- |
| `Qwen/Qwen-Image-2.1` | `QwenImage21Pipeline` | 7B visual DiT | Unified T2I + up to 10-ref editing + typography + high-res (up to 2048px) | Apache 2.0 (Open) |
| `Qwen/Qwen-Image-2512` | `QwenImagePipeline` | 20B DiT + Qwen2.5-VL | High-realism T2I, fine textures, bilingual text, `true_cfg_scale` + negative prompt | Apache 2.0 (Open) |
| `Qwen/Qwen-Image` | `QwenImagePipeline` | 20B DiT + Qwen2.5-VL | Foundational T2I, bilingual text, supports GGUF transformer quants | Apache 2.0 (Open) |

## 2. Minimal Verified Diffusers Usage

```python
import torch
from diffusers import QwenImage21Pipeline, QwenImagePipeline

# Qwen-Image-2.1 (7B unified T2I & multi-ref editing)
pipe21 = QwenImage21Pipeline.from_pretrained("Qwen/Qwen-Image-2.1", torch_dtype=torch.bfloat16)
pipe21.enable_model_cpu_offload()
img = pipe21(
    prompt='A neon sign that reads "QWEN IMAGE 2.1", rainy night street',
    image=references if references else None,
    width=1024,
    height=1024,
    num_inference_steps=40,
).images[0]

# Qwen-Image / Qwen-Image-2512 (20B T2I with true_cfg_scale + negative prompt)
pipe = QwenImagePipeline.from_pretrained("Qwen/Qwen-Image-2512", torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()
img2 = pipe(
    prompt="...",
    negative_prompt=" ",
    width=1024,
    height=1024,
    num_inference_steps=50,
    true_cfg_scale=4.0,
).images[0]
```

## 3. VRAM, Offload & GGUF

- **`Qwen-Image-2.1` (7B):** Full BF16 ~20–24 GB VRAM; fits comfortably in **12–16 GB VRAM** with `ModelCpu` or `GroupLeaf` offload, and supports Apple Silicon MPS.
- **`Qwen-Image` / `Qwen-Image-2512` (20B):** Full BF16 ~56 GB VRAM.
  - **12–16 GB VRAM:** Use `SequentialCpu` / `GroupLeaf` offload, or load a GGUF transformer (`Q4_K_M` ~13 GB) via `QwenImageTransformer2DModel.from_single_file(..., quantization_config=GGUFQuantizationConfig(compute_dtype=dtype))`.
  - **24 GB VRAM:** `ModelCpu` offload with GGUF or `GroupLeaf` with BF16.
- **Grid:** Width and height multiples of **16 px**. Dtype: `bfloat16`.

## 4. Parameter Rules & Pitfalls

- **`Qwen-Image-2.1`:** Works with 0 references (pure T2I) or 1–10 reference images (`image=ref_or_list`); requires recent `diffusers` (`main`) and `transformers>=5.17`.
- **`Qwen-Image` / `Qwen-Image-2512`:** Uses `true_cfg_scale` (`~4.0`) paired with a non-empty `negative_prompt` (pass `" "` if user left it empty so CFG remains active).
- **Routing rule:** Repos containing `"edit"` route to `QwenImageEdit` (`QwenImageEditPlusPipeline`); non-edit `qwen-image` repos route to `QwenImage` (`QwenImage21Pipeline` for `2.1` / `2_1`, `QwenImagePipeline` for `2512` / base).
