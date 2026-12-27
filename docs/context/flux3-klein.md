# FLUX.3 Image Klein (`diffusers` `ModularPipeline` & Apple Silicon `mflux`)

Verified against `black-forest-labs/flux-3-image-klein` / `black-forest-labs/flux-3-image-klein-base`, `diffusers.modular_pipelines.flux3` (`diffusers >= 0.44.0.dev0`), and `mflux.models.flux3`.

## 1. Repositories & Licenses

| Repo ID | Pipeline / Backend | Params | Steps | Guidance / CFG | License / Gating |
| --- | --- | --- | --- | --- | --- |
| `black-forest-labs/flux-3-image-klein` | `Flux3DistilledModularPipeline` / `mflux` | 5.6B DiT + Qwen3-VL-4B | `16` (flow-map distilled) | **None** (no CFG / no negative prompt) | FLUX Kommunity License v1.0 (**Gated**) |
| `black-forest-labs/flux-3-image-klein-base` | `Flux3ModularPipeline` / `mflux` | 5.6B DiT + Qwen3-VL-4B | `50` (undistilled) | `3.5` (`ClassifierFreeGuidance`; negative prompt in Diffusers) | FLUX Kommunity License v1.0 (**Gated**) |
| `mflux-community/flux-3-image-klein-mflux-q{8,6,4}` | Native Apple Silicon MLX (`mflux`) | 5.6B (pre-quantized) | `16` (`50` on `-base`) | None (`3.5` on `-base`) | FLUX Kommunity License v1.0 |
| `unsloth/flux-3-image-klein-GGUF` / `FP8` | `Flux3Transformer2DModel.from_single_file` | 5.6B (GGUF/FP8) | `16` | None | FLUX Kommunity License v1.0 |
| `black-forest-labs/flux-3-image-klein-pup` | Optional 9B Prompt Upsampler (`Qwen3.5-9B`) | 9B VLM (~18.8 GB BF16) | — | Companion VLM (not loaded by `ligma` worker; use Local LLM Prompt Expansion or GGUF) | FLUX Kommunity License v1.0 (**Gated**) |

## 2. Minimal Verified Diffusers Usage (`ModularPipeline`)

`Flux3AutoBlocks` / `Flux3DistilledAutoBlocks` include `prompt_upsampler` (`flux-3-image-klein-pup`, 18.8 GB) by default. Pop it to encode the prompt verbatim without downloading/loading the extra 9B VLM:

```python
import torch
from diffusers import ComponentsManager, ModularPipelineBlocks

blocks = ModularPipelineBlocks.from_pretrained("black-forest-labs/flux-3-image-klein")
blocks.sub_blocks.pop("prompt_upsampler", None)

manager = ComponentsManager()
manager.enable_auto_cpu_offload(device="cuda")  # omit on >=32 GB VRAM or MPS
pipe = blocks.init_pipeline("black-forest-labs/flux-3-image-klein", components_manager=manager)
pipe.load_components(dtype={"vae": torch.float32, "default": torch.bfloat16})

# Base checkpoint (`flux-3-image-klein-base`) adjusts CFG via guider:
# pipe.guider = pipe.guider.new(guidance_scale=3.5)

images = pipe(
    prompt="Full-color outdoor photograph, ...",
    image=ref_images or None,  # 1–10 PIL images for editing / multi-ref composition
    height=1024,
    width=1024,
    num_inference_steps=16,  # 50 on -base
    generator=torch.Generator("cpu").manual_seed(42),
    output="images",
)
images[0].save("out.png")
```

## 3. Native Apple Silicon MLX (`mflux`)

`mflux` runs `black-forest-labs/flux-3-image-klein` and `-base` directly on Apple Silicon Metal (`Flux3Klein` / `Flux3KleinEdit`, `ModelConfig.flux3_image_klein()` / `flux3_image_klein_base()`) with native BF16 or `-q 8` / `-q 4` quantization, 128-row stripped VAE decode (~1.6 GB peak at 1024²), and LoRA loading (BFL, Diffusers/PEFT, and Kohya keys). Note: `mflux` FLUX.3 does not support `--negative-prompt`.

## 4. Memory, Offload & Disk Footprint

- **Core weights (~20.3 GB BF16):** `transformer/` (11.1 GB) + `text_encoder/` Qwen3-VL-4B (8.9 GB) + `vae/` `AutoencoderKLFlux2` (0.3 GB).
- **Redundant repo files:** The official repos also bundle BFL single-file `model.safetensors`, `ae.safetensors`, and `variants/{fp8r,nvfp4}/` (~11+ GB extra). Exclude them with `hf download --exclude "model.safetensors" "ae.safetensors" "variants/*"` when using Diffusers or `mflux`.
- **VRAM / Unified Memory:**
  - **24+ GB VRAM / 32+ GB Apple Silicon:** Full BF16 runs smoothly (use `ComponentsManager.enable_auto_cpu_offload` on 24 GB CUDA or `StagedUnload` / `mflux` on Apple Silicon).
  - **12–16 GB VRAM:** Enable `ComponentsManager` CPU offload (or GGUF Q4–Q8 / `BFLQuantizationConfig` FP8/NVFP4).
  - **16–24 GB Apple Silicon:** Use `mflux` with 4-bit or 8-bit MLX quantization (`~5–9 GB` on disk).

## 5. Parameter Rules & Pitfalls

- **Spatial grid:** Width and height must be multiples of **16 px** (supports up to 4K; default `1024 × 1024`).
- **Scheduler:** Fixed flow-matching shift `6.93` (`FlowMatchEulerDiscreteScheduler` / `Flux3FlowMapScheduler`).
- **Distilled vs. Base:** Distilled (`flux-3-image-klein`) runs **16 steps**, **no guider / no `negative_prompt`**. Base (`flux-3-image-klein-base`) runs **50 steps**, **`guidance_scale = 3.5`**, supports `negative_prompt` in Diffusers.
- **References:** Accepts **1–10** PIL reference images via `image=` (`Flux3ImageProcessor` pads 1 ref up to 4 MP or crops multi-refs under 1 MP each).
- **Bounding-box layout:** Append a single-line JSON array of `{"id", "bbox": [y_min, x_min, y_max, x_max], "desc"}` (0–1000 grid) to the prompt and cite elements as `<id>` in the caption (edits use `"from": "ref_image_0"|"target"`, `"src_bbox"`, `"tgt_bbox"`).
- **LoRA:** Supported via `Flux3LoraLoaderMixin` (`pipe.load_lora_weights(...)`) in Diffusers and `lora_paths` / `lora_scales` in `mflux`.
