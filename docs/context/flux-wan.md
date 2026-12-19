# FLUX, WAN & Prompt Expansion Notes

Status: **planned** reference for the future Python worker (`diffusers` + `torch`).

## Install baseline

```sh
pip install --upgrade diffusers transformers torch accelerate
```

## FLUX (Text-to-Image) — `FluxPipeline`

```python
import torch
from diffusers import FluxPipeline

pipe = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-schnell",
    torch_dtype=torch.bfloat16,
)
# Prefer cpu offload when VRAM/unified memory is tight:
# pipe.enable_model_cpu_offload()
pipe.to(device)  # "cuda" on Arch Linux, "mps" on macOS Apple Silicon

image = pipe(
    prompt=prompt,
    num_inference_steps=4,   # schnell uses ~4 steps
    guidance_scale=0.0,      # schnell uses 0.0; dev models use higher CFG
    height=1024,
    width=1024,
).images[0]
image.save("outputs/flux_out.png")
```

Notes:
- Keep model IDs configurable (`FLUX.1-schnell` for fast drafts; dev/other checkpoints opt-in).
- Always expose `enable_model_cpu_offload()` fallback for constrained VRAM.
- On macOS MPS, verify `bfloat16` support for the installed PyTorch version; fall back to `float16` if an op fails.

## WAN (Text-to-Video) — `WanPipeline`

```python
import torch
from diffusers import WanPipeline
from diffusers.utils import export_to_video

pipe = WanPipeline.from_pretrained(
    "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
    torch_dtype=torch.bfloat16,
)
pipe.to(device)  # or pipe.enable_model_cpu_offload()

frames = pipe(
    prompt=prompt,
    num_frames=81,
    guidance_scale=5.0,
    height=480,
    width=832,
).frames[0]
export_to_video(frames, "outputs/wan_out.mp4", fps=16)
```

Notes:
- Start with `Wan2.1-T2V-1.3B-Diffusers` for local dev before larger variants.
- Video export requires `imageio` / `imageio-ffmpeg` (or `ffmpeg` on PATH).
- Emit per-step progress callbacks into the JSONL event stream so the Rune UI stays responsive.

## Prompt expansion (optional local LLM)

Planned as an opt-in pre-step controlled by the UI `expand_prompt` toggle:
- Input: raw user prompt + target mode (`image` / `video`).
- Output: expanded prompt string (keep original prompt editable so expansion is transparent and reversible).
- Runtime candidates: local HTTP endpoint (e.g., `llama.cpp` / Ollama) or in-worker `transformers` small instruct model.
- Release model memory before running FLUX/WAN if VRAM is shared.
