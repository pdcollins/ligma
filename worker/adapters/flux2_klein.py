"""Adapter for black-forest-labs/FLUX.2-klein-9b-kv (Flux2KleinKVPipeline)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from ..common import (
    CancelledError,
    apply_offload,
    apply_vae_memory_opts,
    configure_torch_runtime,
    inputs_by_role,
    load_reference_image,
    pick_device,
    pick_dtype,
    resolve_prompt_text,
)


def load_pipeline(model_id: str, system: dict[str, Any], tuning: dict[str, Any]) -> Any:
    import torch
    from diffusers import DiffusionPipeline, Flux2KleinKVPipeline

    device = pick_device(torch, system)
    dtype = pick_dtype(torch, system, device)
    configure_torch_runtime(torch, system, device)

    lower = model_id.lower()
    if "kv" in lower:
        pipe = Flux2KleinKVPipeline.from_pretrained(model_id, torch_dtype=dtype)
    else:
        try:
            from diffusers import Flux2KleinPipeline

            pipe = Flux2KleinPipeline.from_pretrained(model_id, torch_dtype=dtype)
        except Exception:
            pipe = DiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)
    apply_offload(pipe, torch, system, device)
    apply_vae_memory_opts(pipe, system)
    return pipe


def run_item(
    pipe: Any,
    project_root: Path,
    item: dict[str, Any],
    resolved_inputs: list[dict[str, Any]],
    system: dict[str, Any],
    is_cancelled: Callable[[], bool],
    on_progress: Callable[[int, int, str], None],
) -> Path:
    import torch
    from PIL import Image

    tuning = item.get("tuning", {})
    prompt = resolve_prompt_text(project_root, item)
    max_dim = int(tuning.get("max_reference_dim") or system.get("max_reference_dim", 768))
    ref_paths = inputs_by_role(project_root, resolved_inputs, "reference")
    references = [load_reference_image(p, max_dim=max_dim, align=16) for p in ref_paths]

    steps = int(tuning.get("steps", 4))
    width = int(tuning.get("width", 1024))
    height = int(tuning.get("height", 1024))
    seed = int(tuning.get("seed", 42))
    num_images = int(tuning.get("num_images_per_prompt", 1))

    def step_cb(_pipe: Any, step_idx: int, _timestep: Any, cb_kwargs: dict[str, Any]) -> dict[str, Any]:
        if is_cancelled():
            raise CancelledError("cancelled during FLUX.2-klein denoising")
        on_progress(step_idx + 1, steps, f"FLUX.2-klein step {step_idx + 1}/{steps}")
        return cb_kwargs

    gen = torch.Generator("cpu").manual_seed(seed)
    with torch.inference_mode():
        result = pipe(
            prompt=prompt,
            image=references if references else None,
            height=height,
            width=width,
            num_inference_steps=steps,
            num_images_per_prompt=num_images,
            generator=gen,
            callback_on_step_end=step_cb,
            callback_on_step_end_tensor_inputs=["latents"],
        )

    img = result.images[0].convert("RGB")
    resize_out = tuning.get("resize_output")
    if isinstance(resize_out, list) and len(resize_out) == 2:
        rw, rh = int(resize_out[0]), int(resize_out[1])
        if img.size != (rw, rh):
            img = img.resize((rw, rh), Image.Resampling.LANCZOS)

    out_path = project_root / str(item["output_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path
