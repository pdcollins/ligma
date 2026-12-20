"""Adapter for Stable Diffusion 1.5 and community SD 1.5 checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from ..common import (
    CancelledError,
    apply_classic_scheduler,
    apply_offload,
    apply_vae_memory_opts,
    configure_torch_runtime,
    inputs_by_role,
    load_reference_image,
    maybe_load_lora,
    maybe_resize_output,
    pick_device,
    pick_dtype,
    resolve_prompt_text,
)


def load_pipeline(model_id: str, system: dict[str, Any], tuning: dict[str, Any]) -> Any:
    import torch
    from diffusers import StableDiffusionPipeline

    device = pick_device(torch, system)
    dtype = pick_dtype(torch, system, device)
    configure_torch_runtime(torch, system, device)

    pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)
    apply_classic_scheduler(pipe, tuning.get("scheduler"))
    apply_offload(pipe, torch, system, device)
    apply_vae_memory_opts(pipe, system)
    maybe_load_lora(pipe, tuning)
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

    tuning = item.get("tuning", {})
    prompt = resolve_prompt_text(project_root, item)
    neg = str(item.get("negative_prompt", "")).strip()
    max_dim = int(tuning.get("max_reference_dim") or system.get("max_reference_dim", 512))
    ref_paths = inputs_by_role(project_root, resolved_inputs, "reference")

    steps = int(tuning.get("steps", 30))
    guidance = float(7.5 if tuning.get("guidance_scale") is None else tuning["guidance_scale"])
    width = int(tuning.get("width", 512))
    height = int(tuning.get("height", 512))
    seed = int(tuning.get("seed", 42))
    num_images = int(tuning.get("num_images_per_prompt", 1))

    def step_cb(_pipe: Any, step_idx: int, _timestep: Any, cb_kwargs: dict[str, Any]) -> dict[str, Any]:
        if is_cancelled():
            raise CancelledError("cancelled during SD 1.5 denoising")
        on_progress(step_idx + 1, steps, f"SD 1.5 step {step_idx + 1}/{steps}")
        return cb_kwargs

    gen = torch.Generator("cpu").manual_seed(seed)
    call_kwargs: dict[str, Any] = {
        "prompt": prompt,
        "num_inference_steps": steps,
        "guidance_scale": guidance,
        "num_images_per_prompt": num_images,
        "generator": gen,
        "callback_on_step_end": step_cb,
        "callback_on_step_end_tensor_inputs": ["latents"],
    }
    if neg:
        call_kwargs["negative_prompt"] = neg

    active_pipe = pipe
    if ref_paths:
        from diffusers import StableDiffusionImg2ImgPipeline

        active_pipe = StableDiffusionImg2ImgPipeline.from_pipe(pipe)
        call_kwargs["image"] = load_reference_image(ref_paths[0], max_dim=max_dim, align=8)
        call_kwargs["strength"] = float(
            0.75 if tuning.get("strength") is None else tuning["strength"]
        )
    else:
        call_kwargs["width"] = width
        call_kwargs["height"] = height

    with torch.inference_mode():
        result = active_pipe(**call_kwargs)

    img = maybe_resize_output(result.images[0].convert("RGB"), tuning)
    out_path = project_root / str(item["output_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path
