"""Adapter for HiDream-ai HiDream-I1 (Full / Dev / Fast via HiDreamImagePipeline)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from ..common import (
    CancelledError,
    apply_offload,
    apply_vae_memory_opts,
    configure_torch_runtime,
    emit_active_status,
    is_cuda_device,
    maybe_load_lora,
    opt_float,
    opt_int,
    pick_device,
    pick_dtype,
    resolve_bnb_nf4,
    resolve_prompt_text,
    save_generated_images,
    staged_from_pretrained,
)


def load_pipeline(model_id: str, system: dict[str, Any], tuning: dict[str, Any]) -> Any:
    import torch
    from diffusers import DiffusionPipeline

    device = pick_device(torch, system)
    dtype = pick_dtype(torch, system, device)
    configure_torch_runtime(torch, system, device)

    use_bnb_nf4 = resolve_bnb_nf4(system, device, model_id)
    load_kwargs: dict[str, Any] = {"torch_dtype": dtype}

    if use_bnb_nf4:
        from diffusers import BitsAndBytesConfig as DiffusersBnBConfig
        from diffusers import HiDreamImageTransformer2DModel

        transformer = HiDreamImageTransformer2DModel.from_pretrained(
            model_id,
            subfolder="transformer",
            quantization_config=DiffusersBnBConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
            ),
            torch_dtype=dtype,
        )
        load_kwargs["transformer"] = transformer

    try:
        from diffusers import HiDreamImagePipeline

        pipe = staged_from_pretrained(
            HiDreamImagePipeline,
            model_id,
            device=device,
            dtype=dtype,
            system=system,
            **load_kwargs,
        )
    except Exception:
        pipe = staged_from_pretrained(
            DiffusionPipeline,
            model_id,
            device=device,
            dtype=dtype,
            system=system,
            **load_kwargs,
        )

    maybe_load_lora(pipe, tuning, system)
    if use_bnb_nf4 and is_cuda_device(device):
        emit_active_status("Configuring 4-bit model CPU offload...")
        pipe.enable_model_cpu_offload()
    else:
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
) -> Path | list[Path]:
    import torch

    tuning = item.get("tuning", {})
    lower = str(item.get("model_id", "")).lower()
    is_fast = "fast" in lower
    is_dev = "dev" in lower
    is_distilled = is_fast or is_dev

    prompt = resolve_prompt_text(project_root, item)
    neg = str(item.get("negative_prompt", "")).strip()

    default_steps = 16 if is_fast else (28 if is_dev else 50)
    default_guidance = 0.0 if is_distilled else 5.0
    steps = opt_int(tuning, "steps", default_steps)
    guidance = opt_float(tuning, "guidance_scale", default_guidance)
    width = opt_int(tuning, "width", 1024)
    height = opt_int(tuning, "height", 1024)
    seed = opt_int(tuning, "seed", 42)
    num_images = max(1, opt_int(tuning, "num_images_per_prompt", 1))

    def step_cb(_pipe: Any, step_idx: int, _timestep: Any, cb_kwargs: dict[str, Any]) -> dict[str, Any]:
        if is_cancelled():
            raise CancelledError("cancelled during HiDream-I1 denoising")
        on_progress(step_idx + 1, steps, f"HiDream-I1 step {step_idx + 1}/{steps}")
        return cb_kwargs

    gen = torch.Generator("cpu").manual_seed(seed)
    call_kwargs: dict[str, Any] = {
        "prompt": prompt,
        "height": height,
        "width": width,
        "num_inference_steps": steps,
        "guidance_scale": 0.0 if is_distilled else guidance,
        "num_images_per_prompt": num_images,
        "max_sequence_length": opt_int(tuning, "max_sequence_length", 256),
        "generator": gen,
        "callback_on_step_end": step_cb,
        "callback_on_step_end_tensor_inputs": ["latents"],
    }
    if neg and not is_distilled:
        call_kwargs["negative_prompt"] = neg

    with torch.inference_mode():
        result = pipe(**call_kwargs)

    out_path = project_root / str(item["output_path"])
    saved = save_generated_images(list(result.images), out_path, tuning)
    return saved if len(saved) > 1 else saved[0]
