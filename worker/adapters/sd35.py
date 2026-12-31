"""Adapter for Stable Diffusion 3.5 (Large, Large-Turbo, Medium)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from ..common import (
    CancelledError,
    apply_offload,
    apply_vae_memory_opts,
    configure_torch_runtime,
    emit_active_status,
    inputs_by_role,
    is_cuda_device,
    load_reference_image,
    maybe_load_lora,
    opt_float,
    opt_int,
    pick_device,
    pick_dtype,
    resolve_bnb_nf4,
    resolve_gguf_source,
    resolve_prompt_text,
    save_generated_images,
    staged_from_pretrained,
    switch_pipeline_class,
)
from ..mlx_runtime import MlxPipelineHandle, load_mflux_pipeline, run_mflux_image, should_use_mlx


def load_pipeline(model_id: str, system: dict[str, Any], tuning: dict[str, Any]) -> Any:
    if should_use_mlx(model_id, system, tuning=tuning, require_mlx_repo=True):
        return load_mflux_pipeline("sd35", model_id, system, tuning)
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler, StableDiffusion3Pipeline

    device = pick_device(torch, system)
    dtype = pick_dtype(torch, system, device)
    configure_torch_runtime(torch, system, device)

    use_bnb_nf4 = resolve_bnb_nf4(system, device, model_id)
    load_kwargs: dict[str, Any] = {"torch_dtype": dtype}

    default_base = (
        "stabilityai/stable-diffusion-3.5-medium"
        if "medium" in model_id.lower()
        else (
            "stabilityai/stable-diffusion-3.5-large-turbo"
            if "turbo" in model_id.lower()
            else "stabilityai/stable-diffusion-3.5-large"
        )
    )
    gguf_path, base_repo = resolve_gguf_source(model_id, tuning.get("gguf_file"), default_base)
    if gguf_path:
        from diffusers import GGUFQuantizationConfig, SD3Transformer2DModel

        transformer = SD3Transformer2DModel.from_single_file(
            gguf_path,
            quantization_config=GGUFQuantizationConfig(compute_dtype=dtype),
            torch_dtype=dtype,
            config=base_repo,
            subfolder="transformer",
        )
        load_kwargs["transformer"] = transformer
        model_id = base_repo
    elif use_bnb_nf4:
        from diffusers import BitsAndBytesConfig as DiffusersBnBConfig
        from diffusers import SD3Transformer2DModel

        transformer = SD3Transformer2DModel.from_pretrained(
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

    pipe = staged_from_pretrained(
        StableDiffusion3Pipeline,
        model_id,
        device=device,
        dtype=dtype,
        system=system,
        **load_kwargs,
    )

    if tuning.get("flow_shift") is not None:
        pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(
            pipe.scheduler.config, shift=float(tuning["flow_shift"])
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
    if isinstance(pipe, MlxPipelineHandle):
        return run_mflux_image(pipe, project_root, item, resolved_inputs, system, is_cancelled, on_progress)
    import torch

    tuning = item.get("tuning", {})
    model_id = str(item.get("model_id", "")).lower()
    is_turbo = "turbo" in model_id

    prompt = resolve_prompt_text(project_root, item)
    neg = str(item.get("negative_prompt", "")).strip()
    max_dim = int(tuning.get("max_reference_dim") or system.get("max_reference_dim", 1024))
    ref_paths = inputs_by_role(project_root, resolved_inputs, "reference")

    default_steps = 4 if is_turbo else 28
    default_guidance = 0.0 if is_turbo else 4.5
    steps = opt_int(tuning, "steps", default_steps)
    guidance = opt_float(tuning, "guidance_scale", default_guidance)
    width = opt_int(tuning, "width", 1024)
    height = opt_int(tuning, "height", 1024)
    seed = opt_int(tuning, "seed", 42)
    num_images = max(1, opt_int(tuning, "num_images_per_prompt", 1))

    def step_cb(_pipe: Any, step_idx: int, _timestep: Any, cb_kwargs: dict[str, Any]) -> dict[str, Any]:
        if is_cancelled():
            raise CancelledError("cancelled during SD 3.5 denoising")
        on_progress(step_idx + 1, steps, f"SD 3.5 step {step_idx + 1}/{steps}")
        return cb_kwargs

    gen = torch.Generator("cpu").manual_seed(seed)
    call_kwargs: dict[str, Any] = {
        "prompt": prompt,
        "num_inference_steps": steps,
        "guidance_scale": 0.0 if is_turbo else guidance,
        "num_images_per_prompt": num_images,
        "generator": gen,
        "callback_on_step_end": step_cb,
        "callback_on_step_end_tensor_inputs": ["latents"],
    }
    if neg and not is_turbo:
        call_kwargs["negative_prompt"] = neg

    active_pipe = pipe
    if ref_paths:
        from diffusers import StableDiffusion3Img2ImgPipeline

        active_pipe = switch_pipeline_class(StableDiffusion3Img2ImgPipeline, pipe)
        call_kwargs["image"] = load_reference_image(ref_paths[0], max_dim=max_dim, align=16)
        call_kwargs["strength"] = float(
            0.75 if tuning.get("strength") is None else tuning["strength"]
        )
    else:
        call_kwargs["width"] = width
        call_kwargs["height"] = height

    with torch.inference_mode():
        result = active_pipe(**call_kwargs)

    out_path = project_root / str(item["output_path"])
    saved = save_generated_images(list(result.images), out_path, tuning)
    return saved if len(saved) > 1 else saved[0]
