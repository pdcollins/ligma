"""Adapter for FLUX.1 (FLUX.1-dev, FLUX.1-schnell, FLUX.1-Kontext-dev)."""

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
    maybe_load_ip_adapter,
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
    if should_use_mlx(model_id, system, tuning=tuning):
        return load_mflux_pipeline("flux1", model_id, system, tuning)
    import torch
    from diffusers import FluxPipeline

    device = pick_device(torch, system)
    dtype = pick_dtype(torch, system, device)
    configure_torch_runtime(torch, system, device)

    lower = model_id.lower()
    is_kontext = "kontext" in lower
    use_bnb_nf4 = resolve_bnb_nf4(system, device, model_id)
    load_kwargs: dict[str, Any] = {"torch_dtype": dtype}

    default_base = (
        "black-forest-labs/FLUX.1-Kontext-dev"
        if is_kontext
        else (
            "black-forest-labs/FLUX.1-schnell"
            if "schnell" in lower
            else "black-forest-labs/FLUX.1-dev"
        )
    )
    gguf_path, base_repo = resolve_gguf_source(model_id, tuning.get("gguf_file"), default_base)
    if gguf_path:
        from diffusers import FluxTransformer2DModel, GGUFQuantizationConfig

        transformer = FluxTransformer2DModel.from_single_file(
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
        from diffusers import FluxTransformer2DModel

        transformer = FluxTransformer2DModel.from_pretrained(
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

    if is_kontext:
        from diffusers import FluxKontextPipeline

        pipe = staged_from_pretrained(
            FluxKontextPipeline,
            model_id,
            device=device,
            dtype=dtype,
            system=system,
            **load_kwargs,
        )
    else:
        pipe = staged_from_pretrained(
            FluxPipeline,
            model_id,
            device=device,
            dtype=dtype,
            system=system,
            **load_kwargs,
        )

    maybe_load_lora(pipe, tuning, system)
    if not is_kontext:
        maybe_load_ip_adapter(
            pipe,
            tuning,
            default_repo="XLabs-AI/flux-ip-adapter",
            default_weight_name="ip_adapter.safetensors",
            default_image_encoder="openai/clip-vit-large-patch14",
        )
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
    model_id = str(item.get("model_id", ""))
    lower = model_id.lower()
    is_schnell = "schnell" in lower
    is_kontext = "kontext" in lower

    prompt = resolve_prompt_text(project_root, item)
    max_dim = int(tuning.get("max_reference_dim") or system.get("max_reference_dim", 1024))
    ref_paths = inputs_by_role(project_root, resolved_inputs, "reference")

    default_steps = 4 if is_schnell else 28
    default_guidance = 0.0 if is_schnell else (2.5 if is_kontext else 3.5)
    steps = opt_int(tuning, "steps", default_steps)
    guidance = opt_float(tuning, "guidance_scale", default_guidance)
    width = opt_int(tuning, "width", 1024)
    height = opt_int(tuning, "height", 1024)
    seed = opt_int(tuning, "seed", 42)
    num_images = max(1, opt_int(tuning, "num_images_per_prompt", 1))

    def step_cb(_pipe: Any, step_idx: int, _timestep: Any, cb_kwargs: dict[str, Any]) -> dict[str, Any]:
        if is_cancelled():
            raise CancelledError("cancelled during FLUX.1 denoising")
        on_progress(step_idx + 1, steps, f"FLUX.1 step {step_idx + 1}/{steps}")
        return cb_kwargs

    gen = torch.Generator("cpu").manual_seed(seed)
    call_kwargs: dict[str, Any] = {
        "prompt": prompt,
        "height": height,
        "width": width,
        "num_inference_steps": steps,
        "guidance_scale": 0.0 if is_schnell else guidance,
        "num_images_per_prompt": num_images,
        "generator": gen,
        "callback_on_step_end": step_cb,
        "callback_on_step_end_tensor_inputs": ["latents"],
    }
    if is_schnell:
        call_kwargs["max_sequence_length"] = 256

    active_pipe = pipe
    ip_adapter_active = bool(getattr(pipe, "_ligma_ip_adapter_active", False))
    if is_kontext:
        if ref_paths:
            call_kwargs["image"] = load_reference_image(ref_paths[0], max_dim=max_dim, align=16)
    elif ref_paths and ip_adapter_active:
        extra = tuning.get("extra") if isinstance(tuning.get("extra"), dict) else {}
        if hasattr(pipe, "set_ip_adapter_scale"):
            raw_scale = extra.get("ip_adapter_scale")
            scale = max(0.0, min(1.5, float(0.65 if raw_scale is None else raw_scale)))
            pipe.set_ip_adapter_scale(scale)
        call_kwargs["ip_adapter_image"] = load_reference_image(ref_paths[0], max_dim=max_dim, align=16)
    elif ref_paths:
        from diffusers import FluxImg2ImgPipeline

        active_pipe = switch_pipeline_class(FluxImg2ImgPipeline, pipe)
        call_kwargs["image"] = load_reference_image(ref_paths[0], max_dim=max_dim, align=16)
        call_kwargs["strength"] = float(
            0.75 if tuning.get("strength") is None else tuning["strength"]
        )
    elif ip_adapter_active:
        from PIL import Image

        if hasattr(pipe, "set_ip_adapter_scale"):
            pipe.set_ip_adapter_scale(0.0)
        call_kwargs["ip_adapter_image"] = Image.new("RGB", (224, 224), (128, 128, 128))

    with torch.inference_mode():
        result = active_pipe(**call_kwargs)

    out_path = project_root / str(item["output_path"])
    saved = save_generated_images(list(result.images), out_path, tuning)
    return saved if len(saved) > 1 else saved[0]
