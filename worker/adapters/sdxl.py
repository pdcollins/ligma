"""Adapter for Stable Diffusion XL (SDXL base, Turbo, and community checkpoints)."""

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
    maybe_load_ip_adapter,
    maybe_load_lora,
    opt_float,
    opt_int,
    pick_device,
    pick_dtype,
    resolve_prompt_text,
    save_generated_images,
    staged_from_pretrained,
    switch_pipeline_class,
)


def load_pipeline(model_id: str, system: dict[str, Any], tuning: dict[str, Any]) -> Any:
    import torch
    from diffusers import StableDiffusionXLPipeline

    device = pick_device(torch, system)
    dtype = pick_dtype(torch, system, device)
    configure_torch_runtime(torch, system, device)

    load_kwargs: dict[str, Any] = {"torch_dtype": dtype, "use_safetensors": True}
    if dtype == torch.float16:
        try:
            pipe = staged_from_pretrained(
                StableDiffusionXLPipeline,
                model_id,
                device=device,
                dtype=dtype,
                system=system,
                variant="fp16",
                **load_kwargs,
            )
        except Exception:
            pipe = staged_from_pretrained(
                StableDiffusionXLPipeline,
                model_id,
                device=device,
                dtype=dtype,
                system=system,
                **load_kwargs,
            )
    else:
        pipe = staged_from_pretrained(
            StableDiffusionXLPipeline,
            model_id,
            device=device,
            dtype=dtype,
            system=system,
            **load_kwargs,
        )

    apply_classic_scheduler(pipe, tuning.get("scheduler"))
    maybe_load_lora(pipe, tuning, system)
    maybe_load_ip_adapter(
        pipe,
        tuning,
        default_repo="h94/IP-Adapter",
        default_subfolder="sdxl_models",
        default_weight_name="ip-adapter-plus-face_sdxl_vit-h.safetensors",
        default_image_encoder="models/image_encoder",
    )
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
    model_id = str(item.get("model_id", "")).lower()
    is_turbo = "turbo" in model_id

    prompt = resolve_prompt_text(project_root, item)
    neg = str(item.get("negative_prompt", "")).strip()
    max_dim = int(tuning.get("max_reference_dim") or system.get("max_reference_dim", 1024))
    ref_paths = inputs_by_role(project_root, resolved_inputs, "reference")

    default_steps = 4 if is_turbo else 30
    default_guidance = 0.0 if is_turbo else 7.0
    steps = opt_int(tuning, "steps", default_steps)
    guidance = opt_float(tuning, "guidance_scale", default_guidance)
    width = opt_int(tuning, "width", 1024)
    height = opt_int(tuning, "height", 1024)
    seed = opt_int(tuning, "seed", 42)
    num_images = max(1, opt_int(tuning, "num_images_per_prompt", 1))

    def step_cb(_pipe: Any, step_idx: int, _timestep: Any, cb_kwargs: dict[str, Any]) -> dict[str, Any]:
        if is_cancelled():
            raise CancelledError("cancelled during SDXL denoising")
        on_progress(step_idx + 1, steps, f"SDXL step {step_idx + 1}/{steps}")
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
    ip_adapter_active = bool(getattr(pipe, "_ligma_ip_adapter_active", False))
    if ref_paths and ip_adapter_active:
        extra = tuning.get("extra") if isinstance(tuning.get("extra"), dict) else {}
        if hasattr(pipe, "set_ip_adapter_scale"):
            raw_scale = extra.get("ip_adapter_scale")
            scale = max(0.0, min(1.5, float(0.65 if raw_scale is None else raw_scale)))
            pipe.set_ip_adapter_scale(scale)
        call_kwargs["ip_adapter_image"] = load_reference_image(ref_paths[0], max_dim=max_dim, align=16)
        call_kwargs["width"] = width
        call_kwargs["height"] = height
    elif ref_paths:
        from diffusers import StableDiffusionXLImg2ImgPipeline

        active_pipe = switch_pipeline_class(StableDiffusionXLImg2ImgPipeline, pipe)
        call_kwargs["image"] = load_reference_image(ref_paths[0], max_dim=max_dim, align=16)
        call_kwargs["strength"] = float(
            0.75 if tuning.get("strength") is None else tuning["strength"]
        )
    else:
        if ip_adapter_active:
            # UNet2DConditionModel with IP-Adapter attached requires `ip_adapter_image` even for
            # reference-less prompts (e.g. Stage 0 Hero); zeroing scale neutralizes its influence.
            from PIL import Image

            if hasattr(pipe, "set_ip_adapter_scale"):
                pipe.set_ip_adapter_scale(0.0)
            call_kwargs["ip_adapter_image"] = Image.new("RGB", (224, 224), (128, 128, 128))
        call_kwargs["width"] = width
        call_kwargs["height"] = height

    with torch.inference_mode():
        result = active_pipe(**call_kwargs)

    out_path = project_root / str(item["output_path"])
    saved = save_generated_images(list(result.images), out_path, tuning)
    return saved if len(saved) > 1 else saved[0]
