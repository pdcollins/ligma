"""Adapter for Tencent HunyuanVideo-1.5 and HunyuanVideo (T2V & I2V)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from ..common import (
    CancelledError,
    apply_offload,
    apply_vae_memory_opts,
    attach_transformer_step_hooks,
    configure_torch_runtime,
    emit_active_status,
    export_to_video_atomic,
    inputs_by_role,
    is_cuda_device,
    load_image_or_video_frame,
    maybe_load_lora,
    opt_int,
    pick_device,
    pick_dtype,
    resolve_bnb_nf4,
    resolve_prompt_text,
    staged_from_pretrained,
    switch_pipeline_class,
    to_uint8_pil,
)


def _is_hunyuan15(model_id: str) -> bool:
    lower = model_id.lower()
    return "1.5" in lower or "1_5" in lower


def load_pipeline(model_id: str, system: dict[str, Any], tuning: dict[str, Any]) -> Any:
    import torch
    from diffusers import DiffusionPipeline

    device = pick_device(torch, system)
    dtype = pick_dtype(torch, system, device)
    configure_torch_runtime(torch, system, device)

    lower = model_id.lower()
    is_15 = _is_hunyuan15(model_id)
    is_i2v_repo = "i2v" in lower
    use_bnb_nf4 = resolve_bnb_nf4(system, device, model_id)
    load_kwargs: dict[str, Any] = {"torch_dtype": dtype}

    if use_bnb_nf4 and not is_15:
        from diffusers import BitsAndBytesConfig as DiffusersBnBConfig
        from diffusers import HunyuanVideoTransformer3DModel

        transformer = HunyuanVideoTransformer3DModel.from_pretrained(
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

    if is_15:
        try:
            if is_i2v_repo:
                from diffusers import HunyuanVideo15ImageToVideoPipeline

                pipe = staged_from_pretrained(
                    HunyuanVideo15ImageToVideoPipeline,
                    model_id,
                    device=device,
                    dtype=dtype,
                    system=system,
                    **load_kwargs,
                )
            else:
                from diffusers import HunyuanVideo15Pipeline

                pipe = staged_from_pretrained(
                    HunyuanVideo15Pipeline,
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
    else:
        try:
            if is_i2v_repo:
                from diffusers import HunyuanVideoImageToVideoPipeline

                pipe = staged_from_pretrained(
                    HunyuanVideoImageToVideoPipeline,
                    model_id,
                    device=device,
                    dtype=dtype,
                    system=system,
                    **load_kwargs,
                )
            else:
                from diffusers import HunyuanVideoPipeline

                pipe = staged_from_pretrained(
                    HunyuanVideoPipeline,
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

    if not is_15:
        maybe_load_lora(pipe, tuning, system)
    if use_bnb_nf4 and not is_15 and is_cuda_device(device):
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
) -> Path:
    import torch

    tuning = item.get("tuning", {})
    model_id = str(item.get("model_id", ""))
    is_15 = _is_hunyuan15(model_id)

    prompt = resolve_prompt_text(project_root, item)
    neg = str(item.get("negative_prompt", "")).strip()

    width = opt_int(tuning, "width", 848)
    height = opt_int(tuning, "height", 480)
    num_frames = opt_int(tuning, "num_frames", 61)
    steps = opt_int(tuning, "steps", 30)
    fps = opt_int(tuning, "fps", 24)
    seed = opt_int(tuning, "seed", 42)

    first_paths = inputs_by_role(project_root, resolved_inputs, "first_frame")
    if not first_paths:
        first_paths = inputs_by_role(project_root, resolved_inputs, "reference")

    def step_cb(_pipe: Any, step_idx: int, _timestep: Any, cb_kwargs: dict[str, Any]) -> dict[str, Any]:
        if is_cancelled():
            raise CancelledError("cancelled during HunyuanVideo denoising")
        on_progress(step_idx + 1, steps, f"HunyuanVideo step {step_idx + 1}/{steps}")
        return cb_kwargs

    import inspect

    gen = torch.Generator("cpu").manual_seed(seed)
    call_kwargs: dict[str, Any] = {
        "prompt": prompt,
        "num_frames": num_frames,
        "num_inference_steps": steps,
        "generator": gen,
    }
    if not is_15:
        call_kwargs["width"] = width
        call_kwargs["height"] = height
        if tuning.get("guidance_scale") is not None:
            call_kwargs["guidance_scale"] = float(tuning["guidance_scale"])
    else:
        if neg:
            call_kwargs["negative_prompt"] = neg
        if not first_paths:
            call_kwargs["width"] = width
            call_kwargs["height"] = height

    active_pipe = pipe
    if first_paths and is_15:
        from diffusers import HunyuanVideo15ImageToVideoPipeline

        call_kwargs["image"] = load_image_or_video_frame(
            first_paths[0], size=(width, height), which="last"
        )
        if not isinstance(pipe, HunyuanVideo15ImageToVideoPipeline):
            active_pipe = switch_pipeline_class(HunyuanVideo15ImageToVideoPipeline, pipe)
    elif first_paths and not is_15:
        from diffusers import HunyuanVideoImageToVideoPipeline

        call_kwargs["image"] = load_image_or_video_frame(
            first_paths[0], size=(width, height), which="last"
        )
        if not isinstance(pipe, HunyuanVideoImageToVideoPipeline):
            active_pipe = switch_pipeline_class(HunyuanVideoImageToVideoPipeline, pipe)

    # HunyuanVideo15Pipeline does not expose `callback_on_step_end`; attach transformer forward
    # hooks as fallback so progress, cancellation, and MPS sync still run every step.
    try:
        sig_params = inspect.signature(active_pipe.__call__).parameters
    except (TypeError, ValueError):
        sig_params = {}
    step_handles: list[Any] = []
    if "callback_on_step_end" in sig_params:
        call_kwargs["callback_on_step_end"] = step_cb
        if "callback_on_step_end_tensor_inputs" in sig_params:
            call_kwargs["callback_on_step_end_tensor_inputs"] = ["latents"]
    else:
        step_handles = attach_transformer_step_hooks(
            active_pipe,
            steps,
            "HunyuanVideo-1.5" if is_15 else "HunyuanVideo",
            on_progress,
            is_cancelled,
            torch,
        )
        on_progress(0, steps, f"HunyuanVideo-1.5 denoising ({steps} steps)...")

    try:
        with torch.inference_mode():
            raw_frames = active_pipe(**call_kwargs).frames[0]
    finally:
        for h in step_handles:
            try:
                h.remove()
            except Exception:
                pass

    frames = [to_uint8_pil(f) for f in raw_frames]
    if tuning.get("drop_first_frame", False) and len(frames) > 1:
        frames = frames[1:]

    out_path = project_root / str(item["output_path"])
    on_progress(steps, steps, f"Encoding MP4 video ({len(frames)} frames @ {fps} fps)...")
    export_to_video_atomic(frames, out_path, fps=fps)
    return out_path
