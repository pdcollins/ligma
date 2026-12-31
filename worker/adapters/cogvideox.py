"""Adapter for Zhipu AI CogVideoX and CogVideoX1.5 (T2V & I2V)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from ..common import (
    CancelledError,
    apply_offload,
    apply_vae_memory_opts,
    configure_torch_runtime,
    export_to_video_atomic,
    inputs_by_role,
    load_image_or_video_frame,
    maybe_load_lora,
    opt_float,
    opt_int,
    pick_device,
    pick_dtype,
    resolve_prompt_text,
    staged_from_pretrained,
    switch_pipeline_class,
    to_uint8_pil,
)


def load_pipeline(model_id: str, system: dict[str, Any], tuning: dict[str, Any]) -> Any:
    import torch
    from diffusers import CogVideoXImageToVideoPipeline, CogVideoXPipeline

    device = pick_device(torch, system)
    dtype = pick_dtype(torch, system, device)
    configure_torch_runtime(torch, system, device)

    is_i2v_repo = "i2v" in model_id.lower()
    if is_i2v_repo:
        pipe = staged_from_pretrained(
            CogVideoXImageToVideoPipeline,
            model_id,
            device=device,
            dtype=dtype,
            system=system,
            torch_dtype=dtype,
        )
    else:
        pipe = staged_from_pretrained(
            CogVideoXPipeline,
            model_id,
            device=device,
            dtype=dtype,
            system=system,
            torch_dtype=dtype,
        )

    maybe_load_lora(pipe, tuning, system)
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
    model_id = str(item.get("model_id", "")).lower()
    is_v15 = "1.5" in model_id or "1_5" in model_id

    prompt = resolve_prompt_text(project_root, item)
    neg = str(item.get("negative_prompt", "")).strip()

    width = opt_int(tuning, "width", 720)
    height = opt_int(tuning, "height", 480)
    default_frames = 81 if is_v15 else 49
    default_fps = 16 if is_v15 else 8
    num_frames = opt_int(tuning, "num_frames", default_frames)
    steps = opt_int(tuning, "steps", 50)
    fps = opt_int(tuning, "fps", default_fps)
    seed = opt_int(tuning, "seed", 42)
    guidance = opt_float(tuning, "guidance_scale", 6.0)

    first_paths = inputs_by_role(project_root, resolved_inputs, "first_frame")
    if not first_paths:
        first_paths = inputs_by_role(project_root, resolved_inputs, "reference")

    def step_cb(_pipe: Any, step_idx: int, _timestep: Any, cb_kwargs: dict[str, Any]) -> dict[str, Any]:
        if is_cancelled():
            raise CancelledError("cancelled during CogVideoX denoising")
        on_progress(step_idx + 1, steps, f"CogVideoX step {step_idx + 1}/{steps}")
        return cb_kwargs

    gen = torch.Generator("cpu").manual_seed(seed)
    call_kwargs: dict[str, Any] = {
        "prompt": prompt,
        "width": width,
        "height": height,
        "num_frames": num_frames,
        "num_inference_steps": steps,
        "guidance_scale": guidance,
        "generator": gen,
        "callback_on_step_end": step_cb,
        "callback_on_step_end_tensor_inputs": ["latents"],
    }
    if neg:
        call_kwargs["negative_prompt"] = neg

    active_pipe = pipe
    if first_paths:
        from diffusers import CogVideoXImageToVideoPipeline

        call_kwargs["image"] = load_image_or_video_frame(
            first_paths[0], size=(width, height), which="last"
        )
        if not isinstance(pipe, CogVideoXImageToVideoPipeline):
            active_pipe = switch_pipeline_class(CogVideoXImageToVideoPipeline, pipe)

    with torch.inference_mode():
        raw_frames = active_pipe(**call_kwargs).frames[0]

    frames = [to_uint8_pil(f) for f in raw_frames]
    if tuning.get("drop_first_frame", False) and len(frames) > 1:
        frames = frames[1:]

    out_path = project_root / str(item["output_path"])
    on_progress(steps, steps, f"Encoding MP4 video ({len(frames)} frames @ {fps} fps)...")
    export_to_video_atomic(frames, out_path, fps=fps)
    return out_path
