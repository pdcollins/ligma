"""Adapter for Zhipu AI CogVideoX and CogVideoX1.5 (T2V & I2V)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from ..common import (
    CancelledError,
    apply_offload,
    apply_vae_memory_opts,
    configure_torch_runtime,
    inputs_by_role,
    maybe_load_lora,
    pick_device,
    pick_dtype,
    resolve_prompt_text,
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
        pipe = CogVideoXImageToVideoPipeline.from_pretrained(model_id, torch_dtype=dtype)
    else:
        pipe = CogVideoXPipeline.from_pretrained(model_id, torch_dtype=dtype)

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
    from diffusers.utils import export_to_video
    from PIL import Image

    tuning = item.get("tuning", {})
    model_id = str(item.get("model_id", "")).lower()
    is_v15 = "1.5" in model_id or "1_5" in model_id

    prompt = resolve_prompt_text(project_root, item)
    neg = str(item.get("negative_prompt", "")).strip()

    width = int(tuning.get("width", 720))
    height = int(tuning.get("height", 480))
    default_frames = 81 if is_v15 else 49
    default_fps = 16 if is_v15 else 8
    num_frames = int(tuning.get("num_frames", default_frames))
    steps = int(tuning.get("steps", 50))
    fps = int(tuning.get("fps", default_fps))
    seed = int(tuning.get("seed", 42))
    guidance = float(6.0 if tuning.get("guidance_scale") is None else tuning["guidance_scale"])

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

        with Image.open(first_paths[0]) as im:
            call_kwargs["image"] = im.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
        if not isinstance(pipe, CogVideoXImageToVideoPipeline):
            active_pipe = CogVideoXImageToVideoPipeline.from_pipe(pipe)

    with torch.inference_mode():
        raw_frames = active_pipe(**call_kwargs).frames[0]

    frames = [to_uint8_pil(f) for f in raw_frames]
    if tuning.get("drop_first_frame", False) and len(frames) > 1:
        frames = frames[1:]

    out_path = project_root / str(item["output_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_to_video(frames, str(out_path), fps=fps)
    return out_path
