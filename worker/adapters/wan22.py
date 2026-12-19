"""Adapter for Wan 2.2 TI2V-5B / I2V-A14B (T2V, I2V, and FLF2V bridges)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from ..common import (
    CancelledError,
    apply_vae_memory_opts,
    configure_torch_runtime,
    inputs_by_role,
    pick_device,
    pick_dtype,
    resolve_prompt_text,
    to_uint8_pil,
)


def load_pipeline(model_id: str, system: dict[str, Any], tuning: dict[str, Any]) -> Any:
    try:
        import ftfy as _ftfy  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Wan 2.2 requires the 'ftfy' Python package for prompt preprocessing, "
            "but it is not installed in the active Python environment. "
            "Install it via Settings -> Runtime Dependencies -> Install Required Dependencies "
            "(or run `.venv/bin/pip install ftfy`)."
        ) from exc

    import torch
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
    from diffusers.hooks import apply_group_offloading
    from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
    from transformers import UMT5EncoderModel

    device = pick_device(torch, system)
    dtype = pick_dtype(torch, system, device)
    configure_torch_runtime(torch, system, device)

    text_encoder = UMT5EncoderModel.from_pretrained(
        model_id, subfolder="text_encoder", torch_dtype=dtype, low_cpu_mem_usage=True
    )
    vae = AutoencoderKLWan.from_pretrained(
        model_id, subfolder="vae", torch_dtype=torch.float32, low_cpu_mem_usage=True
    )
    pipe = WanImageToVideoPipeline.from_pretrained(
        model_id,
        text_encoder=text_encoder,
        vae=vae,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )

    scheduler_name = str(tuning.get("scheduler") or "unipc").lower()
    if scheduler_name == "unipc":
        flow_shift = float(tuning.get("flow_shift", 3.5))
        pipe.scheduler = UniPCMultistepScheduler.from_config(
            pipe.scheduler.config, flow_shift=flow_shift
        )

    offload_mode = str(system.get("offload_mode", "group_leaf")).lower()
    if device == "cuda" and offload_mode in ("group_leaf", "sequential_cpu"):
        offload_kwargs = dict(
            onload_device=torch.device("cuda"),
            offload_device=torch.device("cpu"),
            offload_type="leaf_level",
            use_stream=bool(system.get("group_offload_use_stream", False)),
        )
        pipe.transformer.enable_group_offload(**offload_kwargs)
        apply_group_offloading(pipe.text_encoder, **offload_kwargs)
        pipe.vae.to("cuda")
    elif device == "cuda" and offload_mode == "model_cpu":
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)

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
    from diffusers.utils import export_to_video
    from PIL import Image

    tuning = item.get("tuning", {})
    prompt = resolve_prompt_text(project_root, item)
    negative_prompt = str(item.get("negative_prompt", "")).strip()

    width = int(tuning.get("width", 704))
    height = int(tuning.get("height", 1280))
    num_frames = int(tuning.get("num_frames", 121))
    steps = int(tuning.get("steps", 30))
    fps = int(tuning.get("fps", 24))
    seed = int(tuning.get("seed", 42))
    guidance = float(tuning.get("guidance_scale", 3.5))

    first_paths = inputs_by_role(project_root, resolved_inputs, "first_frame")
    if not first_paths:
        first_paths = inputs_by_role(project_root, resolved_inputs, "reference")
    last_paths = inputs_by_role(project_root, resolved_inputs, "last_frame")

    call_kwargs: dict[str, Any] = {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "height": height,
        "width": width,
        "num_frames": num_frames,
        "guidance_scale": guidance,
        "num_inference_steps": steps,
        "generator": torch.Generator("cpu").manual_seed(seed),
    }

    if tuning.get("guidance_scale_2") is not None:
        call_kwargs["guidance_scale_2"] = float(tuning["guidance_scale_2"])

    if first_paths:
        with Image.open(first_paths[0]) as im:
            call_kwargs["image"] = im.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    if last_paths:
        with Image.open(last_paths[0]) as im:
            call_kwargs["last_image"] = im.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)

    def step_cb(_pipe: Any, step_idx: int, _timestep: Any, cb_kwargs: dict[str, Any]) -> dict[str, Any]:
        if is_cancelled():
            raise CancelledError("cancelled during Wan 2.2 denoising")
        on_progress(step_idx + 1, steps, f"Wan 2.2 step {step_idx + 1}/{steps}")
        return cb_kwargs

    call_kwargs["callback_on_step_end"] = step_cb
    call_kwargs["callback_on_step_end_tensor_inputs"] = ["latents"]

    with torch.inference_mode():
        raw_frames = pipe(**call_kwargs).frames[0]

    frames = [to_uint8_pil(f) for f in raw_frames]
    if tuning.get("drop_first_frame", False) and len(frames) > 1:
        frames = frames[1:]

    out_path = project_root / str(item["output_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_to_video(frames, str(out_path), fps=fps)
    return out_path
