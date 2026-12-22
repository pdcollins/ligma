"""Adapter for Wan 2.2 TI2V-5B / I2V-A14B (T2V, I2V, and FLF2V bridges)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from ..common import (
    CancelledError,
    apply_vae_memory_opts,
    configure_torch_runtime,
    export_to_video_atomic,
    inputs_by_role,
    is_cuda_device,
    load_image_or_video_frame,
    maybe_load_lora,
    opt_float,
    opt_int,
    pick_device,
    pick_dtype,
    resolve_prompt_text,
    to_uint8_pil,
)


def _is_i2v_only_repo(model_id: str) -> bool:
    lower = model_id.lower()
    return "i2v" in lower and "ti2v" not in lower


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
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanPipeline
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
    pipe_cls = WanImageToVideoPipeline if _is_i2v_only_repo(model_id) else WanPipeline
    pipe = pipe_cls.from_pretrained(
        model_id,
        text_encoder=text_encoder,
        vae=vae,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )

    scheduler_name = str(tuning.get("scheduler") or "unipc").lower()
    if scheduler_name == "unipc":
        flow_shift = opt_float(tuning, "flow_shift", 3.5)
        pipe.scheduler = UniPCMultistepScheduler.from_config(
            pipe.scheduler.config, flow_shift=flow_shift
        )
    elif scheduler_name == "euler":
        from diffusers import FlowMatchEulerDiscreteScheduler

        pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config)
    elif scheduler_name == "euler_a":
        from diffusers import EulerAncestralDiscreteScheduler

        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    elif scheduler_name == "dpmpp_2m":
        from diffusers import DPMSolverMultistepScheduler

        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

    maybe_load_lora(pipe, tuning, system)

    offload_mode = str(system.get("offload_mode", "group_leaf")).lower()
    if is_cuda_device(device) and offload_mode in ("group_leaf", "sequential_cpu"):
        offload_kwargs = dict(
            onload_device=torch.device(device),
            offload_device=torch.device("cpu"),
            offload_type="leaf_level",
            non_blocking=bool(system.get("group_offload_non_blocking", True)),
            use_stream=bool(system.get("group_offload_use_stream", False)),
        )
        pipe.transformer.enable_group_offload(**offload_kwargs)
        if getattr(pipe, "transformer_2", None) is not None:
            pipe.transformer_2.enable_group_offload(**offload_kwargs)
        apply_group_offloading(pipe.text_encoder, **offload_kwargs)
        pipe.vae.to(device)
    elif is_cuda_device(device) and offload_mode == "model_cpu":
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
    from diffusers import WanImageToVideoPipeline, WanPipeline
    from diffusers.utils import export_to_video

    tuning = item.get("tuning", {})
    prompt = resolve_prompt_text(project_root, item)
    negative_prompt = str(item.get("negative_prompt", "")).strip()

    width = opt_int(tuning, "width", 704)
    height = opt_int(tuning, "height", 1280)
    num_frames = opt_int(tuning, "num_frames", 121)
    steps = opt_int(tuning, "steps", 30)
    fps = opt_int(tuning, "fps", 24)
    seed = opt_int(tuning, "seed", 42)
    guidance = opt_float(tuning, "guidance_scale", 3.5)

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

    active_pipe = pipe
    if first_paths or last_paths:
        if not isinstance(pipe, WanImageToVideoPipeline):
            active_pipe = WanImageToVideoPipeline.from_pipe(pipe)
        if first_paths:
            call_kwargs["image"] = load_image_or_video_frame(
                first_paths[0], size=(width, height), which="last"
            )
        if last_paths:
            call_kwargs["last_image"] = load_image_or_video_frame(
                last_paths[0], size=(width, height), which="first"
            )
    else:
        if isinstance(pipe, WanImageToVideoPipeline):
            if _is_i2v_only_repo(str(item.get("model_id", ""))):
                raise ValueError(
                    "This Wan I2V checkpoint requires a First Frame or Reference image input."
                )
            active_pipe = WanPipeline.from_pipe(pipe)

    def step_cb(_pipe: Any, step_idx: int, _timestep: Any, cb_kwargs: dict[str, Any]) -> dict[str, Any]:
        if is_cancelled():
            raise CancelledError("cancelled during Wan 2.2 denoising")
        on_progress(step_idx + 1, steps, f"Wan 2.2 step {step_idx + 1}/{steps}")
        return cb_kwargs

    call_kwargs["callback_on_step_end"] = step_cb
    call_kwargs["callback_on_step_end_tensor_inputs"] = ["latents"]

    with torch.inference_mode():
        raw_frames = active_pipe(**call_kwargs).frames[0]

    frames = [to_uint8_pil(f) for f in raw_frames]
    if tuning.get("drop_first_frame", False) and len(frames) > 1:
        frames = frames[1:]

    out_path = project_root / str(item["output_path"])
    export_to_video_atomic(frames, out_path, fps=fps)
    return out_path
