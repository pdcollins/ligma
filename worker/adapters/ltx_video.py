"""Adapter for Lightricks LTX-2 / LTX-2.3 / LTX-2.5 (audio-video) and LTX-Video (2B)."""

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
    resolve_audio_negative_prompt,
    resolve_audio_prompt_text,
    resolve_prompt_text,
    save_wav,
    target_audio_duration,
    to_uint8_pil,
)


def _is_ltx2(model_id: str) -> bool:
    lower = model_id.lower()
    return "ltx-2" in lower or "ltx2" in lower


def load_pipeline(model_id: str, system: dict[str, Any], tuning: dict[str, Any]) -> Any:
    import torch
    from diffusers import DiffusionPipeline

    device = pick_device(torch, system)
    dtype = pick_dtype(torch, system, device)
    configure_torch_runtime(torch, system, device)

    if _is_ltx2(model_id):
        try:
            from diffusers import LTX2Pipeline

            pipe = LTX2Pipeline.from_pretrained(model_id, torch_dtype=dtype)
        except Exception:
            pipe = DiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)
    else:
        try:
            from diffusers import LTXPipeline

            pipe = LTXPipeline.from_pretrained(model_id, torch_dtype=dtype)
        except Exception:
            pipe = DiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)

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
    model_id = str(item.get("model_id", ""))
    is_ltx2 = _is_ltx2(model_id)

    prompt = resolve_prompt_text(project_root, item)
    neg = str(item.get("negative_prompt", "")).strip() or (
        "blurry, distorted, low quality, worst quality, deformed, shaky"
    )

    width = int(tuning.get("width", 768))
    height = int(tuning.get("height", 512))
    num_frames = int(tuning.get("num_frames", 121))
    steps = int(tuning.get("steps", 30))
    fps = int(tuning.get("fps", 24))
    seed = int(tuning.get("seed", 42))
    guidance = float(3.0 if tuning.get("guidance_scale") is None else tuning["guidance_scale"])

    first_paths = inputs_by_role(project_root, resolved_inputs, "first_frame")
    if not first_paths:
        first_paths = inputs_by_role(project_root, resolved_inputs, "reference")

    def step_cb(_pipe: Any, step_idx: int, _timestep: Any, cb_kwargs: dict[str, Any]) -> dict[str, Any]:
        if is_cancelled():
            raise CancelledError("cancelled during LTX video denoising")
        on_progress(step_idx + 1, steps, f"LTX step {step_idx + 1}/{steps}")
        return cb_kwargs

    gen = torch.Generator("cpu").manual_seed(seed)
    call_kwargs: dict[str, Any] = {
        "prompt": prompt,
        "negative_prompt": neg,
        "width": width,
        "height": height,
        "num_frames": num_frames,
        "num_inference_steps": steps,
        "guidance_scale": guidance,
        "generator": gen,
        "callback_on_step_end": step_cb,
        "callback_on_step_end_tensor_inputs": ["latents"],
    }

    active_pipe = pipe
    if first_paths:
        with Image.open(first_paths[0]) as im:
            call_kwargs["image"] = im.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
        if is_ltx2:
            from diffusers import LTX2ImageToVideoPipeline

            if not isinstance(pipe, LTX2ImageToVideoPipeline):
                active_pipe = LTX2ImageToVideoPipeline.from_pipe(pipe)
        else:
            from diffusers import LTXImageToVideoPipeline

            if not isinstance(pipe, LTXImageToVideoPipeline):
                active_pipe = LTXImageToVideoPipeline.from_pipe(pipe)

    out_path = project_root / str(item["output_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if is_ltx2:
        call_kwargs["frame_rate"] = float(fps)
        call_kwargs["output_type"] = "np"
        call_kwargs["return_dict"] = False
        with torch.inference_mode():
            out = active_pipe(**call_kwargs)
        if isinstance(out, tuple) and len(out) >= 2:
            video_arr, audio_arr = out[0], out[1]
        else:
            video_arr, audio_arr = out[0], None

        drop_first = bool(tuning.get("drop_first_frame", False))
        if audio_arr is not None and not drop_first:
            try:
                from diffusers.pipelines.ltx2.export_utils import encode_video

                sample_rate = getattr(
                    getattr(active_pipe, "vocoder", None), "config", None
                )
                sr = int(getattr(sample_rate, "output_sampling_rate", 24000))
                audio_tensor = (
                    audio_arr[0].float().cpu()
                    if hasattr(audio_arr[0], "float")
                    else audio_arr[0]
                )
                encode_video(
                    video_arr[0],
                    fps=float(fps),
                    audio=audio_tensor,
                    audio_sample_rate=sr,
                    output_path=str(out_path),
                )
                return out_path
            except Exception:
                pass

        frames = [to_uint8_pil(f) for f in video_arr[0]]
        if drop_first and len(frames) > 1:
            frames = frames[1:]
        export_to_video(frames, str(out_path), fps=fps)
        return out_path

    with torch.inference_mode():
        raw_frames = active_pipe(**call_kwargs).frames[0]

    frames = [to_uint8_pil(f) for f in raw_frames]
    if tuning.get("drop_first_frame", False) and len(frames) > 1:
        frames = frames[1:]
    export_to_video(frames, str(out_path), fps=fps)
    return out_path


def _extract_first_video_frame(video_path: Path, width: int, height: int) -> Any:
    """Extracts frame 0 of `video_path` as an RGB PIL image for LTX-2 I2V audio conditioning."""
    from PIL import Image

    try:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        ok, frame = cap.read()
        cap.release()
        if ok and frame is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return Image.fromarray(rgb).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    except Exception:
        pass
    try:
        import imageio.v3 as iio

        frame = iio.imread(str(video_path), index=0)
        return Image.fromarray(frame).convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    except Exception:
        return None


def run_audio(
    pipe: Any,
    project_root: Path,
    item: dict[str, Any],
    audio_cfg: dict[str, Any],
    video_path: Path,
    video_meta: dict[str, Any],
    audio_resolved_inputs: list[dict[str, Any]],
    system: dict[str, Any],
    is_cancelled: Callable[[], bool],
    on_progress: Callable[[int, int, str], None],
    out_wav_path: Path,
) -> Path:
    """Synthesizes a 24 kHz stereo soundtrack using LTX-2.x conditioned on the rendered video's first frame."""
    import numpy as np
    import torch

    model_id = str(audio_cfg.get("model_id") or "")
    if not _is_ltx2(model_id):
        raise RuntimeError(
            f"Model `{model_id}` is LTX-Video 2B (video-only). Select an LTX-2.x checkpoint (e.g. Lightricks/LTX-2.5-Diffusers) for audio generation."
        )

    audio_tuning = dict(audio_cfg.get("tuning") or {})
    prompt = resolve_audio_prompt_text(project_root, audio_cfg) or resolve_prompt_text(project_root, item)
    neg = resolve_audio_negative_prompt(audio_cfg) or "distortion, noise, harsh, low quality"

    fps = 24
    duration_s = target_audio_duration(video_meta, max_seconds=12.0)
    raw_frames = max(25, int(round(duration_s * fps)))
    num_frames = ((raw_frames - 1 + 4) // 8) * 8 + 1
    width, height = 512, 320
    steps = int(audio_tuning.get("steps") or 30)
    seed = int(audio_tuning.get("seed") or 42)
    guidance = float(3.0 if audio_tuning.get("guidance_scale") is None else audio_tuning["guidance_scale"])

    def step_cb(_pipe: Any, step_idx: int, _timestep: Any, cb_kwargs: dict[str, Any]) -> dict[str, Any]:
        if is_cancelled():
            raise CancelledError("cancelled during LTX-2 audio synthesis")
        on_progress(step_idx + 1, steps, f"LTX-2 audio step {step_idx + 1}/{steps}")
        return cb_kwargs

    gen = torch.Generator("cpu").manual_seed(seed)
    call_kwargs: dict[str, Any] = {
        "prompt": prompt,
        "negative_prompt": neg,
        "width": width,
        "height": height,
        "num_frames": num_frames,
        "frame_rate": float(fps),
        "num_inference_steps": steps,
        "guidance_scale": guidance,
        "generator": gen,
        "output_type": "np",
        "return_dict": False,
        "callback_on_step_end": step_cb,
        "callback_on_step_end_tensor_inputs": ["latents"],
    }

    active_pipe = pipe
    first_frame = _extract_first_video_frame(video_path, width, height)
    if first_frame is not None:
        from diffusers import LTX2ImageToVideoPipeline

        call_kwargs["image"] = first_frame
        if not isinstance(pipe, LTX2ImageToVideoPipeline):
            active_pipe = LTX2ImageToVideoPipeline.from_pipe(pipe)

    with torch.inference_mode():
        out = active_pipe(**call_kwargs)

    audio_arr = out[1] if isinstance(out, tuple) and len(out) >= 2 else None
    if audio_arr is None:
        raise RuntimeError("LTX-2 pipeline did not produce an audio waveform")

    sample_rate_cfg = getattr(getattr(active_pipe, "vocoder", None), "config", None)
    sr = int(getattr(sample_rate_cfg, "output_sampling_rate", 24000))
    arr = audio_arr[0].detach().float().cpu().numpy() if hasattr(audio_arr[0], "detach") else np.asarray(audio_arr[0], dtype=np.float32)
    if arr.ndim == 2 and arr.shape[0] <= 2 and arr.shape[1] > arr.shape[0]:
        arr = arr.T
    max_samples = max(1, int(round(duration_s * sr)))
    if arr.shape[0] > max_samples:
        arr = arr[:max_samples]
    return save_wav(out_wav_path, arr, sr)
