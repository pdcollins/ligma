"""Adapter for AudioLDM 2, AudioLDM, and MusicLDM via Hugging Face diffusers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from ..common import (
    CancelledError,
    apply_offload,
    configure_torch_runtime,
    pick_device,
    pick_dtype,
    resolve_audio_negative_prompt,
    resolve_audio_prompt_text,
    save_wav,
    target_audio_duration,
)


def _select_pipeline_class(model_id: str) -> Any:
    lower = model_id.lower()
    if "musicldm" in lower:
        from diffusers import MusicLDMPipeline

        return MusicLDMPipeline
    if "audioldm2" in lower:
        from diffusers import AudioLDM2Pipeline

        return AudioLDM2Pipeline
    from diffusers import AudioLDMPipeline

    return AudioLDMPipeline


def load_pipeline(model_id: str, system: dict[str, Any], tuning: dict[str, Any]) -> Any:
    import torch

    device = pick_device(torch, system)
    dtype = pick_dtype(torch, system, device)
    # AudioLDM2/AudioLDM HiFi-GAN & GPT-2 components are most stable in float16 on GPU / float32 on CPU.
    if device != "cpu" and dtype == torch.bfloat16:
        dtype = torch.float16
    configure_torch_runtime(torch, system, device)

    cls = _select_pipeline_class(model_id)
    pipe = cls.from_pretrained(model_id, torch_dtype=dtype)
    apply_offload(pipe, torch, system, device)
    return pipe


def run_audio(
    pipe: Any,
    project_root: Path,
    item: dict[str, Any],
    audio_cfg: dict[str, Any],
    video_path: Path | None,
    video_meta: dict[str, Any],
    audio_resolved_inputs: list[dict[str, Any]],
    system: dict[str, Any],
    is_cancelled: Callable[[], bool],
    on_progress: Callable[[int, int, str], None],
    out_wav_path: Path,
) -> Path:
    import torch

    tuning = audio_cfg.get("tuning") or {}
    model_id = str(audio_cfg.get("model_id", ""))
    is_musicldm = "musicldm" in model_id.lower()

    prompt = resolve_audio_prompt_text(item, audio_cfg)
    neg = resolve_audio_negative_prompt(audio_cfg)
    duration_s = min(30.0, target_audio_duration(audio_cfg, video_meta))
    steps = max(1, int(tuning.get("steps") or 100))
    default_guidance = 2.0 if is_musicldm else 3.5
    guidance = float(default_guidance if tuning.get("guidance_scale") is None else tuning["guidance_scale"])
    seed = int(tuning.get("seed", 42))

    def step_cb(_pipe: Any, step_idx: int, _timestep: Any, cb_kwargs: dict[str, Any]) -> dict[str, Any]:
        if is_cancelled():
            raise CancelledError("cancelled during AudioLDM denoising")
        on_progress(step_idx + 1, steps, f"Audio (AudioLDM) step {step_idx + 1}/{steps}")
        return cb_kwargs

    gen = torch.Generator("cpu").manual_seed(seed)
    call_kwargs: dict[str, Any] = {
        "prompt": prompt,
        "num_inference_steps": steps,
        "guidance_scale": guidance,
        "audio_length_in_s": float(duration_s),
        "generator": gen,
        "callback_on_step_end": step_cb,
    }
    if neg:
        call_kwargs["negative_prompt"] = neg

    with torch.inference_mode():
        try:
            result = pipe(**call_kwargs)
        except TypeError:
            call_kwargs.pop("callback_on_step_end", None)
            result = pipe(**call_kwargs)

    audio_out = result.audios[0]
    sample_rate = int(
        getattr(getattr(pipe, "vocoder", None), "config", None)
        and getattr(pipe.vocoder.config, "sampling_rate", 16000)
        or 16000
    )
    return save_wav(out_wav_path, audio_out, sample_rate)


def run_item(
    pipe: Any,
    project_root: Path,
    item: dict[str, Any],
    resolved_inputs: list[dict[str, Any]],
    system: dict[str, Any],
    is_cancelled: Callable[[], bool],
    on_progress: Callable[[int, int, str], None],
) -> Path:
    out_path = project_root / str(item["output_path"])
    audio_cfg = item.get("audio") or item
    return run_audio(
        pipe=pipe,
        project_root=project_root,
        item=item,
        audio_cfg=audio_cfg,
        video_path=None,
        video_meta={"duration_s": 5.0, "fps": 24.0},
        audio_resolved_inputs=resolved_inputs,
        system=system,
        is_cancelled=is_cancelled,
        on_progress=on_progress,
        out_wav_path=out_path,
    )
