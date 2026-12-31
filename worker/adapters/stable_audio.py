"""Adapter for Stability AI Stable Audio Open (`stabilityai/stable-audio-open-1.0` & `-small`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from ..common import (
    CancelledError,
    apply_offload,
    configure_torch_runtime,
    inputs_by_role,
    load_reference_audio,
    opt_int,
    pick_device,
    pick_dtype,
    resolve_audio_negative_prompt,
    resolve_audio_prompt_text,
    resolve_standalone_audio_context,
    save_wav,
    staged_from_pretrained,
    target_audio_duration,
)
from ..mlx_runtime import MlxPipelineHandle, should_use_mlx
from . import mlx_audio as _mlx_audio_adapter


def load_pipeline(model_id: str, system: dict[str, Any], tuning: dict[str, Any]) -> Any:
    if should_use_mlx(model_id, system, tuning=tuning, require_mlx_repo=True):
        return _mlx_audio_adapter.load_pipeline(model_id, system, tuning)
    import torch
    from diffusers import StableAudioPipeline

    device = pick_device(torch, system)
    dtype = pick_dtype(torch, system, device)
    configure_torch_runtime(torch, system, device)

    pipe = staged_from_pretrained(
        StableAudioPipeline,
        model_id,
        device=device,
        dtype=dtype,
        system=system,
        torch_dtype=dtype,
    )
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
    if isinstance(pipe, MlxPipelineHandle):
        return _mlx_audio_adapter.run_audio(
            pipe,
            project_root,
            item,
            audio_cfg,
            video_path,
            video_meta,
            audio_resolved_inputs,
            system,
            is_cancelled,
            on_progress,
            out_wav_path,
        )
    import torch

    tuning = audio_cfg.get("tuning") or {}
    model_id = str(audio_cfg.get("model_id", ""))
    is_small = "small" in model_id.lower()

    prompt = resolve_audio_prompt_text(item, audio_cfg, project_root=project_root)
    neg = resolve_audio_negative_prompt(audio_cfg)
    max_dur = 11.0 if is_small else 47.0
    duration_s = min(max_dur, target_audio_duration(audio_cfg, video_meta))

    default_steps = 8 if is_small else 100
    steps = max(1, int(tuning.get("steps") or default_steps))
    guidance = float(7.0 if tuning.get("guidance_scale") is None else tuning["guidance_scale"])
    seed = opt_int(tuning, "seed", 42)

    def step_cb(_pipe: Any, step_idx: int, _timestep: Any, cb_kwargs: dict[str, Any]) -> dict[str, Any]:
        if is_cancelled():
            raise CancelledError("cancelled during Stable Audio denoising")
        on_progress(step_idx + 1, steps, f"Audio (Stable Audio) step {step_idx + 1}/{steps}")
        return cb_kwargs

    def legacy_cb(step_idx: int, _timestep: Any, _latents: Any) -> None:
        if is_cancelled():
            raise CancelledError("cancelled during Stable Audio denoising")
        on_progress(step_idx + 1, steps, f"Audio (Stable Audio) step {step_idx + 1}/{steps}")

    import inspect

    gen = torch.Generator("cpu").manual_seed(seed)
    call_kwargs: dict[str, Any] = {
        "prompt": prompt,
        "num_inference_steps": steps,
        "guidance_scale": guidance,
        "audio_end_in_s": float(duration_s),
        "num_waveforms_per_prompt": 1,
        "generator": gen,
    }
    try:
        sig_params = inspect.signature(pipe.__call__).parameters
    except (TypeError, ValueError):
        sig_params = {}
    if "callback_on_step_end" in sig_params:
        call_kwargs["callback_on_step_end"] = step_cb
    elif "callback" in sig_params:
        call_kwargs["callback"] = legacy_cb
        if "callback_steps" in sig_params:
            call_kwargs["callback_steps"] = 1
    if neg:
        call_kwargs["negative_prompt"] = neg

    # Optional Audio-to-Audio conditioning from first audio reference input.
    ref_paths = inputs_by_role(project_root, audio_resolved_inputs, "audio_reference")
    if not ref_paths:
        ref_paths = inputs_by_role(project_root, audio_resolved_inputs, "reference")
    if ref_paths and ref_paths[0].is_file() and (
        "initial_audio_waveforms" in sig_params or not sig_params
    ):
        sr_target = int(getattr(getattr(pipe, "vae", None), "sampling_rate", 44100))
        try:
            ref_arr, ref_sr = load_reference_audio(ref_paths[0], sr_target)
            call_kwargs["initial_audio_waveforms"] = torch.from_numpy(ref_arr).unsqueeze(0)
            if "initial_audio_sampling_rate" in sig_params or not sig_params:
                call_kwargs["initial_audio_sampling_rate"] = ref_sr
        except Exception as exc:
            import sys

            sys.stderr.write(f"[ligma-worker] StableAudio reference audio ignored: {exc}\n")

    with torch.inference_mode():
        result = pipe(**call_kwargs)
    audio_out = result.audios[0]
    sample_rate = int(getattr(getattr(pipe, "vae", None), "sampling_rate", 44100))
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
    audio_cfg, video_path, video_meta = resolve_standalone_audio_context(
        project_root, item, resolved_inputs
    )
    return run_audio(
        pipe=pipe,
        project_root=project_root,
        item=item,
        audio_cfg=audio_cfg,
        video_path=video_path,
        video_meta=video_meta,
        audio_resolved_inputs=resolved_inputs,
        system=system,
        is_cancelled=is_cancelled,
        on_progress=on_progress,
        out_wav_path=out_path,
    )
