"""Adapter for Meta MusicGen & MusicGen-Melody via Hugging Face transformers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from ..common import (
    CancelledError,
    configure_torch_runtime,
    emit_active_status,
    inputs_by_role,
    load_reference_audio,
    opt_int,
    pick_device,
    pick_dtype,
    resolve_audio_prompt_text,
    resolve_standalone_audio_context,
    save_wav,
    target_audio_duration,
)
from ..mlx_runtime import MlxPipelineHandle, should_use_mlx
from . import mlx_audio as _mlx_audio_adapter


def load_pipeline(model_id: str, system: dict[str, Any], tuning: dict[str, Any]) -> Any:
    if should_use_mlx(model_id, system, tuning=tuning, require_mlx_repo=True):
        return _mlx_audio_adapter.load_pipeline(model_id, system, tuning)
    import torch
    from transformers import AutoProcessor, MusicgenForConditionalGeneration

    device = pick_device(torch, system)
    dtype = pick_dtype(torch, system, device)
    if device == "mps" and dtype == torch.bfloat16:
        dtype = torch.float32
    configure_torch_runtime(torch, system, device)

    processor = AutoProcessor.from_pretrained(model_id)
    if "melody" in model_id.lower():
        from transformers import MusicgenMelodyForConditionalGeneration

        model = MusicgenMelodyForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype)
    else:
        model = MusicgenForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype)
    emit_active_status(f"Moving MusicGen to {device}...")
    model.to(device)
    return {"processor": processor, "model": model, "device": device, "model_id": model_id}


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

    if is_cancelled():
        raise CancelledError("cancelled before MusicGen generation")

    processor = pipe["processor"]
    model = pipe["model"]
    device = pipe["device"]
    tuning = audio_cfg.get("tuning") or {}

    prompt = resolve_audio_prompt_text(item, audio_cfg, project_root=project_root)
    duration_s = min(30.0, target_audio_duration(audio_cfg, video_meta))
    guidance = float(3.0 if tuning.get("guidance_scale") is None else tuning["guidance_scale"])
    temperature = float(1.0 if tuning.get("temperature") is None else tuning["temperature"])
    top_k = int(250 if tuning.get("top_k") is None else tuning["top_k"])
    seed = opt_int(tuning, "seed", 42)

    from ..common import seed_all_devices

    seed_all_devices(torch, seed)

    # Infer codec token count directly from rendered video duration.
    frame_rate = float(getattr(getattr(model.config, "audio_encoder", None), "frame_rate", 50.0) or 50.0)
    max_new_tokens = max(16, min(1503, int(round(duration_s * frame_rate))))
    sample_rate = int(
        getattr(getattr(model.config, "audio_encoder", None), "sampling_rate", 32000) or 32000
    )

    on_progress(1, 2, f"Audio (MusicGen) generating ~{duration_s:.1f}s ({max_new_tokens} tokens)...")

    proc_kwargs: dict[str, Any] = {"text": [prompt], "padding": True, "return_tensors": "pt"}
    if "melody" in str(audio_cfg.get("model_id", "")).lower():
        ref_paths = inputs_by_role(project_root, audio_resolved_inputs, "audio_reference")
        if not ref_paths:
            ref_paths = inputs_by_role(project_root, audio_resolved_inputs, "reference")
        if ref_paths and ref_paths[0].is_file():
            try:
                ref_arr, ref_sr = load_reference_audio(ref_paths[0], sample_rate)
                mono = ref_arr.mean(axis=0) if ref_arr.ndim == 2 else ref_arr
                proc_kwargs["audio"] = mono
                proc_kwargs["sampling_rate"] = ref_sr
            except Exception as exc:
                import sys

                sys.stderr.write(f"[ligma-worker] MusicGen reference audio ignored: {exc}\n")

    inputs = processor(**proc_kwargs)
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}

    with torch.inference_mode():
        audio_values = model.generate(
            **inputs,
            do_sample=True,
            guidance_scale=guidance,
            temperature=temperature,
            top_k=top_k,
            max_new_tokens=max_new_tokens,
        )

    if is_cancelled():
        raise CancelledError("cancelled after MusicGen generation")

    on_progress(2, 2, "Audio (MusicGen) encoding WAV...")
    return save_wav(out_wav_path, audio_values[0], sample_rate)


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
