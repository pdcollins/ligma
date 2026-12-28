"""Adapter for Suno Bark (`suno/bark` & `suno/bark-small`) via Hugging Face transformers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from ..common import (
    CancelledError,
    configure_torch_runtime,
    emit_active_status,
    opt_int,
    pick_device,
    pick_dtype,
    resolve_audio_prompt_text,
    resolve_standalone_audio_context,
    save_wav,
    target_audio_duration,
)


def load_pipeline(model_id: str, system: dict[str, Any], tuning: dict[str, Any]) -> Any:
    import torch
    from transformers import AutoProcessor, BarkModel

    device = pick_device(torch, system)
    dtype = pick_dtype(torch, system, device)
    if device == "mps" and dtype == torch.bfloat16:
        dtype = torch.float32
    configure_torch_runtime(torch, system, device)

    processor = AutoProcessor.from_pretrained(model_id)
    model = BarkModel.from_pretrained(model_id, torch_dtype=dtype)
    emit_active_status(f"Moving Bark to {device}...")
    model.to(device)
    return {"processor": processor, "model": model, "device": device}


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
    import numpy as np
    import torch

    if is_cancelled():
        raise CancelledError("cancelled before Bark generation")

    processor = pipe["processor"]
    model = pipe["model"]
    device = pipe["device"]
    tuning = audio_cfg.get("tuning") or {}

    prompt = resolve_audio_prompt_text(item, audio_cfg, project_root=project_root)
    voice_preset = str(tuning.get("voice_preset") or "").strip() or None
    temperature = float(0.7 if tuning.get("temperature") is None else tuning["temperature"])
    seed = opt_int(tuning, "seed", 42)
    duration_s = target_audio_duration(audio_cfg, video_meta)

    from ..common import seed_all_devices

    seed_all_devices(torch, seed)

    on_progress(1, 2, "Audio (Bark) synthesizing speech/vocal track...")
    inputs = processor(prompt, voice_preset=voice_preset, return_tensors="pt")
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}

    with torch.inference_mode():
        audio_array = model.generate(
            **inputs,
            do_sample=True,
            semantic_temperature=temperature,
            coarse_temperature=temperature,
            fine_temperature=max(0.2, min(1.0, temperature)),
        )

    if is_cancelled():
        raise CancelledError("cancelled after Bark generation")

    sample_rate = int(getattr(getattr(model, "generation_config", None), "sample_rate", 24000) or 24000)
    wav = audio_array.detach().float().cpu().numpy().squeeze()

    # Align audio length to target video duration (pad trailing silence or fade-trim if longer).
    target_samples = max(1, int(round(duration_s * sample_rate)))
    if wav.shape[-1] < target_samples:
        pad = np.zeros(target_samples - wav.shape[-1], dtype=np.float32)
        wav = np.concatenate([wav, pad], axis=-1)
    elif wav.shape[-1] > target_samples:
        wav = wav[:target_samples].copy()
        fade = min(int(0.05 * sample_rate), wav.shape[-1])
        if fade > 1:
            wav[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

    on_progress(2, 2, "Audio (Bark) encoding WAV...")
    return save_wav(out_wav_path, wav, sample_rate)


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
