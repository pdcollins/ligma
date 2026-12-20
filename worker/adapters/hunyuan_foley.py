"""Adapter for Tencent HunyuanVideo-Foley (`tencent/HunyuanVideo-Foley`) 48 kHz V2A Foley."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from ..common import (
    CancelledError,
    configure_torch_runtime,
    pick_device,
    pick_dtype,
    resolve_audio_negative_prompt,
    resolve_audio_prompt_text,
    resolve_standalone_audio_context,
    save_wav,
    target_audio_duration,
)


def load_pipeline(model_id: str, system: dict[str, Any], tuning: dict[str, Any]) -> Any:
    import torch

    try:
        from hunyuanvideo_foley.utils.model_utils import load_model
    except ImportError as exc:
        raise RuntimeError(
            "HunyuanVideo-Foley requires the `hunyuanvideo_foley` Python package from "
            "`https://github.com/Tencent-Hunyuan/HunyuanVideo-Foley` installed in .venv."
        ) from exc

    device = pick_device(torch, system)
    dtype = pick_dtype(torch, system, device)
    configure_torch_runtime(torch, system, device)

    from huggingface_hub import snapshot_download

    local_dir = snapshot_download(model_id)
    model_dict, cfg = load_model(local_dir, device=device)
    return {"model_dict": model_dict, "cfg": cfg, "device": device, "dtype": dtype}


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
    from hunyuanvideo_foley.utils.feature_utils import feature_process
    from hunyuanvideo_foley.utils.model_utils import denoise_process

    if is_cancelled():
        raise CancelledError("cancelled before HunyuanVideo-Foley generation")
    if video_path is None or not video_path.is_file():
        raise ValueError("HunyuanVideo-Foley requires a rendered video file as visual conditioning")

    tuning = audio_cfg.get("tuning") or {}
    model_dict = pipe["model_dict"]
    cfg = pipe["cfg"]

    prompt = resolve_audio_prompt_text(item, audio_cfg)
    neg = resolve_audio_negative_prompt(audio_cfg)
    steps = max(1, int(tuning.get("steps") or 30))
    guidance = float(4.5 if tuning.get("guidance_scale") is None else tuning["guidance_scale"])
    seed = int(tuning.get("seed", 42))
    _ = target_audio_duration(audio_cfg, video_meta)

    torch.manual_seed(seed)
    on_progress(1, 3, "Audio (HunyuanVideo-Foley) extracting SigLIP-2 & text features...")
    visual_feats, text_feats, audio_len_in_s = feature_process(
        str(video_path), prompt, model_dict, cfg
    )

    if is_cancelled():
        raise CancelledError("cancelled during HunyuanVideo-Foley feature extraction")

    on_progress(2, 3, f"Audio (HunyuanVideo-Foley) denoising ({steps} steps)...")
    with torch.inference_mode():
        audio_out, sample_rate = denoise_process(
            visual_feats,
            text_feats,
            audio_len_in_s,
            model_dict,
            cfg,
            guidance_scale=guidance,
            num_inference_steps=steps,
            negative_prompt=neg or None,
        )

    if is_cancelled():
        raise CancelledError("cancelled after HunyuanVideo-Foley generation")

    on_progress(3, 3, "Audio (HunyuanVideo-Foley) encoding 48 kHz WAV...")
    return save_wav(out_wav_path, audio_out, int(sample_rate or 48000))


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
