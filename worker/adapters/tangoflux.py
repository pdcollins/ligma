"""Adapter for DeCLaRe Lab / NVIDIA TangoFlux (`declare-lab/TangoFlux`) rectified-flow audio."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from ..common import (
    CancelledError,
    configure_torch_runtime,
    opt_int,
    pick_device,
    resolve_audio_prompt_text,
    resolve_standalone_audio_context,
    save_wav,
    target_audio_duration,
)


def load_pipeline(model_id: str, system: dict[str, Any], tuning: dict[str, Any]) -> Any:
    import torch

    try:
        from tangoflux import TangoFluxInference
    except ImportError as exc:
        if exc.name == "tangoflux":
            raise RuntimeError(
                "TangoFlux requires the `tangoflux` Python package. "
                "Open Settings -> Runtime Dependencies and click Install / Update Dependencies."
            ) from exc
        raise RuntimeError(
            f"TangoFlux is missing a runtime dependency ({exc}). "
            "Open Settings -> Runtime Dependencies and click Install / Update Dependencies to install it."
        ) from exc

    device = pick_device(torch, system)
    configure_torch_runtime(torch, system, device)
    model = TangoFluxInference(name=model_id, device=device)
    return {"model": model, "device": device}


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

    if is_cancelled():
        raise CancelledError("cancelled before TangoFlux generation")

    model = pipe["model"]
    tuning = audio_cfg.get("tuning") or {}

    prompt = resolve_audio_prompt_text(item, audio_cfg, project_root=project_root)
    duration_s = min(30.0, target_audio_duration(audio_cfg, video_meta))
    steps = max(1, int(tuning.get("steps") or 25))
    guidance = float(4.5 if tuning.get("guidance_scale") is None else tuning["guidance_scale"])
    seed = opt_int(tuning, "seed", 42)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    on_progress(1, 2, f"Audio (TangoFlux) generating {duration_s:.1f}s ({steps} steps)...")
    with torch.inference_mode():
        audio_out = model.generate(
            prompt,
            steps=steps,
            duration=float(duration_s),
            guidance_scale=guidance,
        )

    if is_cancelled():
        raise CancelledError("cancelled after TangoFlux generation")

    on_progress(2, 2, "Audio (TangoFlux) encoding 44.1 kHz WAV...")
    return save_wav(out_wav_path, audio_out, 44100)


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
