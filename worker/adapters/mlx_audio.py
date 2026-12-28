"""Adapter for Apple Silicon native MLX Audio (`mlx-audio`: Kokoro, Qwen3-TTS, Dia, Chatterbox,
F5-TTS, Stable Audio MLX, MusicGen MLX, MiniMax Music)."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path
from typing import Any, Callable

from ..common import (
    CancelledError,
    inputs_by_role,
    opt_float,
    opt_int,
    resolve_audio_prompt_text,
    resolve_prompt_text,
    run_standalone_audio_item,
    save_wav,
    target_audio_duration,
)
from ..mlx_runtime import (
    MlxPipelineHandle,
    cleanup_mlx,
    configure_mlx_memory,
    require_mlx_core,
    try_import_mlx_core,
)


def _filter_kwargs(fn: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return {k: v for k, v in kwargs.items() if v is not None}
    for p in sig.parameters.values():
        if p.kind == inspect.Parameter.VAR_KEYWORD:
            return {k: v for k, v in kwargs.items() if v is not None}
    allowed = set(sig.parameters.keys())
    return {k: v for k, v in kwargs.items() if k in allowed and v is not None}


def load_pipeline(model_id: str, system: dict[str, Any], tuning: dict[str, Any]) -> MlxPipelineHandle:
    import platform

    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise RuntimeError(
            f"MLX Audio model `{model_id}` requires macOS on Apple Silicon (arm64, `mlx-audio`)."
        )
    try:
        require_mlx_core()
    except ImportError as exc:
        raise RuntimeError(
            f"Apple Silicon MLX runtime unavailable ({exc}). "
            "Verify Metal GPU access or switch Device to MPS/CPU."
        ) from exc
    configure_mlx_memory(system)
    load_model = None
    last_err: Exception | None = None
    for mod_name in ("mlx_audio.tts.utils", "mlx_audio.utils", "mlx_audio"):
        try:
            mod = __import__(mod_name, fromlist=["load_model"])
            cand = getattr(mod, "load_model", None)
            if callable(cand):
                load_model = cand
                break
        except Exception as exc:
            last_err = exc
    if load_model is None:
        raise RuntimeError(
            f"MLX Audio requires the `mlx-audio` Python package ({last_err}). "
            "Open Settings -> Runtime Dependencies and click Install / Update Dependencies "
            "(or run `.venv/bin/pip install -U mlx mlx-audio`)."
        )

    model = load_model(model_id)
    return MlxPipelineHandle(
        backend="mlx_audio",
        family="mlx_audio",
        model_id=model_id,
        model=model,
        system=dict(system),
        tuning=dict(tuning),
    )


def _to_numpy_waveform(audio_obj: Any) -> Any:
    if hasattr(audio_obj, "detach"):
        return audio_obj.detach().float().cpu().numpy().astype("float32", copy=False)
    try:
        import numpy as np

        return np.asarray(audio_obj, dtype=np.float32)
    except ImportError:
        return list(audio_obj)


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
    if is_cancelled():
        raise CancelledError("cancelled before MLX Audio generation")

    handle = pipe if isinstance(pipe, MlxPipelineHandle) else None
    model = handle.model if handle is not None else pipe
    model_id = handle.model_id if handle is not None else str(audio_cfg.get("model_id") or "")
    tuning = audio_cfg.get("tuning") or {}

    prompt = resolve_audio_prompt_text(item, audio_cfg, project_root=project_root)
    if not prompt:
        prompt = resolve_prompt_text(project_root, item)
    if not prompt:
        prompt = "Hello."

    duration_s = target_audio_duration(audio_cfg, video_meta)
    temperature = opt_float(tuning, "temperature", 0.7)
    voice_raw = str(tuning.get("voice_preset") or "").strip()
    if not voice_raw and "kokoro" in model_id.lower():
        voice_raw = "af_heart"
    seed = opt_int(tuning, "seed", 42)

    ref_audio_paths = inputs_by_role(project_root, audio_resolved_inputs, "audio_reference")
    ref_audio = str(ref_audio_paths[0]) if ref_audio_paths and ref_audio_paths[0].is_file() else None

    mx = try_import_mlx_core()
    if mx is not None and hasattr(mx, "random") and hasattr(mx.random, "seed"):
        mx.random.seed(seed)

    on_progress(1, 3, f"MLX Audio ({model_id}) synthesizing...")
    chunks: list[Any] = []
    sample_rate = int(getattr(model, "sample_rate", 24000) or 24000)

    gen_fn = getattr(model, "generate", None)
    if callable(gen_fn):
        audio_tuning = audio_cfg.get("tuning") if isinstance(audio_cfg.get("tuning"), dict) else {}
        steps = opt_int(audio_tuning, "steps", 0) or None
        guidance = (
            None
            if audio_tuning.get("guidance_scale") is None
            else float(audio_tuning["guidance_scale"])
        )
        neg_prompt = str(audio_cfg.get("negative_prompt") or item.get("negative_prompt") or "").strip() or None
        call_kwargs: dict[str, Any] = {
            "text": prompt,
            "prompt": prompt,
            "voice": voice_raw or None,
            "ref_audio": ref_audio,
            "temperature": temperature,
            "speed": 1.0,
            "duration": duration_s,
            "steps": steps,
            "num_inference_steps": steps,
            "cfg_scale": guidance,
            "guidance_scale": guidance,
            "negative_prompt": neg_prompt,
            "verbose": False,
        }
        result = gen_fn(**_filter_kwargs(gen_fn, call_kwargs))
        # Handle both generator yielding Result(audio=..., sample_rate=...) and direct array output.
        if hasattr(result, "__iter__") and not hasattr(result, "shape") and not isinstance(result, (bytes, str)):
            for step_res in result:
                if is_cancelled():
                    raise CancelledError("cancelled during MLX Audio generation")
                sr_cand = getattr(step_res, "sample_rate", None)
                if isinstance(sr_cand, int) and sr_cand >= 8000:
                    sample_rate = sr_cand
                aud = getattr(step_res, "audio", step_res)
                if aud is not None:
                    chunks.append(_to_numpy_waveform(aud))
        else:
            aud = getattr(result, "audio", result)
            sr_cand = getattr(result, "sample_rate", None)
            if isinstance(sr_cand, int) and sr_cand >= 8000:
                sample_rate = sr_cand
            chunks.append(_to_numpy_waveform(aud))
    else:
        raise RuntimeError(f"Loaded MLX Audio model `{model_id}` does not expose a `.generate()` method.")

    if is_cancelled():
        raise CancelledError("cancelled after MLX Audio generation")
    if not chunks:
        raise RuntimeError(f"MLX Audio model `{model_id}` returned no audio samples.")

    on_progress(2, 3, "MLX Audio assembling waveform...")
    if len(chunks) == 1:
        waveform = chunks[0]
    else:
        try:
            import numpy as np

            waveform = np.concatenate([c.reshape(-1) if c.ndim == 1 else c for c in chunks], axis=0)
        except ImportError:
            waveform = [sample for chunk in chunks for sample in chunk]

    # Trim non-speech / video-synced SFX/music tracks cleanly to target duration if exceeded.
    if video_path is not None and duration_s > 0.2:
        max_samples = max(1, int(round(duration_s * sample_rate)))
        if hasattr(waveform, "ndim"):
            if waveform.ndim == 1 and waveform.shape[0] > max_samples:
                waveform = waveform[:max_samples]
            elif waveform.ndim == 2:
                if waveform.shape[0] <= 8 and waveform.shape[1] > max_samples:
                    waveform = waveform[:, :max_samples]
                elif waveform.shape[0] > max_samples:
                    waveform = waveform[:max_samples, :]
        elif isinstance(waveform, list) and len(waveform) > max_samples:
            waveform = waveform[:max_samples]

    on_progress(3, 3, f"MLX Audio encoding {sample_rate} Hz WAV...")
    try:
        return save_wav(out_wav_path, waveform, sample_rate)
    finally:
        cleanup_mlx()


def run_item(
    pipe: Any,
    project_root: Path,
    item: dict[str, Any],
    resolved_inputs: list[dict[str, Any]],
    system: dict[str, Any],
    is_cancelled: Callable[[], bool],
    on_progress: Callable[[int, int, str], None],
) -> Path:
    return run_standalone_audio_item(
        run_audio, pipe, project_root, item, resolved_inputs, system, is_cancelled, on_progress
    )
