"""Apple Silicon MLX video & synchronized audio pipelines (`mlx-video-with-audio`)."""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

from ..core.audio import (
    export_to_video_atomic,
    mux_video_and_audio,
    resolve_audio_prompt_text,
    save_wav,
    target_audio_duration,
)
from ..core.media import inputs_by_role, load_image_or_video_frame, trim_audio_leading_frame
from ..core.prompts import resolve_prompt_text
from ..core.protocol import CancelledError, opt_int
from ..core.subprocess_utils import filter_kwargs as _filter_kwargs
from .env import (
    MlxPipelineHandle,
    _publish_file_atomic,
    _run_cancellable_subprocess,
    cleanup_mlx,
    configure_mlx_memory,
    require_mlx_core,
)

def load_mlx_video_pipeline(
    family: str,
    model_id: str,
    system: dict[str, Any],
    tuning: dict[str, Any],
) -> MlxPipelineHandle:
    """Validates `mlx_video` availability and prepares a lazy handle for LTX-2 or Wan 2.x MLX."""
    try:
        require_mlx_core()
    except ImportError as exc:
        raise RuntimeError(
            f"Apple Silicon MLX runtime unavailable ({exc}). "
            "Verify Metal GPU access or switch Device to MPS/CPU."
        ) from exc
    configure_mlx_memory(system)
    try:
        import mlx_video  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            f"Running `{model_id}` on Apple Silicon MLX requires `mlx-video-with-audio` (`mlx_video`). "
            "Open Settings -> Runtime Dependencies and click Install / Update Dependencies "
            "(or run `.venv/bin/pip install -U mlx-video-with-audio`)."
        ) from exc

    return MlxPipelineHandle(
        backend="mlx_video",
        family=family,
        model_id=model_id,
        model=mlx_video,
        system=dict(system),
        tuning=dict(tuning),
    )


def run_mlx_video(
    handle: MlxPipelineHandle,
    project_root: Path,
    item: dict[str, Any],
    resolved_inputs: list[dict[str, Any]],
    system: dict[str, Any],
    is_cancelled: Callable[[], bool],
    on_progress: Callable[[int, int, str], None],
) -> Path:
    """Runs native Apple Silicon MLX video generation for LTX-2 (with audio) or Wan 2.1/2.2."""
    if is_cancelled():
        raise CancelledError(f"cancelled before MLX {handle.family} video generation")

    tuning = item.get("tuning", {})
    prompt = resolve_prompt_text(project_root, item)
    neg = str(item.get("negative_prompt", "")).strip()
    width = opt_int(tuning, "width", 768 if handle.family == "ltx_video" else 704)
    height = opt_int(tuning, "height", 512 if handle.family == "ltx_video" else 1280)
    num_frames = opt_int(tuning, "num_frames", 65 if handle.family == "ltx_video" else 81)
    steps = opt_int(tuning, "steps", 30)
    fps = opt_int(tuning, "fps", 24)
    seed = opt_int(tuning, "seed", 42)
    guidance = None if tuning.get("guidance_scale") is None else float(tuning["guidance_scale"])

    first_paths = inputs_by_role(project_root, resolved_inputs, "first_frame")
    if not first_paths:
        first_paths = inputs_by_role(project_root, resolved_inputs, "reference")

    out_path = project_root / str(item["output_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="ligma_mlx_vid_"))

    try:
        image_arg: str | None = None
        if first_paths:
            img = load_image_or_video_frame(first_paths[0], size=(width, height), which="last")
            img_file = tmp_dir / "first_frame.png"
            img.save(img_file)
            image_arg = str(img_file)

        on_progress(0, steps, f"MLX ({handle.family}) generating {num_frames} frames @ {fps} fps...")
        tmp_out = tmp_dir / "out.mp4"

        if handle.family == "ltx_video":
            gen_fn = None
            for mod_name, attr in (
                ("mlx_video.generate_dev", "generate_video_dev"),
                ("mlx_video.generate", "generate_video"),
                ("mlx_video", "generate_video"),
            ):
                try:
                    mod = __import__(mod_name, fromlist=[attr])
                    cand = getattr(mod, attr, None)
                    if callable(cand):
                        gen_fn = cand
                        break
                except Exception:
                    continue

            if gen_fn is not None:
                call_kwargs: dict[str, Any] = {
                    "model_repo": handle.model_id,
                    "prompt": prompt,
                    "negative_prompt": neg or None,
                    "height": height,
                    "width": width,
                    "num_frames": num_frames,
                    "fps": fps,
                    "num_inference_steps": steps,
                    "steps": steps,
                    "guidance_scale": guidance,
                    "seed": seed,
                    "image": image_arg,
                    "image_path": image_arg,
                    "output_path": str(tmp_out),
                }
                gen_fn(**_filter_kwargs(gen_fn, call_kwargs))
            else:
                cmd = [
                    sys.executable,
                    "-m",
                    "mlx_video.generate_dev",
                    "--model-repo",
                    handle.model_id,
                    "--prompt",
                    prompt,
                    "--height",
                    str(height),
                    "--width",
                    str(width),
                    "--num-frames",
                    str(num_frames),
                    "--fps",
                    str(fps),
                    "--num-inference-steps",
                    str(steps),
                    "--seed",
                    str(seed),
                    "--output-path",
                    str(tmp_out),
                ]
                if guidance is not None:
                    cmd.extend(["--guidance-scale", str(guidance)])
                if neg:
                    cmd.extend(["--negative-prompt", neg])
                if image_arg:
                    cmd.extend(["--image", image_arg])
                rc, err_txt = _run_cancellable_subprocess(cmd, is_cancelled, "MLX LTX-2 video generation")
                if rc != 0:
                    raise RuntimeError(
                        f"mlx_video LTX-2 generation failed (exit {rc}): {err_txt[-1200:]}"
                    )
        else:
            # Wan 2.1 / Wan 2.2 via `mlx_video.wan_2.generate`
            wan_fn = None
            for mod_name, attr in (
                ("mlx_video.wan_2.generate", "generate"),
                ("mlx_video.wan_2.generate", "generate_video"),
            ):
                try:
                    mod = __import__(mod_name, fromlist=[attr])
                    cand = getattr(mod, attr, None)
                    if callable(cand):
                        wan_fn = cand
                        break
                except Exception:
                    continue
            if wan_fn is not None:
                call_kwargs = {
                    "model_dir": handle.model_id,
                    "model_repo": handle.model_id,
                    "prompt": prompt,
                    "negative_prompt": neg or None,
                    "height": height,
                    "width": width,
                    "num_frames": num_frames,
                    "fps": fps,
                    "steps": steps,
                    "num_inference_steps": steps,
                    "guidance_scale": guidance,
                    "seed": seed,
                    "image": image_arg,
                    "image_path": image_arg,
                    "output_path": str(tmp_out),
                }
                wan_fn(**_filter_kwargs(wan_fn, call_kwargs))
            else:
                cmd = [
                    sys.executable,
                    "-m",
                    "mlx_video.wan_2.generate",
                    "--model-dir",
                    handle.model_id,
                    "--prompt",
                    prompt,
                    "--height",
                    str(height),
                    "--width",
                    str(width),
                    "--num-frames",
                    str(num_frames),
                    "--fps",
                    str(fps),
                    "--steps",
                    str(steps),
                    "--seed",
                    str(seed),
                    "--output-path",
                    str(tmp_out),
                ]
                if guidance is not None:
                    cmd.extend(["--guidance-scale", str(guidance)])
                if neg:
                    cmd.extend(["--negative-prompt", neg])
                if image_arg:
                    cmd.extend(["--image", image_arg])
                rc, err_txt = _run_cancellable_subprocess(cmd, is_cancelled, "MLX Wan video generation")
                if rc != 0:
                    raise RuntimeError(
                        f"mlx_video Wan generation failed (exit {rc}): {err_txt[-1200:]}"
                    )

        if is_cancelled():
            raise CancelledError(f"cancelled after MLX {handle.family} generation")

        if not tmp_out.is_file():
            raise RuntimeError(f"MLX video backend did not produce output file `{tmp_out}`")

        # Handle `drop_first_frame` cleanly if requested for multi-clip continuations.
        if tuning.get("drop_first_frame", False):
            import av
            import numpy as np

            frames: list[Any] = []
            audio_chunks: list[Any] = []
            audio_sr: int | None = None
            with av.open(str(tmp_out)) as container:
                has_audio_stream = len(container.streams.audio) > 0
                for f in container.decode(video=0):
                    frames.append(f.to_image().convert("RGB"))
                if has_audio_stream:
                    container.seek(0)
                    audio_sr = int(container.streams.audio[0].rate or 24000)
                    for af in container.decode(audio=0):
                        arr = af.to_ndarray()
                        if arr.ndim == 2:
                            # (channels, samples) -> (samples, channels)
                            arr = arr.T
                        audio_chunks.append(arr.astype(np.float32, copy=False))
            if len(frames) > 1:
                if audio_chunks and audio_sr:
                    full_audio = np.concatenate(audio_chunks, axis=0)
                    trimmed = trim_audio_leading_frame(full_audio, audio_sr, fps)
                    vid_only = tmp_dir / "video_trimmed.mp4"
                    aud_only = tmp_dir / "audio_trimmed.wav"
                    export_to_video_atomic(frames[1:], vid_only, fps=fps)
                    save_wav(aud_only, trimmed, audio_sr)
                    mux_video_and_audio(
                        video_path=vid_only,
                        audio_path=aud_only,
                        out_path=out_path,
                        mix_mode="replace",
                        gain_db=0.0,
                        video_has_audio=False,
                    )
                else:
                    export_to_video_atomic(frames[1:], out_path, fps=fps)
            else:
                _publish_file_atomic(tmp_out, out_path, "mlxvidtmp")
        else:
            _publish_file_atomic(tmp_out, out_path, "mlxvidtmp")

        on_progress(steps, steps, f"MLX ({handle.family}) video complete")
        return out_path
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        cleanup_mlx()


def run_mlx_ltx2_audio(
    handle: MlxPipelineHandle,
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
    """Synthesizes synchronized audio from an LTX-2 MLX checkpoint into `out_wav_path`."""
    if is_cancelled():
        raise CancelledError("cancelled before MLX LTX-2 audio generation")

    prompt = resolve_audio_prompt_text(item, audio_cfg, project_root=project_root) or resolve_prompt_text(project_root, item)
    duration_s = min(12.0, target_audio_duration(audio_cfg, video_meta))
    fps = 24
    raw_frames = max(25, int(round(duration_s * fps)))
    num_frames = ((raw_frames - 1 + 4) // 8) * 8 + 1
    tmp_dir = Path(tempfile.mkdtemp(prefix="ligma_mlx_ltx_aud_"))
    try:
        tmp_vid = tmp_dir / "out.mp4"
        tmp_wav = tmp_dir / "out.wav"
        on_progress(0, 2, "MLX LTX-2 generating synchronized audio...")
        audio_tuning = audio_cfg.get("tuning") if isinstance(audio_cfg.get("tuning"), dict) else {}
        aud_steps = opt_int(audio_tuning, "steps", 0)
        aud_guidance = audio_tuning.get("guidance_scale")
        aud_seed = opt_int(audio_tuning, "seed", 42)
        aud_neg = str(audio_cfg.get("negative_prompt") or item.get("negative_prompt") or "").strip()
        cmd = [
            sys.executable,
            "-m",
            "mlx_video.generate_dev",
            "--model-repo",
            handle.model_id,
            "--prompt",
            prompt,
            "--height",
            "320",
            "--width",
            "512",
            "--num-frames",
            str(num_frames),
            "--seed",
            str(aud_seed),
            "--output-path",
            str(tmp_vid),
            "--output-audio",
            str(tmp_wav),
        ]
        if video_path and video_path.is_file():
            try:
                frame_img = load_image_or_video_frame(video_path, size=(512, 320), which="first")
                frame_path = tmp_dir / "first_frame.png"
                frame_img.save(frame_path)
                cmd.extend(["--image", str(frame_path)])
            except Exception:
                pass
        if aud_steps > 0:
            cmd.extend(["--num-inference-steps", str(aud_steps)])
        if aud_guidance is not None:
            cmd.extend(["--guidance-scale", str(aud_guidance)])
        if aud_neg:
            cmd.extend(["--negative-prompt", aud_neg])
        rc, err_txt = _run_cancellable_subprocess(cmd, is_cancelled, "MLX LTX-2 audio synthesis")
        if rc != 0 or not tmp_wav.is_file():
            raise RuntimeError(
                f"MLX LTX-2 audio synthesis failed (exit {rc}): {err_txt[-1000:]}"
            )
        out_wav_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tmp_wav, out_wav_path)
        on_progress(2, 2, "MLX LTX-2 audio complete")
        return out_wav_path
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        cleanup_mlx()

