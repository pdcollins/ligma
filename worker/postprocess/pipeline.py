"""Streaming Video Post-Processing orchestrator for ligma.

Supports both a single-pass pure-FFmpeg fast path (classical upscaling, deflicker, color/LUT,
film grain, FFmpeg VFI) and a memory-bounded streaming neural pipeline (PyAV/FFmpeg decode ->
Spandrel tiled SR or Phase 2 Diffusion VSR -> YuNet + CodeFormer/GFPGAN face restore ->
RIFE v4.x sliding-window interpolation -> single-pass FFmpeg Stage 4/5 polish, encode & audio mux).
"""

from __future__ import annotations

import math
import os
import subprocess
import threading
import time
from collections import deque
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterator

if TYPE_CHECKING:
    import numpy as np

from ..common import (
    CancelledError,
    atomic_temp_path,
    cleanup_gpu,
    configure_torch_runtime,
    emit_event,
    pick_device,
    probe_video_metadata,
    resolve_ffmpeg_bin,
)
from .ffmpeg_filters import (
    build_audio_mux_args,
    build_bt709_format_filter,
    build_classical_upscale_filters,
    build_encoder_args,
    build_ffmpeg_vfi_filters,
    build_polish_filters,
    build_pre_cleanup_filters,
    validate_codec_output_extension,
)
from .models import load_spandrel_model, normalize_post_process_key, resolve_weight_file
from .rife import (
    RifeInterpolator,
    compute_frame_diff,
    compute_interpolation_output_fps,
    plan_pair_timesteps,
)
from .upscaler import SpandrelUpscaler, compute_target_dimensions

_CLASSICAL_UPSCALE_ENGINES = frozenset({"lanczos", "spline36", "fsr_style_cas"})
_DIFFUSION_VSR_ENGINES = frozenset({"seed_vr2", "flash_vsr"})
_RIFE_ENGINES = frozenset({"rife_425", "rife_426", "rife_422_lite"})


def _format_fps_arg(fps: float, fps_rational: str | None = None) -> str:
    """Returns an exact rational FPS string (`30000/1001`, `60/1`, etc.) for FFmpeg `-r`."""
    if isinstance(fps_rational, str) and "/" in fps_rational:
        parts = fps_rational.split("/", 1)
        try:
            num, den = int(parts[0]), int(parts[1])
            if num > 0 and den > 0:
                return f"{num}/{den}"
        except ValueError:
            pass
    frac = Fraction(float(fps)).limit_denominator(10000)
    if abs(float(frac) - float(fps)) < 1e-4:
        return f"{frac.numerator}/{frac.denominator}"
    return f"{float(fps):.6f}"


def _probe_dimensions_and_meta(video_path: Path) -> dict[str, Any]:
    """Probes display width, height, fps, fps_rational, frame_count, rotation, has_audio, and audio_codec."""
    meta = dict(probe_video_metadata(video_path))
    width = meta.get("width")
    height = meta.get("height")

    if not width or not height:
        try:
            import cv2

            cap = cv2.VideoCapture(str(video_path))
            try:
                if cap.isOpened():
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                    fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                    if w > 0 and h > 0:
                        width, height = w, h
                    if fps > 0.5:
                        meta["fps"] = fps
                    if fc > 0:
                        meta["frame_count"] = fc
            finally:
                cap.release()
        except Exception:
            pass

    if not width or not height:
        raise RuntimeError(f"Could not determine video resolution for `{video_path}`")

    fps = float(meta.get("fps") or 24.0)
    meta["width"] = int(width)
    meta["height"] = int(height)
    meta["fps"] = fps
    meta["fps_rational"] = _format_fps_arg(fps, meta.get("fps_rational"))
    meta["frame_count"] = max(1, int(meta.get("frame_count") or round(float(meta.get("duration_s") or 1.0) * fps)))
    meta["has_audio"] = bool(meta.get("has_audio", False))
    meta["audio_codec"] = meta.get("audio_codec")
    meta["rotation"] = int(meta.get("rotation") or 0)
    return meta


class _StderrDrain:
    """Drains a child subprocess `stderr` pipe on a background thread so FFmpeg never
    deadlocks on a full 64 KB OS pipe buffer while preserving the recent error tail."""

    def __init__(self, stream: Any, max_bytes: int = 65536) -> None:
        self._stream = stream
        self._max_bytes = max_bytes
        self._chunks: deque[bytes] = deque()
        self._size = 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        if self._stream is None:
            return
        try:
            while True:
                data = self._stream.read(4096)
                if not data:
                    break
                if isinstance(data, str):
                    data = data.encode("utf-8", errors="replace")
                self._chunks.append(data)
                self._size += len(data)
                while self._size > self._max_bytes and len(self._chunks) > 1:
                    dropped = self._chunks.popleft()
                    self._size -= len(dropped)
        except Exception:
            pass
        finally:
            try:
                self._stream.close()
            except Exception:
                pass

    def finish(self, timeout: float = 3.0) -> str:
        self._thread.join(timeout=timeout)
        return b"".join(self._chunks).decode("utf-8", errors="replace").strip()


def _terminate_proc(proc: subprocess.Popen[Any]) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def _run_cancellable_ffmpeg(
    cmd: list[str],
    is_cancelled: Callable[[], bool],
    on_progress: Callable[[int, int, str], None],
    label: str,
) -> None:
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    drain = _StderrDrain(proc.stderr)
    try:
        while proc.poll() is None:
            if is_cancelled():
                _terminate_proc(proc)
                drain.finish()
                raise CancelledError(f"cancelled during {label}")
            time.sleep(0.1)
        stderr_txt = drain.finish()
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed (exit {proc.returncode}): {stderr_txt[-1200:]}")
    except Exception:
        _terminate_proc(proc)
        drain.finish()
        raise
    on_progress(2, 2, f"{label} complete")


def _iter_decoded_rgb_frames(
    ffmpeg_bin: str,
    input_path: Path,
    src_w: int,
    src_h: int,
    pre_filters: list[str],
    is_cancelled: Callable[[], bool],
    fps_rational: str | None = None,
) -> Iterator[np.ndarray]:
    """Streams CFR-normalized decoded RGB24 frames `[src_h, src_w, 3]` from FFmpeg."""
    import numpy as np

    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-hide_banner",
        "-nostats",
        "-v",
        "error",
        "-i",
        str(input_path),
    ]
    if pre_filters:
        cmd += ["-vf", ",".join(pre_filters)]
    if fps_rational:
        cmd += ["-fps_mode", "cfr", "-r", fps_rational]
    cmd += [
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    frame_bytes = src_w * src_h * 3
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    drain = _StderrDrain(proc.stderr)
    assert proc.stdout is not None
    eof_clean = False
    try:
        while True:
            if is_cancelled():
                raise CancelledError("cancelled during video decode")
            raw = proc.stdout.read(frame_bytes)
            if not raw or len(raw) < frame_bytes:
                eof_clean = True
                break
            arr = np.frombuffer(raw, dtype=np.uint8).reshape((src_h, src_w, 3)).copy()
            yield arr
    finally:
        try:
            proc.stdout.close()
        except Exception:
            pass
        if eof_clean and not is_cancelled():
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired as exc:
                _terminate_proc(proc)
                drain.finish()
                raise RuntimeError("FFmpeg video decode timed out after EOF") from exc
            stderr_txt = drain.finish()
            if proc.returncode != 0:
                raise RuntimeError(
                    f"FFmpeg video decode failed (exit {proc.returncode}): {stderr_txt[-1200:]}"
                )
        else:
            _terminate_proc(proc)
            drain.finish()


def _open_ffmpeg_encoder_pipe(
    ffmpeg_bin: str,
    *,
    input_video_path: Path,
    tmp_out_path: Path,
    out_w: int,
    out_h: int,
    out_fps_arg: str,
    polish_filters: list[str],
    ffmpeg_vfi_filters: list[str],
    encoding_cfg: dict[str, Any],
    has_source_audio: bool,
    source_audio_codec: str | None,
    speed_factor: float,
) -> subprocess.Popen[bytes]:
    """Opens an FFmpeg stdin rawvideo (`rgb24`) encoder pipe that applies Stage 4 polish filters,
    BT.709 color conversion, Stage 5 codec encoding, and audio muxing in a single zero-generation pass."""
    cmd: list[str] = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-nostats",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        out_fps_arg,
        "-i",
        "pipe:0",
    ]
    audio_mode = str(encoding_cfg.get("audio_mode", "keep_original")).lower()
    use_audio = has_source_audio and audio_mode != "strip_audio"
    if use_audio:
        cmd += ["-i", str(input_video_path)]

    cmd += ["-map", "0:v:0"]
    vf_all = list(ffmpeg_vfi_filters) + list(polish_filters) + [build_bt709_format_filter()]
    cmd += ["-vf", ",".join(vf_all)]

    cmd += build_encoder_args(encoding_cfg)
    cmd += build_audio_mux_args(
        encoding_cfg,
        has_source_audio=use_audio,
        speed_factor=speed_factor,
        audio_input_idx=1,
        source_audio_codec=source_audio_codec,
    )
    if use_audio:
        cmd += ["-shortest"]
    cmd.append(str(tmp_out_path))

    return subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def _needs_python_frame_pass(pp_cfg: dict[str, Any]) -> bool:
    cleanup = pp_cfg.get("temporal_cleanup") or {}
    upscale = pp_cfg.get("upscale") or {}
    face = pp_cfg.get("face_restore") or {}
    interp = pp_cfg.get("interpolation") or {}

    if bool(cleanup.get("stabilize", False)):
        return True
    if bool(upscale.get("enabled", False)):
        eng = normalize_post_process_key(upscale.get("engine"), "")
        if eng not in _CLASSICAL_UPSCALE_ENGINES:
            return True
    if normalize_post_process_key(face.get("engine"), "off") != "off":
        return True
    if normalize_post_process_key(interp.get("engine"), "off") in _RIFE_ENGINES:
        return True
    return False


def _stream_rife_frames(
    frames_iter: Iterator[np.ndarray],
    rife_model: RifeInterpolator,
    *,
    density_ratio: float,
    scene_cut_threshold: float,
    anime_dedup: bool,
    is_cancelled: Callable[[], bool],
) -> Iterator[np.ndarray]:
    """Streaming sliding-window RIFE interpolator with scene-cut guard & anime duplicate-frame dedup."""
    prev_frame: np.ndarray | None = None
    pair_idx = 0
    emitted_total = 0

    if not anime_dedup:
        for frame in frames_iter:
            if is_cancelled():
                raise CancelledError("cancelled during RIFE interpolation")
            if prev_frame is None:
                prev_frame = frame
                continue
            timesteps = plan_pair_timesteps(pair_idx, density_ratio, emitted_total)
            is_cut = (
                scene_cut_threshold > 0.005
                and compute_frame_diff(prev_frame, frame) >= scene_cut_threshold
            )
            for t in timesteps:
                if is_cancelled():
                    raise CancelledError("cancelled during RIFE interpolation")
                if t <= 1e-4 or is_cut:
                    yield prev_frame
                else:
                    yield rife_model.interpolate(prev_frame, frame, t)
                emitted_total += 1
            prev_frame = frame
            pair_idx += 1
        if prev_frame is not None and (
            emitted_total == 0 or emitted_total <= int(round(pair_idx * density_ratio))
        ):
            yield prev_frame
        return

    # Anime duplicate-frame aware mode: collapse repeated static drawings ("on twos/threes")
    # and interpolate smoothly across the full multi-frame span between unique drawings!
    anchor_frame: np.ndarray | None = None
    dup_run = 0
    dup_threshold = 0.008

    for frame in frames_iter:
        if is_cancelled():
            raise CancelledError("cancelled during RIFE anime interpolation")
        if anchor_frame is None:
            anchor_frame = frame
            dup_run = 1
            continue
        diff = compute_frame_diff(anchor_frame, frame)
        if diff < dup_threshold and dup_run < 6:
            dup_run += 1
            continue

        # Interpolate cleanly across `dup_run` intervals from `anchor_frame` -> `frame`
        span_start = pair_idx * density_ratio
        span_end = (pair_idx + dup_run) * density_ratio
        k_start = max(emitted_total, int(math.ceil(span_start - 1e-6)))
        k_end = int(math.ceil(span_end - 1e-6))
        is_cut = scene_cut_threshold > 0.005 and diff >= scene_cut_threshold
        count = k_end - k_start
        for step_i in range(max(0, count)):
            if is_cancelled():
                raise CancelledError("cancelled during RIFE anime interpolation")
            k = k_start + step_i
            t = max(0.0, min(0.9999, (k - span_start) / max(1e-6, dup_run * density_ratio)))
            if t <= 1e-4 or is_cut:
                yield anchor_frame
            else:
                yield rife_model.interpolate(anchor_frame, frame, t)
            emitted_total += 1

        pair_idx += dup_run
        anchor_frame = frame
        dup_run = 1

    if anchor_frame is not None:
        final_target = max(1, int(round((pair_idx + dup_run) * density_ratio)))
        remaining = final_target - emitted_total
        for _ in range(max(0, remaining)):
            yield anchor_frame


def _stabilize_single_clip_to_file(
    ffmpeg_bin: str,
    clip_path: Path,
    out_mkv: Path,
    smoothing: float,
    *,
    is_cancelled: Callable[[], bool],
    on_progress: Callable[[int, int, str], None],
    clip_label: str,
) -> Path:
    """Stabilizes one clip in isolation into a visually-lossless intermediate `.mkv` so
    multi-clip optical-flow stabilization never glitches across cuts."""
    import numpy as np

    from .stabilize import apply_stabilization_frame, compute_stabilization_transforms

    meta = _probe_dimensions_and_meta(clip_path)
    src_w = meta["width"]
    src_h = meta["height"]
    src_fps_rational = meta["fps_rational"]
    has_audio = meta["has_audio"]

    frames = list(
        _iter_decoded_rgb_frames(
            ffmpeg_bin,
            clip_path,
            src_w,
            src_h,
            [],
            is_cancelled,
            fps_rational=src_fps_rational,
        )
    )
    if not frames:
        return clip_path

    on_progress(1, 2, f"Stabilizing {clip_label} ({len(frames)} frames)...")
    mats = compute_stabilization_transforms(
        frames, smoothing=smoothing, is_cancelled=is_cancelled
    )
    for i, mat in enumerate(mats):
        if is_cancelled():
            raise CancelledError("cancelled during per-clip stabilization")
        frames[i] = apply_stabilization_frame(frames[i], mat)

    cmd: list[str] = [
        ffmpeg_bin,
        "-y",
        "-nostdin",
        "-hide_banner",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{src_w}x{src_h}",
        "-r",
        src_fps_rational,
        "-i",
        "-",
    ]
    if has_audio:
        cmd += ["-i", str(clip_path), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "pcm_s16le"]
    else:
        cmd += ["-map", "0:v:0", "-an"]
    cmd += [
        "-c:v",
        "libx264",
        "-crf",
        "10",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        str(out_mkv),
    ]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    drain = _StderrDrain(proc.stderr)
    assert proc.stdin is not None
    try:
        for fr in frames:
            if is_cancelled():
                raise CancelledError("cancelled during per-clip stabilization encode")
            proc.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
        proc.stdin.close()
        proc.wait()
        err_txt = drain.finish()
        if proc.returncode != 0:
            raise RuntimeError(
                f"Per-clip stabilization encode failed (exit {proc.returncode}): {err_txt[-800:]}"
            )
    except (BrokenPipeError, OSError) as exc:
        try:
            proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            _terminate_proc(proc)
        err_txt = drain.finish()
        raise RuntimeError(f"Per-clip stabilization encode failed: {err_txt[-800:] or exc}") from exc
    finally:
        try:
            if proc.stdin is not None and not proc.stdin.closed:
                proc.stdin.close()
        except Exception:
            pass
        _terminate_proc(proc)
        drain.finish()
    return out_mkv


def run_post_process_pipeline(
    *,
    project_root: Path,
    input_video_path: Path,
    out_path: Path,
    pp_cfg: dict[str, Any],
    system: dict[str, Any],
    is_cancelled: Callable[[], bool],
    on_progress: Callable[[int, int, str], None],
    job_id: int = 0,
    input_video_paths: list[Path] | None = None,
    concat_cfg: dict[str, Any] | None = None,
) -> Path:
    """Executes the full Video Post-Processing pipeline atomically into `out_path`.
    When `input_video_paths` has 2+ clips, stabilizes each clip independently (if stabilization
    is enabled), stitches them with the configured transitions & AI seam trims into a visually
    lossless intermediate, and then runs the unified upscale/face-restore/RIFE/polish/encode pass."""
    clips = list(input_video_paths) if input_video_paths else [input_video_path]
    if len(clips) >= 2:
        import tempfile

        from .stitch import stitch_video_clips

        for clip in clips:
            if not clip.is_file():
                raise FileNotFoundError(f"Input video not found: `{clip}`")
        if is_cancelled():
            raise CancelledError("cancelled before multi-clip video post-processing")

        ffmpeg_bin = resolve_ffmpeg_bin()
        eff_pp_cfg = dict(pp_cfg)
        cleanup_cfg = dict(eff_pp_cfg.get("temporal_cleanup") or {})
        enc_cfg = dict(eff_pp_cfg.get("encoding") or {})
        validate_codec_output_extension(enc_cfg, out_path)

        with tempfile.TemporaryDirectory(prefix="ligma-pp-multi-") as tmp_dir_str:
            work_dir = Path(tmp_dir_str)
            clips_to_stitch: list[Path] = []
            if bool(cleanup_cfg.get("stabilize", False)):
                smoothing = float(cleanup_cfg.get("stabilize_smoothing", 0.5))
                for idx, clip in enumerate(clips):
                    stab_out = work_dir / f"stab_clip_{idx}.mkv"
                    clips_to_stitch.append(
                        _stabilize_single_clip_to_file(
                            ffmpeg_bin,
                            clip,
                            stab_out,
                            smoothing,
                            is_cancelled=is_cancelled,
                            on_progress=on_progress,
                            clip_label=f"clip {idx + 1}/{len(clips)}",
                        )
                    )
                cleanup_cfg["stabilize"] = False
                eff_pp_cfg["temporal_cleanup"] = cleanup_cfg
            else:
                clips_to_stitch = clips

            eff_concat = dict(concat_cfg or {})
            eff_concat["encoding"] = enc_cfg
            stitched_mkv = work_dir / "stitched_input.mkv"
            stitch_video_clips(
                clips_to_stitch,
                stitched_mkv,
                eff_concat,
                system=system,
                is_cancelled=is_cancelled,
                on_progress=on_progress,
                job_id=job_id,
                lossless_intermediate=True,
            )
            return run_post_process_pipeline(
                project_root=project_root,
                input_video_path=stitched_mkv,
                out_path=out_path,
                pp_cfg=eff_pp_cfg,
                system=system,
                is_cancelled=is_cancelled,
                on_progress=on_progress,
                job_id=job_id,
                input_video_paths=None,
                concat_cfg=None,
            )

    if not input_video_path.is_file():
        raise FileNotFoundError(f"Input video not found: `{input_video_path}`")
    if is_cancelled():
        raise CancelledError("cancelled before video post-processing")

    ffmpeg_bin = resolve_ffmpeg_bin()
    meta = _probe_dimensions_and_meta(input_video_path)
    src_w = meta["width"]
    src_h = meta["height"]
    src_fps = meta["fps"]
    src_fps_rational = meta["fps_rational"]
    src_frames = meta["frame_count"]
    has_audio = meta["has_audio"]
    source_audio_codec = meta.get("audio_codec")

    cleanup_cfg = pp_cfg.get("temporal_cleanup") or {}
    upscale_cfg = pp_cfg.get("upscale") or {}
    face_cfg = pp_cfg.get("face_restore") or {}
    interp_cfg = pp_cfg.get("interpolation") or {}
    polish_cfg = pp_cfg.get("polish") or {}
    encoding_cfg = pp_cfg.get("encoding") or {}

    validate_codec_output_extension(encoding_cfg, out_path)

    target_w, target_h = compute_target_dimensions(src_w, src_h, upscale_cfg)
    pre_filters = build_pre_cleanup_filters(cleanup_cfg)
    polish_filters = build_polish_filters(polish_cfg, project_root=project_root)
    speed_factor = max(0.25, min(2.0, float(interp_cfg.get("speed_factor", 1.0))))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = atomic_temp_path(out_path, "pptmp")

    def _emit_status(msg: str) -> None:
        emit_event({"id": job_id, "event": "status", "message": msg})

    try:
        # =====================================================================
        # FAST PATH: Pure FFmpeg single-pass (classical scale / FFmpeg VFI / polish)
        # =====================================================================
        if not _needs_python_frame_pass(pp_cfg):
            on_progress(1, 2, f"Post-processing {src_w}x{src_h} -> {target_w}x{target_h} with FFmpeg...")
            classical_filters = build_classical_upscale_filters(upscale_cfg, target_w, target_h)
            if not classical_filters and (src_w % 2 != 0 or src_h % 2 != 0):
                classical_filters = ["scale=trunc(iw/2)*2:trunc(ih/2)*2"]
            vfi_filters, _ = build_ffmpeg_vfi_filters(interp_cfg, src_fps)
            vf_chain = (
                pre_filters
                + classical_filters
                + vfi_filters
                + polish_filters
                + [build_bt709_format_filter()]
            )

            cmd: list[str] = [
                ffmpeg_bin,
                "-y",
                "-nostdin",
                "-hide_banner",
                "-nostats",
                "-v",
                "error",
                "-i",
                str(input_video_path),
                "-map",
                "0:v:0",
                "-vf",
                ",".join(vf_chain),
            ]
            cmd += build_encoder_args(encoding_cfg)
            cmd += build_audio_mux_args(
                encoding_cfg,
                has_source_audio=has_audio,
                speed_factor=speed_factor,
                audio_input_idx=0,
                source_audio_codec=source_audio_codec,
            )
            cmd.append(str(tmp_out))
            _run_cancellable_ffmpeg(cmd, is_cancelled, on_progress, "FFmpeg post-processing")
            os.replace(tmp_out, out_path)
            return out_path

        # =====================================================================
        # STREAMING NEURAL PATH (Spandrel SR / Diffusion VSR / Face Restore / RIFE)
        # =====================================================================
        import torch

        device = pick_device(torch, system)
        configure_torch_runtime(torch, system, device)

        upscale_enabled = bool(upscale_cfg.get("enabled", False))
        upscale_engine = normalize_post_process_key(upscale_cfg.get("engine"), "span_clear_reality")
        face_engine = normalize_post_process_key(face_cfg.get("engine"), "off")
        vfi_engine = normalize_post_process_key(interp_cfg.get("engine"), "off")
        use_rife = vfi_engine in _RIFE_ENGINES
        use_stabilize = bool(cleanup_cfg.get("stabilize", False))
        use_diffusion_vsr = upscale_enabled and upscale_engine in _DIFFUSION_VSR_ENGINES
        use_spandrel_sr = (
            upscale_enabled
            and upscale_engine not in _CLASSICAL_UPSCALE_ENGINES
            and upscale_engine not in _DIFFUSION_VSR_ENGINES
        )

        # Output FPS & FFmpeg-side VFI filters (if VFI is FFmpeg MCI/Blend or speed-only)
        if use_rife:
            out_fps, density_ratio = compute_interpolation_output_fps(src_fps, interp_cfg)
            out_fps_arg = _format_fps_arg(out_fps)
            ffmpeg_vfi_filters: list[str] = []
        else:
            ffmpeg_vfi_filters, _ = build_ffmpeg_vfi_filters(interp_cfg, src_fps)
            out_fps_arg = src_fps_rational
            density_ratio = 1.0

        spandrel_upscaler: SpandrelUpscaler | None = None
        vsr_model: Any = None
        face_restorer: Any = None
        rife_model: RifeInterpolator | None = None
        enhanced_iter: Any = None
        final_frames_iter: Any = None
        enc_proc: subprocess.Popen[bytes] | None = None
        enc_drain: _StderrDrain | None = None
        frames_written = 0

        try:
            # Load Diffusion VSR BEFORE decoding frames so checkpoint/repo failures abort immediately
            if use_diffusion_vsr:
                from .diffusion_vsr import DiffusionVideoUpscaler

                vsr_model = DiffusionVideoUpscaler(
                    upscale_engine,
                    system,
                    device,
                    custom_repo=upscale_cfg.get("custom_model_repo"),
                    chunk_frames=int(upscale_cfg.get("diffusion_chunk_frames", 21)),
                    num_steps=int(upscale_cfg.get("diffusion_steps", 1)),
                    detail_blend=float(upscale_cfg.get("detail_blend", 1.0)),
                    on_status=_emit_status,
                )

            # Stage 0 / Optional multi-frame pre-passes (Stabilization or Diffusion VSR chunking)
            buffered_frames: list[np.ndarray] | None = None
            if use_stabilize or use_diffusion_vsr:
                on_progress(0, src_frames, f"Decoding {src_frames} frames for temporal processing...")
                buffered_frames = list(
                    _iter_decoded_rgb_frames(
                        ffmpeg_bin,
                        input_video_path,
                        src_w,
                        src_h,
                        pre_filters,
                        is_cancelled,
                        fps_rational=src_fps_rational,
                    )
                )
                if not buffered_frames:
                    raise RuntimeError("Input video yielded 0 decodable frames")
                src_frames = len(buffered_frames)

                if use_stabilize:
                    from .stabilize import apply_stabilization_frame, compute_stabilization_transforms

                    on_progress(1, src_frames, "Computing optical-flow camera stabilization...")
                    mats = compute_stabilization_transforms(
                        buffered_frames,
                        smoothing=float(cleanup_cfg.get("stabilize_smoothing", 0.5)),
                        is_cancelled=is_cancelled,
                    )
                    # Stabilize in-place to avoid holding two full frame buffers in RAM
                    for i, mat in enumerate(mats):
                        if is_cancelled():
                            raise CancelledError("cancelled during camera stabilization")
                        buffered_frames[i] = apply_stabilization_frame(buffered_frames[i], mat)

                if vsr_model is not None:
                    try:
                        buffered_frames = vsr_model.process_video_frames(
                            buffered_frames,
                            target_w,
                            target_h,
                            is_cancelled=is_cancelled,
                            on_progress=on_progress,
                        )
                    finally:
                        vsr_model.unload()
                        vsr_model = None

            # Prepare streaming Stage 1 (Spandrel SR or Classical PIL resize)
            if use_spandrel_sr:
                custom_repo = (
                    upscale_cfg.get("custom_model_repo")
                    if upscale_engine == "custom_spandrel"
                    else None
                )
                weight_path = resolve_weight_file(
                    upscale_engine,
                    custom_repo_or_path=custom_repo,
                    project_root=project_root,
                    on_status=_emit_status,
                )
                _emit_status(f"Loading Spandrel upscaler ({weight_path.name})...")
                desc, dtype = load_spandrel_model(
                    weight_path,
                    device,
                    half_precision=bool(upscale_cfg.get("half_precision", True)),
                )
                spandrel_upscaler = SpandrelUpscaler(
                    desc,
                    device,
                    dtype,
                    tile_mode=str(upscale_cfg.get("tile_size", "auto")),
                    detail_blend=float(upscale_cfg.get("detail_blend", 1.0)),
                )
                desc = None

            # Prepare streaming Stage 2 (Face Restoration)
            if face_engine != "off":
                from .face_restore import FaceRestorer

                yunet_path = resolve_weight_file("yunet", on_status=_emit_status)
                face_weight = resolve_weight_file(face_engine, on_status=_emit_status)
                _emit_status(f"Loading face restorer ({face_engine})...")
                f_desc, f_dtype = load_spandrel_model(face_weight, device, half_precision=True)
                face_restorer = FaceRestorer(
                    f_desc,
                    yunet_path,
                    device,
                    f_dtype,
                    engine=face_engine,
                    fidelity=float(face_cfg.get("fidelity", 0.75)),
                    blend_strength=float(face_cfg.get("blend_strength", 0.80)),
                    temporal_smoothing=bool(face_cfg.get("temporal_smoothing", True)),
                    min_face_px=int(face_cfg.get("min_face_px", 32)),
                )
                f_desc = None

            # Prepare streaming Stage 3 (RIFE v4.x)
            if use_rife:
                rife_weight = resolve_weight_file(vfi_engine, on_status=_emit_status)
                _emit_status(f"Loading {vfi_engine} optical flow model...")
                rife_model = RifeInterpolator(
                    rife_weight,
                    device,
                    ensemble=bool(interp_cfg.get("ensemble", False)),
                )

            # Build the per-source-frame generator: Decode -> Stage 1 (SR) -> Stage 2 (Face Restore)
            def _iter_buffered_consume(frames_list: list[np.ndarray]) -> Iterator[np.ndarray]:
                try:
                    # Reverse-pop consumes each decoded frame once and immediately frees its RAM
                    # instead of pinning the full raw video buffer through SR/Face/RIFE/encode.
                    frames_list.reverse()
                    while frames_list:
                        yield frames_list.pop()
                finally:
                    frames_list.clear()

            def _iter_enhanced_source_frames() -> Iterator[np.ndarray]:
                nonlocal buffered_frames
                import numpy as np
                from PIL import Image

                if buffered_frames is not None:
                    raw_iter: Any = _iter_buffered_consume(buffered_frames)
                    buffered_frames = None
                else:
                    raw_iter = _iter_decoded_rgb_frames(
                        ffmpeg_bin,
                        input_video_path,
                        src_w,
                        src_h,
                        pre_filters,
                        is_cancelled,
                        fps_rational=src_fps_rational,
                    )
                classical_need_resize = (
                    upscale_enabled and not use_spandrel_sr and not use_diffusion_vsr
                )
                try:
                    for idx, frame in enumerate(raw_iter):
                        if is_cancelled():
                            raise CancelledError("cancelled during post-processing")
                        cur = frame
                        if spandrel_upscaler is not None:
                            cur = spandrel_upscaler.upscale_frame(cur, target_w, target_h)
                        elif classical_need_resize and (cur.shape[1], cur.shape[0]) != (
                            target_w,
                            target_h,
                        ):
                            cur = np.asarray(
                                Image.fromarray(cur).resize(
                                    (target_w, target_h), Image.Resampling.LANCZOS
                                ),
                                dtype=np.uint8,
                            )
                        if face_restorer is not None:
                            cur = face_restorer.restore_frame(cur)
                        stage_lbl = "Post-processing"
                        if spandrel_upscaler is not None and use_rife:
                            stage_lbl = "Upscaling & interpolating"
                        elif spandrel_upscaler is not None:
                            stage_lbl = "Upscaling"
                        elif use_rife:
                            stage_lbl = "Interpolating"
                        elif face_restorer is not None:
                            stage_lbl = "Restoring faces"
                        on_progress(
                            min(idx + 1, src_frames),
                            src_frames,
                            f"{stage_lbl} frame {idx + 1}/{src_frames}",
                        )
                        yield cur
                finally:
                    if hasattr(raw_iter, "close"):
                        raw_iter.close()

            enhanced_iter = _iter_enhanced_source_frames()
            if rife_model is not None:
                final_frames_iter = _stream_rife_frames(
                    enhanced_iter,
                    rife_model,
                    density_ratio=density_ratio,
                    scene_cut_threshold=float(interp_cfg.get("scene_cut_threshold", 0.30)),
                    anime_dedup=bool(interp_cfg.get("anime_dedup", False)),
                    is_cancelled=is_cancelled,
                )
            else:
                final_frames_iter = enhanced_iter

            # If classical FSR-style CAS was combined with neural face-restore/RIFE, inject CAS in Stage 4
            extra_polish = list(polish_filters)
            if upscale_enabled and upscale_engine == "fsr_style_cas":
                extra_polish.insert(0, "cas=strength=0.35")

            enc_proc = _open_ffmpeg_encoder_pipe(
                ffmpeg_bin,
                input_video_path=input_video_path,
                tmp_out_path=tmp_out,
                out_w=target_w,
                out_h=target_h,
                out_fps_arg=out_fps_arg,
                polish_filters=extra_polish,
                ffmpeg_vfi_filters=ffmpeg_vfi_filters,
                encoding_cfg=encoding_cfg,
                has_source_audio=has_audio,
                source_audio_codec=source_audio_codec,
                speed_factor=speed_factor,
            )
            enc_drain = _StderrDrain(enc_proc.stderr)
            assert enc_proc.stdin is not None
            try:
                import numpy as np

                for out_frame in final_frames_iter:
                    if is_cancelled():
                        raise CancelledError("cancelled during video encode")
                    if out_frame.shape[1] != target_w or out_frame.shape[0] != target_h:
                        from PIL import Image

                        out_frame = np.asarray(
                            Image.fromarray(out_frame).resize(
                                (target_w, target_h), Image.Resampling.LANCZOS
                            ),
                            dtype=np.uint8,
                        )
                    enc_proc.stdin.write(np.ascontiguousarray(out_frame, dtype=np.uint8).tobytes())
                    frames_written += 1
                enc_proc.stdin.close()
            except (BrokenPipeError, OSError) as exc:
                try:
                    enc_proc.stdin.close()
                except Exception:
                    pass
                enc_proc.wait(timeout=10.0)
                err_txt = enc_drain.finish()
                raise RuntimeError(
                    f"FFmpeg encoder terminated early (exit {enc_proc.returncode}): {err_txt[-1200:] or exc}"
                ) from exc

            enc_proc.wait()
            err_txt = enc_drain.finish()
            if enc_proc.returncode != 0:
                raise RuntimeError(
                    f"FFmpeg encode failed (exit {enc_proc.returncode}): {err_txt[-1200:]}"
                )
            if frames_written == 0:
                raise RuntimeError("Video Post-Process produced 0 output frames")
        finally:
            for gen in (final_frames_iter, enhanced_iter):
                if gen is not None and hasattr(gen, "close"):
                    try:
                        gen.close()
                    except Exception:
                        pass
            if enc_proc is not None:
                try:
                    if enc_proc.stdin is not None:
                        enc_proc.stdin.close()
                except Exception:
                    pass
                _terminate_proc(enc_proc)
            if enc_drain is not None:
                enc_drain.finish()
            if vsr_model is not None:
                try:
                    vsr_model.unload()
                except Exception:
                    pass
                vsr_model = None
            if rife_model is not None and hasattr(rife_model, "unload"):
                try:
                    rife_model.unload()
                except Exception:
                    pass
            spandrel_upscaler = None
            face_restorer = None
            rife_model = None
            cleanup_gpu()

        os.replace(tmp_out, out_path)
        on_progress(src_frames, src_frames, f"Post-processing complete ({frames_written} frames)")
        return out_path
    except Exception:
        try:
            if tmp_out.exists():
                tmp_out.unlink()
        except OSError:
            pass
        raise
