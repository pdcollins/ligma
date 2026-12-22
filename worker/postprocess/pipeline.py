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
from pathlib import Path
from typing import Any, Callable, Iterator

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
    build_classical_upscale_filters,
    build_encoder_args,
    build_ffmpeg_vfi_filters,
    build_polish_filters,
    build_pre_cleanup_filters,
)
from .models import load_spandrel_model, resolve_weight_file
from .rife import (
    RifeInterpolator,
    compute_frame_diff,
    compute_interpolation_output_fps,
    plan_pair_timesteps,
)
from .upscaler import SpandrelUpscaler, compute_target_dimensions

_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}


def _probe_dimensions_and_meta(video_path: Path) -> dict[str, Any]:
    """Probes video width, height, fps, frame_count, duration_s, and has_audio reliably."""
    meta = dict(probe_video_metadata(video_path))
    width = meta.get("width")
    height = meta.get("height")

    if not width or not height:
        try:
            import av

            with av.open(str(video_path)) as container:
                if container.streams.video:
                    vs = container.streams.video[0]
                    width = int(vs.width)
                    height = int(vs.height)
                    if vs.average_rate:
                        meta["fps"] = float(vs.average_rate)
                    if vs.frames and vs.frames > 0:
                        meta["frame_count"] = int(vs.frames)
                meta["has_audio"] = len(container.streams.audio) > 0
        except Exception:
            pass

    if not width or not height:
        try:
            import cv2

            cap = cv2.VideoCapture(str(video_path))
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
                cap.release()
        except Exception:
            pass

    if not width or not height:
        # Fallback: parse `ffmpeg -i` stderr stream resolution (`1280x720`)
        import re

        ffmpeg_bin = resolve_ffmpeg_bin()
        proc = subprocess.run(
            [ffmpeg_bin, "-nostdin", "-hide_banner", "-i", str(video_path)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        m = re.search(r"Video:.*?,\s*(\d{2,5})x(\d{2,5})\b", proc.stderr or "")
        if m:
            width, height = int(m.group(1)), int(m.group(2))

    if not width or not height:
        raise RuntimeError(f"Could not determine video resolution for `{video_path}`")

    meta["width"] = int(width)
    meta["height"] = int(height)
    meta["fps"] = float(meta.get("fps") or 24.0)
    meta["frame_count"] = max(1, int(meta.get("frame_count") or round(float(meta.get("duration_s") or 1.0) * meta["fps"])))
    meta["has_audio"] = bool(meta.get("has_audio", False))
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
) -> Iterator[np.ndarray]:
    """Streams decoded RGB24 frames `[src_h, src_w, 3]` from FFmpeg (applying optional Stage 0 filters)."""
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
            proc.wait(timeout=10.0)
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
    out_fps: float,
    polish_filters: list[str],
    ffmpeg_vfi_filters: list[str],
    encoding_cfg: dict[str, Any],
    has_source_audio: bool,
    speed_factor: float,
) -> subprocess.Popen[bytes]:
    """Opens an FFmpeg stdin rawvideo (`rgb24`) encoder pipe that applies Stage 4 polish filters,
    Stage 5 codec encoding, and original/atempo audio muxing in a single zero-generation pass."""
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
        f"{out_fps:.4f}",
        "-i",
        "pipe:0",
    ]
    audio_mode = str(encoding_cfg.get("audio_mode", "keep_original")).lower()
    use_audio = has_source_audio and audio_mode != "strip_audio"
    if use_audio:
        cmd += ["-i", str(input_video_path)]

    cmd += ["-map", "0:v:0"]
    vf_all = list(ffmpeg_vfi_filters) + list(polish_filters)
    if vf_all:
        cmd += ["-vf", ",".join(vf_all)]

    cmd += build_encoder_args(encoding_cfg)
    cmd += build_audio_mux_args(
        encoding_cfg,
        has_source_audio=use_audio,
        speed_factor=speed_factor,
        audio_input_idx=1,
    )
    if use_audio:
        cmd += ["-shortest"]
    cmd.append(str(tmp_out_path))

    return subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def _needs_python_frame_pass(pp_cfg: dict[str, Any]) -> bool:
    cleanup = pp_cfg.get("temporal_cleanup") or {}
    upscale = pp_cfg.get("upscale") or {}
    face = pp_cfg.get("face_restore") or {}
    interp = pp_cfg.get("interpolation") or {}

    if bool(cleanup.get("stabilize", False)):
        return True
    if bool(upscale.get("enabled", False)):
        eng = str(upscale.get("engine", "")).lower()
        if eng not in ("lanczos", "spline36", "fsr_style_cas"):
            return True
    if str(face.get("engine", "off")).lower() != "off":
        return True
    if str(interp.get("engine", "off")).lower() in ("rife_425", "rife_426", "rife_422_lite"):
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
) -> Path:
    """Executes the full Video Post-Processing pipeline atomically into `out_path`."""
    if not input_video_path.is_file():
        raise FileNotFoundError(f"Input video not found: `{input_video_path}`")
    if is_cancelled():
        raise CancelledError("cancelled before video post-processing")

    ffmpeg_bin = resolve_ffmpeg_bin()
    meta = _probe_dimensions_and_meta(input_video_path)
    src_w = meta["width"]
    src_h = meta["height"]
    src_fps = meta["fps"]
    src_frames = meta["frame_count"]
    has_audio = meta["has_audio"]

    cleanup_cfg = pp_cfg.get("temporal_cleanup") or {}
    upscale_cfg = pp_cfg.get("upscale") or {}
    face_cfg = pp_cfg.get("face_restore") or {}
    interp_cfg = pp_cfg.get("interpolation") or {}
    polish_cfg = pp_cfg.get("polish") or {}
    encoding_cfg = pp_cfg.get("encoding") or {}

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
            vfi_filters, _ = build_ffmpeg_vfi_filters(interp_cfg, src_fps)
            vf_chain = pre_filters + classical_filters + vfi_filters + polish_filters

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
            ]
            if vf_chain:
                cmd += ["-vf", ",".join(vf_chain)]
            cmd += build_encoder_args(encoding_cfg)
            cmd += build_audio_mux_args(
                encoding_cfg,
                has_source_audio=has_audio,
                speed_factor=speed_factor,
                audio_input_idx=0,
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
        upscale_engine = str(upscale_cfg.get("engine", "span_clear_reality")).lower()
        face_engine = str(face_cfg.get("engine", "off")).lower()
        vfi_engine = str(interp_cfg.get("engine", "off")).lower()
        use_rife = vfi_engine in ("rife_425", "rife_426", "rife_422_lite")
        use_stabilize = bool(cleanup_cfg.get("stabilize", False))
        use_diffusion_vsr = upscale_enabled and upscale_engine in ("seed_vr2", "flash_vsr")
        use_spandrel_sr = upscale_enabled and upscale_engine not in (
            "lanczos",
            "spline36",
            "fsr_style_cas",
            "seed_vr2",
            "flash_vsr",
        )

        # Output FPS & FFmpeg-side VFI filters (if VFI is FFmpeg MCI/Blend or speed-only)
        if use_rife:
            out_fps, density_ratio = compute_interpolation_output_fps(src_fps, interp_cfg)
            ffmpeg_vfi_filters: list[str] = []
        else:
            ffmpeg_vfi_filters, out_fps = build_ffmpeg_vfi_filters(interp_cfg, src_fps)
            density_ratio = 1.0
            # When speed_factor != 1.0 without RIFE, FFmpeg setpts handles speed cleanly on raw stream
            out_fps = src_fps if not ffmpeg_vfi_filters else src_fps

        spandrel_upscaler: SpandrelUpscaler | None = None
        face_restorer: Any = None
        rife_model: RifeInterpolator | None = None
        enhanced_iter: Any = None
        final_frames_iter: Any = None
        enc_proc: subprocess.Popen[bytes] | None = None
        enc_drain: _StderrDrain | None = None
        frames_written = 0

        try:
            # Stage 0 / Optional multi-frame pre-passes (Stabilization or Diffusion VSR chunking)
            buffered_frames: list[np.ndarray] | None = None
            if use_stabilize or use_diffusion_vsr:
                on_progress(0, src_frames, f"Decoding {src_frames} frames for temporal processing...")
                buffered_frames = list(
                    _iter_decoded_rgb_frames(
                        ffmpeg_bin, input_video_path, src_w, src_h, pre_filters, is_cancelled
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
                    buffered_frames = [
                        apply_stabilization_frame(f, m) for f, m in zip(buffered_frames, mats)
                    ]

                if use_diffusion_vsr:
                    from .diffusion_vsr import DiffusionVideoUpscaler

                    vsr = DiffusionVideoUpscaler(
                        upscale_engine,
                        system,
                        device,
                        custom_repo=upscale_cfg.get("custom_model_repo"),
                        chunk_frames=int(upscale_cfg.get("diffusion_chunk_frames", 21)),
                        num_steps=int(upscale_cfg.get("diffusion_steps", 1)),
                        detail_blend=float(upscale_cfg.get("detail_blend", 1.0)),
                        on_status=_emit_status,
                    )
                    try:
                        buffered_frames = vsr.process_video_frames(
                            buffered_frames,
                            target_w,
                            target_h,
                            is_cancelled=is_cancelled,
                            on_progress=on_progress,
                        )
                    finally:
                        vsr.unload()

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
            def _iter_enhanced_source_frames() -> Iterator[np.ndarray]:
                from PIL import Image

                raw_iter: Any = (
                    iter(buffered_frames)
                    if buffered_frames is not None
                    else _iter_decoded_rgb_frames(
                        ffmpeg_bin, input_video_path, src_w, src_h, pre_filters, is_cancelled
                    )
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
                out_fps=out_fps,
                polish_filters=extra_polish,
                ffmpeg_vfi_filters=ffmpeg_vfi_filters,
                encoding_cfg=encoding_cfg,
                has_source_audio=has_audio,
                speed_factor=speed_factor,
            )
            enc_drain = _StderrDrain(enc_proc.stderr)
            assert enc_proc.stdin is not None
            try:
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
