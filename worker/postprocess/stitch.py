"""Multi-clip video concatenation, FFmpeg `xfade`/`acrossfade` transitions, AI seam trimming,
duplicate bridge-frame deduplication, and RIFE optical-flow morphing.

Shared by standalone `worker/adapters/video_concat.py` and multi-clip
`worker/postprocess/pipeline.py`. Keeps all third-party imports (`numpy`, `torch`) strictly lazy
so bare-stdlib CI and pure-FFmpeg workflows never require optional packages.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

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
    build_bt709_format_filter,
    build_encoder_args,
    validate_codec_output_extension,
)
from .models import normalize_post_process_key

# Canonical transition keys -> FFmpeg `xfade` transition names (`None` = 0-overlap hard cut).
XFADE_TRANSITION_MAP: dict[str, str | None] = {
    "hard_cut": None,
    "none": None,
    "crossfade": "fade",
    "fade": "fade",
    "dissolve": "dissolve",
    "dip_to_black": "fadeblack",
    "fadeblack": "fadeblack",
    "dip_to_white": "fadewhite",
    "fadewhite": "fadewhite",
    "smooth_left": "smoothleft",
    "smoothleft": "smoothleft",
    "smooth_right": "smoothright",
    "smoothright": "smoothright",
    "smooth_up": "smoothup",
    "smoothup": "smoothup",
    "smooth_down": "smoothdown",
    "smoothdown": "smoothdown",
    "zoom_in": "zoomin",
    "zoomin": "zoomin",
    "circle_open": "circleopen",
    "circleopen": "circleopen",
    "radial": "radial",
    "rife_morph": "__rife_morph__",
}

_CONTAINER_ALLOWED_CODECS: dict[str, set[str]] = {
    ".mp4": {"h264", "hevc", "h265", "av1", "vp9", "mpeg4"},
    ".m4v": {"h264", "hevc", "h265", "mpeg4"},
    ".mov": {"h264", "hevc", "h265", "prores", "av1", "mpeg4"},
    ".webm": {"vp9", "vp8", "av1"},
    ".mkv": {"h264", "hevc", "h265", "prores", "vp9", "vp8", "av1", "ffv1", "mpeg4"},
}


def normalize_transition_key(raw: Any) -> str:
    key = normalize_post_process_key(raw, "hard_cut")
    if key in XFADE_TRANSITION_MAP:
        if key == "none":
            return "hard_cut"
        if key == "fade":
            return "crossfade"
        if key == "fadeblack":
            return "dip_to_black"
        if key == "fadewhite":
            return "dip_to_white"
        if key == "smoothleft":
            return "smooth_left"
        if key == "smoothright":
            return "smooth_right"
        if key == "smoothup":
            return "smooth_up"
        if key == "smoothdown":
            return "smooth_down"
        if key == "zoomin":
            return "zoom_in"
        if key == "circleopen":
            return "circle_open"
        return key
    return "hard_cut"


def resolve_join_specs(num_clips: int, concat_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Returns per-join `(transition, duration_s, morph_frames)` specs for `num_clips - 1` joins."""
    if num_clips < 2:
        return []
    default_kind = normalize_transition_key(concat_cfg.get("transition"))
    default_dur = max(0.05, min(3.0, float(concat_cfg.get("transition_duration_s", 0.35))))
    default_morph = max(2, min(24, int(concat_cfg.get("morph_frames", 6))))

    overrides_by_idx: dict[int, dict[str, Any]] = {}
    for raw_ov in concat_cfg.get("join_overrides") or []:
        if not isinstance(raw_ov, dict):
            continue
        try:
            idx = int(raw_ov.get("join_index", -1))
        except (TypeError, ValueError):
            continue
        if 0 <= idx < num_clips - 1:
            overrides_by_idx[idx] = raw_ov

    specs: list[dict[str, Any]] = []
    for i in range(num_clips - 1):
        ov = overrides_by_idx.get(i)
        if ov is not None:
            kind = normalize_transition_key(ov.get("transition"))
            dur = (
                max(0.05, min(3.0, float(ov["duration_s"])))
                if ov.get("duration_s") is not None
                else default_dur
            )
            mf = (
                max(2, min(24, int(ov["morph_frames"])))
                if ov.get("morph_frames") is not None
                else default_morph
            )
        else:
            kind = default_kind
            dur = default_dur
            mf = default_morph
        specs.append({"transition": kind, "duration_s": dur, "morph_frames": mf})
    return specs


def can_lossless_stream_copy(
    clips: list[Path],
    metas: list[dict[str, Any]],
    concat_cfg: dict[str, Any],
    out_path: Path,
) -> bool:
    """Returns True ONLY when zero-loss `ffmpeg -f concat -c copy` is guaranteed safe:
    every join is Hard Cut, no trims/dedup/FPS override/audio strip are requested, and every clip
    matches in dimensions, FPS, video codec, pixel format, audio presence/codec/rate/channels,
    and output container compatibility."""
    if not clips or len(clips) != len(metas):
        return False
    if not bool(concat_cfg.get("lossless_copy_when_matching", True)):
        return False
    if concat_cfg.get("target_fps") is not None:
        return False
    if int(concat_cfg.get("trim_start_frames", 0)) > 0:
        return False
    if int(concat_cfg.get("trim_end_frames", 0)) > 0:
        return False
    if bool(concat_cfg.get("drop_duplicate_bridge_frame", False)):
        return False
    if float(concat_cfg.get("audio_crossfade_s", 0.0)) > 1e-4:
        return False

    enc_cfg = concat_cfg.get("encoding") if isinstance(concat_cfg.get("encoding"), dict) else {}
    audio_mode = normalize_post_process_key(enc_cfg.get("audio_mode"), "keep_original")
    any_audio = any(bool(m.get("has_audio", False)) for m in metas)
    if audio_mode == "strip_audio" and any_audio:
        return False

    joins = resolve_join_specs(len(clips), concat_cfg)
    if any(j["transition"] != "hard_cut" for j in joins):
        return False

    dims = {(m.get("width"), m.get("height")) for m in metas}
    if len(dims) != 1 or None in next(iter(dims)):
        return False

    fps_vals = {round(float(m.get("fps") or 0.0), 2) for m in metas}
    if len(fps_vals) != 1 or next(iter(fps_vals)) <= 0.0:
        return False

    v_codecs = {m.get("video_codec") for m in metas}
    if len(v_codecs) != 1 or None in v_codecs:
        return False
    src_vcodec = next(iter(v_codecs))

    pix_fmts = {m.get("pix_fmt") for m in metas}
    if len(pix_fmts) != 1 or None in pix_fmts:
        return False

    ext = out_path.suffix.lower()
    allowed = _CONTAINER_ALLOWED_CODECS.get(ext)
    if allowed is not None and src_vcodec not in allowed:
        return False

    audio_flags = {bool(m.get("has_audio", False)) for m in metas}
    if len(audio_flags) != 1:
        return False
    if any_audio:
        a_sigs = {
            (m.get("audio_codec"), m.get("audio_sample_rate"), m.get("audio_channels"))
            for m in metas
        }
        if len(a_sigs) != 1:
            return False

    return True


def _run_cancellable_cmd(
    cmd: list[str],
    is_cancelled: Callable[[], bool],
    err_prefix: str,
) -> None:
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    stderr_chunks: list[bytes] = []
    import threading

    def _drain() -> None:
        if proc.stderr is None:
            return
        while True:
            chunk = proc.stderr.read(4096)
            if not chunk:
                break
            stderr_chunks.append(chunk)
            if sum(len(c) for c in stderr_chunks) > 65536:
                stderr_chunks.pop(0)

    t = threading.Thread(target=_drain, daemon=True)
    t.start()
    try:
        while proc.poll() is None:
            if is_cancelled():
                try:
                    proc.terminate()
                    proc.wait(timeout=2.0)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=2.0)
                    except Exception:
                        pass
                raise CancelledError(f"cancelled during {err_prefix}")
            time.sleep(0.05)
    finally:
        t.join(timeout=2.0)
        if proc.stderr is not None:
            try:
                proc.stderr.close()
            except Exception:
                pass
    if proc.returncode != 0:
        err_txt = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"{err_prefix} failed (exit {proc.returncode}): {err_txt[-1200:]}")


def _extract_frame_rgb_bytes(
    ffmpeg_bin: str,
    clip: Path,
    *,
    frame_index: int,
    out_w: int,
    out_h: int,
    from_end: bool = False,
    total_frames: int | None = None,
) -> bytes | None:
    """Extracts a single RGB24 frame `(out_h, out_w, 3)` as raw bytes using FFmpeg (zero numpy)."""
    target_idx = max(0, frame_index)
    if from_end and total_frames is not None and total_frames > 0:
        target_idx = max(0, total_frames - 1 - target_idx)
    vf = (
        f"select=eq(n\\,{target_idx}),"
        f"scale={out_w}:{out_h}:force_original_aspect_ratio=decrease,"
        f"pad={out_w}:{out_h}:(ow-iw)/2:(oh-ih)/2,setsar=1"
    )
    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-hide_banner",
        "-v",
        "error",
        "-i",
        str(clip),
        "-vf",
        vf,
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=False,
        timeout=20,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    expected = out_w * out_h * 3
    if proc.returncode == 0 and len(proc.stdout) >= expected:
        return proc.stdout[:expected]
    return None


def _raw_rgb_mad(a: bytes, b: bytes) -> float:
    """Normalized mean absolute pixel difference (`0.0..=1.0`) on raw RGB24 byte buffers."""
    n = min(len(a), len(b))
    if n == 0:
        return 1.0
    total = sum(abs(x - y) for x, y in zip(a[:n], b[:n], strict=True))
    return total / (n * 255.0)


def detect_duplicate_bridge_frames(
    ffmpeg_bin: str,
    clips: list[Path],
    metas: list[dict[str, Any]],
    trim_start_frames: int,
    trim_end_frames: int,
    threshold: float = 0.025,
) -> list[int]:
    """Returns per-clip extra head-trim frames (`0` or `1`) where Clip `i`'s last effective
    frame matches Clip `i+1`'s first effective frame (e.g. FLF2V / last-frame-chained AI clips)."""
    extra_head = [0] * len(clips)
    probe_w, probe_h = 96, 96
    for i in range(len(clips) - 1):
        fc_a = int(metas[i].get("frame_count") or 0)
        if fc_a <= 0:
            dur_a = float(metas[i].get("duration_s") or 0.0)
            fps_a = float(metas[i].get("fps") or 24.0)
            fc_a = max(2, int(round(dur_a * fps_a)))
        fc_b = int(metas[i + 1].get("frame_count") or 0)
        if fc_b <= 0:
            dur_b = float(metas[i + 1].get("duration_s") or 0.0)
            fps_b = float(metas[i + 1].get("fps") or 24.0)
            fc_b = max(2, int(round(dur_b * fps_b)))

        eff_trim_end = min(trim_end_frames, max(0, fc_a - 2))
        eff_trim_start = min(trim_start_frames, max(0, fc_b - 2))
        last_idx_a = max(0, fc_a - 1 - eff_trim_end)
        first_idx_b = eff_trim_start

        bytes_a = _extract_frame_rgb_bytes(
            ffmpeg_bin, clips[i], frame_index=last_idx_a, out_w=probe_w, out_h=probe_h
        )
        bytes_b = _extract_frame_rgb_bytes(
            ffmpeg_bin, clips[i + 1], frame_index=first_idx_b, out_w=probe_w, out_h=probe_h
        )
        if bytes_a and bytes_b and _raw_rgb_mad(bytes_a, bytes_b) < threshold:
            extra_head[i + 1] = 1
    return extra_head


def _synthesize_rife_morph_bridges(
    ffmpeg_bin: str,
    clips: list[Path],
    metas: list[dict[str, Any]],
    join_specs: list[dict[str, Any]],
    *,
    target_w: int,
    target_h: int,
    target_fps: float,
    has_audio: bool,
    trim_start_frames: list[int],
    trim_end_frames: list[int],
    system: dict[str, Any],
    work_dir: Path,
    is_cancelled: Callable[[], bool],
    on_status: Callable[[str], None],
) -> tuple[list[Path], list[dict[str, Any]], list[dict[str, Any]], list[int], list[int]]:
    """Replaces any `rife_morph` joins with synthesized optical-flow bridge clips spliced cleanly
    between Clip `i` and Clip `i+1`. Falls back cleanly to `crossfade` if PyTorch/RIFE cannot load."""
    morph_indices = [i for i, j in enumerate(join_specs) if j["transition"] == "rife_morph"]
    if not morph_indices:
        return clips, metas, join_specs, trim_start_frames, trim_end_frames

    rife_model: Any = None
    try:
        import numpy as np
        import torch

        from .models import resolve_weight_file
        from .rife import RifeInterpolator

        device = pick_device(torch, system)
        configure_torch_runtime(torch, system, device)
        on_status("Loading RIFE v4.x optical-flow model for morph transitions...")
        weight_path = resolve_weight_file("rife_425", on_status=on_status)
        rife_model = RifeInterpolator(weight_path, device, ensemble=False)
    except Exception as exc:
        on_status(f"RIFE Morph unavailable ({exc}); falling back to Crossfade transition.")
        fallback_specs = []
        for j in join_specs:
            if j["transition"] == "rife_morph":
                dur = max(0.15, min(1.5, float(j["morph_frames"]) / max(target_fps, 8.0)))
                fallback_specs.append(
                    {"transition": "crossfade", "duration_s": dur, "morph_frames": j["morph_frames"]}
                )
            else:
                fallback_specs.append(j)
        return clips, metas, fallback_specs, trim_start_frames, trim_end_frames

    new_clips: list[Path] = []
    new_metas: list[dict[str, Any]] = []
    new_joins: list[dict[str, Any]] = []
    new_trim_starts: list[int] = []
    new_trim_ends: list[int] = []

    try:
        import numpy as np

        for idx, clip in enumerate(clips):
            new_clips.append(clip)
            new_metas.append(metas[idx])
            new_trim_starts.append(trim_start_frames[idx])
            new_trim_ends.append(trim_end_frames[idx])

            if idx >= len(join_specs):
                continue

            spec = join_specs[idx]
            if spec["transition"] != "rife_morph":
                new_joins.append(spec)
                continue

            if is_cancelled():
                raise CancelledError("cancelled during RIFE morph transition")

            k_frames = max(2, min(24, int(spec["morph_frames"])))
            fc_a = int(metas[idx].get("frame_count") or 0)
            if fc_a <= 0:
                fc_a = max(
                    2,
                    int(round(float(metas[idx].get("duration_s") or 1.0) * float(metas[idx].get("fps") or target_fps))),
                )
            last_idx_a = max(0, fc_a - 1 - trim_end_frames[idx])
            first_idx_b = trim_start_frames[idx + 1]

            raw_a = _extract_frame_rgb_bytes(
                ffmpeg_bin, clip, frame_index=last_idx_a, out_w=target_w, out_h=target_h
            )
            raw_b = _extract_frame_rgb_bytes(
                ffmpeg_bin, clips[idx + 1], frame_index=first_idx_b, out_w=target_w, out_h=target_h
            )
            if not raw_a or not raw_b:
                # Fallback to crossfade for this single join if frame extraction failed
                dur = max(0.15, min(1.5, float(k_frames) / max(target_fps, 8.0)))
                new_joins.append(
                    {"transition": "crossfade", "duration_s": dur, "morph_frames": k_frames}
                )
                continue

            on_status(f"Synthesizing {k_frames} RIFE optical-flow morph frames for join #{idx + 1}...")
            frame_a = np.frombuffer(raw_a, dtype=np.uint8).reshape((target_h, target_w, 3)).copy()
            frame_b = np.frombuffer(raw_b, dtype=np.uint8).reshape((target_h, target_w, 3)).copy()
            bridge_frames: list[Any] = []
            for k in range(k_frames):
                if is_cancelled():
                    raise CancelledError("cancelled during RIFE morph synthesis")
                t = float(k + 1) / float(k_frames + 1)
                bridge_frames.append(rife_model.interpolate(frame_a, frame_b, t))

            bridge_path = work_dir / f"rife_morph_bridge_{idx}.mkv"
            bridge_dur = float(k_frames) / max(target_fps, 1.0)
            cmd = [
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
                f"{target_w}x{target_h}",
                "-r",
                f"{target_fps:.6f}",
                "-i",
                "-",
            ]
            if has_audio:
                cmd += [
                    "-f",
                    "lavfi",
                    "-i",
                    f"anullsrc=channel_layout=stereo:sample_rate=48000:d={bridge_dur:.4f}",
                    "-c:a",
                    "pcm_s16le",
                ]
            cmd += [
                "-c:v",
                "libx264",
                "-crf",
                "10",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-shortest",
                str(bridge_path),
            ]
            enc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            raw_payload = b"".join(
                np.ascontiguousarray(bf, dtype=np.uint8).tobytes() for bf in bridge_frames
            )
            try:
                _, err_b = enc.communicate(input=raw_payload, timeout=60)
            except subprocess.TimeoutExpired as exc:
                enc.kill()
                _, err_b = enc.communicate()
                raise RuntimeError(
                    f"RIFE morph bridge encode timed out: {err_b.decode('utf-8', errors='replace')[-800:]}"
                ) from exc
            if enc.returncode != 0:
                raise RuntimeError(
                    f"RIFE morph bridge encode failed: {err_b.decode('utf-8', errors='replace')[-800:]}"
                )

            # Splice bridge clip between clip[idx] and clip[idx+1] with hard-cut joins!
            new_joins.append({"transition": "hard_cut", "duration_s": 0.0, "morph_frames": k_frames})
            new_clips.append(bridge_path)
            new_metas.append(
                {
                    "width": target_w,
                    "height": target_h,
                    "fps": target_fps,
                    "duration_s": bridge_dur,
                    "frame_count": k_frames,
                    "has_audio": has_audio,
                    "audio_codec": "pcm_s16le" if has_audio else None,
                    "video_codec": "h264",
                    "pix_fmt": "yuv420p",
                }
            )
            new_trim_starts.append(0)
            new_trim_ends.append(0)
            new_joins.append({"transition": "hard_cut", "duration_s": 0.0, "morph_frames": k_frames})
    finally:
        if rife_model is not None:
            rife_model.unload()
            del rife_model
            cleanup_gpu()

    return new_clips, new_metas, new_joins, new_trim_starts, new_trim_ends


def build_stitch_filtergraph(
    metas: list[dict[str, Any]],
    join_specs: list[dict[str, Any]],
    *,
    target_w: int,
    target_h: int,
    target_fps: float,
    include_audio: bool,
    trim_start_frames: list[int],
    trim_end_frames: list[int],
    audio_crossfade_s: float,
    high_bit_depth: bool = False,
) -> tuple[str, str, str | None]:
    """Builds an FFmpeg `-filter_complex` graph normalizing all clips, trimming head/tail seam
    frames, chaining any mix of `hard_cut` and `xfade` transitions with sample-accurate matching
    `acrossfade` audio, and returning `(filter_complex, video_out_label, audio_out_label)`."""
    n = len(metas)
    pix_fmt = "yuv420p10le" if high_bit_depth else "yuv420p"
    filter_parts: list[str] = []
    eff_durs: list[float] = []

    for idx, meta in enumerate(metas):
        src_fps = max(1.0, float(meta.get("fps") or target_fps))
        src_dur = max(0.1, float(meta.get("duration_s") or 1.0))
        src_frames = int(meta.get("frame_count") or 0)
        if src_frames <= 0:
            src_frames = max(2, int(round(src_dur * src_fps)))

        t_start = max(0, min(trim_start_frames[idx], max(0, src_frames - 2)))
        t_end = max(0, min(trim_end_frames[idx], max(0, src_frames - t_start - 2)))
        start_s = float(t_start) / src_fps
        end_s = max(start_s + (2.0 / src_fps), src_dur - (float(t_end) / src_fps))
        eff_dur = max(0.08, end_s - start_s)
        eff_durs.append(eff_dur)

        v_chain: list[str] = []
        if t_start > 0 or t_end > 0:
            v_chain.append(f"trim=start={start_s:.6f}:end={end_s:.6f}")
        v_chain.append("setpts=PTS-STARTPTS")
        v_chain.append(
            f"scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,"
            f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2,setsar=1"
        )
        v_chain.append(f"format={pix_fmt}")
        v_chain.append(f"fps={target_fps:.6f}")
        filter_parts.append(f"[{idx}:v]{','.join(v_chain)}[v{idx}]")

        if include_audio:
            has_aud = bool(meta.get("has_audio", False))
            if has_aud:
                a_chain: list[str] = []
                if t_start > 0 or t_end > 0:
                    a_chain.append(f"atrim=start={start_s:.6f}:end={end_s:.6f}")
                else:
                    a_chain.append(f"atrim=start=0:end={eff_dur:.6f}")
                a_chain.append("asetpts=PTS-STARTPTS")
                a_chain.append("aformat=sample_rates=48000:channel_layouts=stereo")
                # Micro de-click fades on hard-cut audio boundaries when requested
                if audio_crossfade_s > 1e-4:
                    declick = min(audio_crossfade_s * 0.5, 0.15, eff_dur * 0.25)
                    if idx > 0 and join_specs[idx - 1]["transition"] == "hard_cut":
                        a_chain.append(f"afade=t=in:st=0:d={declick:.4f}")
                    if idx < n - 1 and join_specs[idx]["transition"] == "hard_cut":
                        st_out = max(0.0, eff_dur - declick)
                        a_chain.append(f"afade=t=out:st={st_out:.4f}:d={declick:.4f}")
                filter_parts.append(f"[{idx}:a]{','.join(a_chain)}[a{idx}]")
            else:
                filter_parts.append(
                    f"anullsrc=channel_layout=stereo:sample_rate=48000,"
                    f"atrim=0:{eff_dur:.6f},asetpts=PTS-STARTPTS[a{idx}]"
                )

    if n == 1:
        return ";".join(filter_parts), "[v0]", ("[a0]" if include_audio else None)

    cur_v = "[v0]"
    cur_a = "[a0]" if include_audio else None
    cur_dur = eff_durs[0]

    for i in range(n - 1):
        spec = join_specs[i]
        kind = spec["transition"]
        xfade_name = XFADE_TRANSITION_MAP.get(kind)
        next_v = f"[v{i + 1}]"
        next_a = f"[a{i + 1}]"
        next_dur = eff_durs[i + 1]
        out_v = f"[vm{i}]"
        out_a = f"[am{i}]"

        if xfade_name is None or xfade_name == "__rife_morph__":
            filter_parts.append(
                f"{cur_v}{next_v}concat=n=2:v=1:a=0,fps={target_fps:.6f}{out_v}"
            )
            if include_audio and cur_a is not None:
                filter_parts.append(f"{cur_a}{next_a}concat=n=2:v=0:a=1{out_a}")
                cur_a = out_a
            cur_dur += next_dur
        else:
            req_d = float(spec.get("duration_s", 0.35))
            # Clamp overlap safely so short clips never produce negative offsets
            max_safe = min(cur_dur * 0.45, next_dur * 0.45)
            d = max(0.04, min(req_d, max_safe))
            if max_safe < 0.04:
                # Clip too short for overlap transition -> clean hard cut fallback
                filter_parts.append(
                    f"{cur_v}{next_v}concat=n=2:v=1:a=0,fps={target_fps:.6f}{out_v}"
                )
                if include_audio and cur_a is not None:
                    filter_parts.append(f"{cur_a}{next_a}concat=n=2:v=0:a=1{out_a}")
                    cur_a = out_a
                cur_dur += next_dur
            else:
                offset = max(0.0, cur_dur - d)
                filter_parts.append(
                    f"{cur_v}{next_v}xfade=transition={xfade_name}:duration={d:.4f}:offset={offset:.4f},"
                    f"fps={target_fps:.6f}{out_v}"
                )
                if include_audio and cur_a is not None:
                    filter_parts.append(
                        f"{cur_a}{next_a}acrossfade=d={d:.4f}:c1=tri:c2=tri{out_a}"
                    )
                    cur_a = out_a
                cur_dur = cur_dur + next_dur - d
        cur_v = out_v

    return ";".join(filter_parts), cur_v, cur_a


def stitch_video_clips(
    clips: list[Path],
    out_path: Path,
    concat_cfg: dict[str, Any] | None,
    *,
    system: dict[str, Any] | None = None,
    is_cancelled: Callable[[], bool],
    on_progress: Callable[[int, int, str], None],
    job_id: int = 0,
    lossless_intermediate: bool = False,
) -> Path:
    """Stitches `clips` into `out_path` with lossless stream-copy when matching, or normalized
    FFmpeg `xfade`/`acrossfade` transitions, AI seam trimming, duplicate bridge-frame dedup,
    optional RIFE optical-flow morphing, and high-quality codec-preserving encoding."""
    if not clips:
        raise ValueError("video stitching requires at least one video clip")
    for clip in clips:
        if not clip.is_file():
            raise FileNotFoundError(f"missing input clip: {clip}")
    if is_cancelled():
        raise CancelledError("cancelled before video stitching")

    cfg = dict(concat_cfg or {})
    enc_cfg = dict(cfg.get("encoding") or {}) if isinstance(cfg.get("encoding"), dict) else {}
    if not lossless_intermediate:
        validate_codec_output_extension(enc_cfg, out_path)

    ffmpeg_bin = resolve_ffmpeg_bin()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    metas = [probe_video_metadata(c) for c in clips]

    def _emit_status(msg: str) -> None:
        emit_event({"id": job_id, "event": "status", "message": msg})

    # Fast path: single clip with no trims/FPS override/strip -> direct copy
    if (
        len(clips) == 1
        and can_lossless_stream_copy(clips, metas, cfg, out_path)
        and not lossless_intermediate
    ):
        tmp_out = atomic_temp_path(out_path, "concattmp")
        try:
            on_progress(1, 2, "Copying single video clip losslessly...")
            _run_cancellable_cmd(
                [
                    ffmpeg_bin,
                    "-y",
                    "-nostdin",
                    "-hide_banner",
                    "-v",
                    "error",
                    "-i",
                    str(clips[0]),
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(tmp_out),
                ],
                is_cancelled,
                "ffmpeg single-clip copy",
            )
            os.replace(tmp_out, out_path)
            on_progress(2, 2, "Copied 1 clip losslessly")
            return out_path
        finally:
            if tmp_out.exists():
                try:
                    tmp_out.unlink()
                except OSError:
                    pass

    # Fast path: lossless multi-clip stream copy when all streams match and no transitions/trims
    if not lossless_intermediate and can_lossless_stream_copy(clips, metas, cfg, out_path):
        tmp_out = atomic_temp_path(out_path, "concattmp")
        concat_list = out_path.with_name(f".{out_path.stem}.concat.txt")
        try:
            on_progress(1, 2, f"Concatenating {len(clips)} matching clips losslessly...")
            with open(concat_list, "w", encoding="utf-8") as fh:
                for clip in clips:
                    escaped = clip.resolve().as_posix().replace("'", "'\\''")
                    fh.write(f"file '{escaped}'\n")
            _run_cancellable_cmd(
                [
                    ffmpeg_bin,
                    "-y",
                    "-nostdin",
                    "-hide_banner",
                    "-v",
                    "error",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(concat_list),
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(tmp_out),
                ],
                is_cancelled,
                "ffmpeg lossless concat",
            )
            os.replace(tmp_out, out_path)
            on_progress(2, 2, f"Concatenated {len(clips)} clips losslessly")
            return out_path
        finally:
            for p in (concat_list, tmp_out):
                if p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass

    # Full normalized / transition stitching path
    target_w = int(metas[0].get("width") or 1280)
    target_h = int(metas[0].get("height") or 720)
    target_w = max(16, (target_w // 2) * 2)
    target_h = max(16, (target_h // 2) * 2)
    target_fps = (
        float(cfg["target_fps"])
        if cfg.get("target_fps") is not None
        else float(metas[0].get("fps") or 24.0)
    )
    target_fps = max(1.0, min(120.0, target_fps))

    audio_mode = normalize_post_process_key(enc_cfg.get("audio_mode"), "keep_original")
    any_audio = any(bool(m.get("has_audio", False)) for m in metas)
    include_audio = any_audio and audio_mode != "strip_audio"

    base_trim_start = max(0, min(24, int(cfg.get("trim_start_frames", 0))))
    base_trim_end = max(0, min(24, int(cfg.get("trim_end_frames", 0))))
    # Apply internal join trims only to seam boundaries (preserve Clip 1 start & last clip end)
    trim_starts = [0 if i == 0 else base_trim_start for i in range(len(clips))]
    trim_ends = [0 if i == len(clips) - 1 else base_trim_end for i in range(len(clips))]

    if bool(cfg.get("drop_duplicate_bridge_frame", False)) and len(clips) >= 2:
        on_progress(1, 3, "Checking clip joins for duplicate AI bridge frames...")
        extra_head = detect_duplicate_bridge_frames(
            ffmpeg_bin, clips, metas, base_trim_start, base_trim_end
        )
        for i in range(len(clips)):
            trim_starts[i] += extra_head[i]

    join_specs = resolve_join_specs(len(clips), cfg)
    audio_xfade_s = max(0.0, min(3.0, float(cfg.get("audio_crossfade_s", 0.0))))

    codec_key = normalize_post_process_key(enc_cfg.get("codec"), "h264")
    high_bit_depth = bool(enc_cfg.get("bit_depth_10bit", False)) or codec_key == "prores_422_hq"

    tmp_out = atomic_temp_path(out_path, "concattmp")
    try:
        with tempfile.TemporaryDirectory(prefix="ligma-stitch-") as tmp_dir_str:
            work_dir = Path(tmp_dir_str)
            work_clips, work_metas, work_joins, work_tstarts, work_tends = (
                _synthesize_rife_morph_bridges(
                    ffmpeg_bin,
                    clips,
                    metas,
                    join_specs,
                    target_w=target_w,
                    target_h=target_h,
                    target_fps=target_fps,
                    has_audio=include_audio,
                    trim_start_frames=trim_starts,
                    trim_end_frames=trim_ends,
                    system=system or {},
                    work_dir=work_dir,
                    is_cancelled=is_cancelled,
                    on_status=_emit_status,
                )
            )

            on_progress(2, 3, f"Stitching {len(clips)} clips with FFmpeg...")
            filter_complex, v_out, a_out = build_stitch_filtergraph(
                work_metas,
                work_joins,
                target_w=target_w,
                target_h=target_h,
                target_fps=target_fps,
                include_audio=include_audio,
                trim_start_frames=work_tstarts,
                trim_end_frames=work_tends,
                audio_crossfade_s=audio_xfade_s,
                high_bit_depth=high_bit_depth,
            )

            # Tag BT.709 color space cleanly on final stitched video output
            bt709_label = "[vfinal]"
            filter_complex = f"{filter_complex};{v_out}{build_bt709_format_filter()}{bt709_label}"

            cmd: list[str] = [
                ffmpeg_bin,
                "-y",
                "-nostdin",
                "-hide_banner",
                "-nostats",
                "-v",
                "error",
            ]
            for clip in work_clips:
                cmd += ["-i", str(clip)]
            cmd += ["-filter_complex", filter_complex, "-map", bt709_label]
            if a_out is not None:
                cmd += ["-map", a_out]

            if lossless_intermediate:
                pix = "yuv420p10le" if high_bit_depth else "yuv420p"
                cmd += [
                    "-c:v",
                    "libx264",
                    "-crf",
                    "10",
                    "-preset",
                    "ultrafast",
                    "-pix_fmt",
                    pix,
                ]
                if a_out is not None:
                    cmd += ["-c:a", "pcm_s16le"]
            else:
                cmd += build_encoder_args(enc_cfg)
                if a_out is not None:
                    if codec_key == "vp9":
                        cmd += ["-c:a", "libopus", "-b:a", "192k"]
                    elif codec_key == "prores_422_hq":
                        cmd += ["-c:a", "pcm_s16le"]
                    else:
                        cmd += ["-c:a", "aac", "-b:a", "192k"]
                else:
                    cmd += ["-an"]

            cmd.append(str(tmp_out))
            _run_cancellable_cmd(cmd, is_cancelled, "ffmpeg video stitch")
            os.replace(tmp_out, out_path)
            on_progress(3, 3, f"Stitched {len(clips)} clips")
            return out_path
    finally:
        if tmp_out.exists():
            try:
                tmp_out.unlink()
            except OSError:
                pass
