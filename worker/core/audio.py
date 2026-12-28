"""FFmpeg/FFprobe metadata probing, WAV I/O, muxing, and standalone audio helpers."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

from .protocol import CancelledError, opt_float, opt_int
from .subprocess_utils import NO_WINDOW_FLAGS

def resolve_ffmpeg_bin() -> str:
    import shutil

    sys_bin = shutil.which("ffmpeg")
    if sys_bin:
        return sys_bin
    try:
        import imageio_ffmpeg

        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        return "ffmpeg"


def resolve_ffprobe_bin() -> str | None:
    import shutil

    return shutil.which("ffprobe")


def probe_video_metadata(video_path: Path, item_tuning: dict[str, Any] | None = None) -> dict[str, Any]:
    """Probes `(duration_s, fps, frame_count, has_audio)` directly from a rendered video file,
    falling back gracefully to tuning metadata if ffprobe/cv2 are unavailable (e.g. mock stubs)."""
    import subprocess

    tuning = item_tuning or {}
    fallback_fps = float(tuning.get("fps") or 24.0)
    fallback_frames = int(tuning.get("num_frames") or 121)
    if tuning.get("drop_first_frame") and fallback_frames > 1:
        fallback_frames -= 1
    fallback_dur = max(0.5, fallback_frames / max(fallback_fps, 1.0))

    ffprobe = resolve_ffprobe_bin()
    is_mock_stub = False
    if video_path.is_file():
        try:
            with open(video_path, "rb") as fh:
                is_mock_stub = fh.read(17).startswith(b"ligma-mock-video:")
        except OSError:
            pass
    if ffprobe and video_path.is_file() and not is_mock_stub:
        try:
            proc = subprocess.run(
                [
                    ffprobe,
                    "-v",
                    "error",
                    "-print_format",
                    "json",
                    "-show_format",
                    "-show_streams",
                    str(video_path),
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=False,
                timeout=15,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if proc.returncode == 0 and proc.stdout.strip():
                info = json.loads(proc.stdout)
                streams = info.get("streams") or []
                v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
                a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
                has_audio = a_stream is not None
                audio_codec = (
                    str(a_stream.get("codec_name")).lower()
                    if a_stream and a_stream.get("codec_name")
                    else None
                )
                audio_sample_rate = (
                    int(a_stream["sample_rate"])
                    if a_stream and str(a_stream.get("sample_rate", "")).isdigit()
                    else None
                )
                audio_channels = (
                    int(a_stream["channels"])
                    if a_stream and str(a_stream.get("channels", "")).isdigit()
                    else None
                )
                video_codec = (
                    str(v_stream.get("codec_name")).lower()
                    if v_stream and v_stream.get("codec_name")
                    else None
                )
                pix_fmt = (
                    str(v_stream.get("pix_fmt")).lower()
                    if v_stream and v_stream.get("pix_fmt")
                    else None
                )
                fps = fallback_fps
                fps_rational: str | None = None
                frame_count = fallback_frames
                duration_s = None
                width: int | None = None
                height: int | None = None
                rotation = 0
                if v_stream:
                    rfr = str(v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate") or "")
                    if "/" in rfr:
                        num, den = rfr.split("/", 1)
                        if float(den) > 0 and float(num) > 0:
                            fps = float(num) / float(den)
                            fps_rational = f"{int(round(float(num)))}/{int(round(float(den)))}"
                    if v_stream.get("nb_frames") and str(v_stream["nb_frames"]).isdigit():
                        frame_count = int(v_stream["nb_frames"])
                    if v_stream.get("duration"):
                        try:
                            duration_s = float(v_stream["duration"])
                        except ValueError:
                            pass
                    if v_stream.get("width") and v_stream.get("height"):
                        width = int(v_stream["width"])
                        height = int(v_stream["height"])
                    # Rotation from tags or displaymatrix side data
                    tags = v_stream.get("tags") or {}
                    if "rotate" in tags:
                        try:
                            rotation = int(round(float(tags["rotate"])))
                        except (ValueError, TypeError):
                            pass
                    for sd in v_stream.get("side_data_list") or []:
                        if isinstance(sd, dict) and "rotation" in sd:
                            try:
                                rotation = int(round(float(sd["rotation"])))
                                break
                            except (ValueError, TypeError):
                                pass
                    if width and height and abs(rotation) % 180 == 90:
                        width, height = height, width
                fmt_dur = (info.get("format") or {}).get("duration")
                if duration_s is None and fmt_dur is not None:
                    try:
                        duration_s = float(fmt_dur)
                    except ValueError:
                        pass
                if duration_s is not None and duration_s > 0.05:
                    out: dict[str, Any] = {
                        "duration_s": float(duration_s),
                        "fps": float(fps),
                        "fps_rational": fps_rational or f"{int(round(fps * 1000))}/1000",
                        "frame_count": int(frame_count),
                        "has_audio": bool(has_audio),
                        "audio_codec": audio_codec,
                        "audio_sample_rate": audio_sample_rate,
                        "audio_channels": audio_channels,
                        "video_codec": video_codec,
                        "pix_fmt": pix_fmt,
                        "rotation": int(rotation),
                    }
                    if width and height:
                        out["width"] = width
                        out["height"] = height
                    return out
        except Exception:
            pass

    # Fallback 1: PyAV (`av`, bundled in .venv) — accurately detects audio streams & duration
    # even when system `ffprobe` is not installed (e.g. Windows / macOS / minimal Linux).
    if video_path.is_file() and not is_mock_stub:
        try:
            import av

            with av.open(str(video_path)) as container:
                has_audio = len(container.streams.audio) > 0
                audio_codec = None
                if has_audio:
                    try:
                        ac = container.streams.audio[0].codec_context.name
                        if ac:
                            audio_codec = str(ac).lower()
                    except Exception:
                        pass
                fps = fallback_fps
                fps_rational = None
                frame_count = fallback_frames
                duration_s = None
                width = None
                height = None
                rotation = 0
                if container.streams.video:
                    vs = container.streams.video[0]
                    cctx = getattr(vs, "codec_context", None)
                    if cctx is not None and getattr(cctx, "width", 0) and getattr(cctx, "height", 0):
                        width = int(cctx.width)
                        height = int(cctx.height)
                    elif getattr(vs, "width", 0) and getattr(vs, "height", 0):
                        width = int(vs.width)
                        height = int(vs.height)
                    if vs.average_rate:
                        fps = float(vs.average_rate)
                        fps_rational = f"{vs.average_rate.numerator}/{vs.average_rate.denominator}"
                    if vs.frames and vs.frames > 0:
                        frame_count = int(vs.frames)
                    if vs.duration is not None and vs.time_base is not None:
                        duration_s = float(vs.duration * vs.time_base)
                    try:
                        rot_meta = (vs.metadata or {}).get("rotate")
                        if rot_meta is not None:
                            rotation = int(round(float(rot_meta)))
                    except (ValueError, TypeError):
                        pass
                    if width and height and abs(rotation) % 180 == 90:
                        width, height = height, width
                if duration_s is None and container.duration is not None:
                    duration_s = float(container.duration) / 1_000_000.0
                if duration_s is not None and duration_s > 0.05:
                    out = {
                        "duration_s": float(duration_s),
                        "fps": float(fps),
                        "fps_rational": fps_rational or f"{int(round(fps * 1000))}/1000",
                        "frame_count": int(frame_count),
                        "has_audio": bool(has_audio),
                        "audio_codec": audio_codec,
                        "rotation": int(rotation),
                    }
                    if width and height:
                        out["width"] = width
                        out["height"] = height
                    return out
        except Exception:
            pass

        # Fallback 2: `ffmpeg -i` stderr probe (uses bundled `imageio-ffmpeg` binary).
        try:
            ffmpeg_bin = resolve_ffmpeg_bin()
            proc = subprocess.run(
                [ffmpeg_bin, "-nostdin", "-hide_banner", "-i", str(video_path)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=False,
                timeout=15,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            stderr = proc.stderr or ""
            audio_match = re.search(r"Audio:\s*([a-zA-Z0-9_]+)", stderr)
            has_audio = audio_match is not None
            audio_codec = audio_match.group(1).lower() if audio_match else None
            dur_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
            fps_match = re.search(r"(\d+(?:\.\d+)?)\s*fps", stderr)
            dim_match = re.search(r"Video:.*?,\s*(\d{2,5})x(\d{2,5})\b", stderr)
            rot_match = re.search(r"rotation of\s*(-?\d+(?:\.\d+)?)\s*degrees|rotate\s*:\s*(-?\d+)", stderr)
            rotation = 0
            if rot_match:
                raw_rot = rot_match.group(1) or rot_match.group(2)
                try:
                    rotation = int(round(float(raw_rot)))
                except (ValueError, TypeError):
                    pass
            width = int(dim_match.group(1)) if dim_match else None
            height = int(dim_match.group(2)) if dim_match else None
            if width and height and abs(rotation) % 180 == 90:
                width, height = height, width
            if dur_match:
                h, m, s = (
                    int(dur_match.group(1)),
                    int(dur_match.group(2)),
                    float(dur_match.group(3)),
                )
                duration_s = h * 3600.0 + m * 60.0 + s
                fps = float(fps_match.group(1)) if fps_match else fallback_fps
                if duration_s > 0.05:
                    out = {
                        "duration_s": float(duration_s),
                        "fps": float(fps),
                        "fps_rational": f"{int(round(fps * 1000))}/1000",
                        "frame_count": max(1, int(round(duration_s * fps))),
                        "has_audio": bool(has_audio),
                        "audio_codec": audio_codec,
                        "rotation": int(rotation),
                    }
                    if width and height:
                        out["width"] = width
                        out["height"] = height
                    return out
        except Exception:
            pass

    return {
        "duration_s": float(fallback_dur),
        "fps": float(fallback_fps),
        "fps_rational": f"{int(round(fallback_fps * 1000))}/1000",
        "frame_count": int(fallback_frames),
        "has_audio": False,
        "audio_codec": None,
        "rotation": 0,
    }


def run_standalone_audio_item(
    run_audio_fn: Callable[..., Path],
    pipe: Any,
    project_root: Path,
    item: dict[str, Any],
    resolved_inputs: list[dict[str, Any]],
    system: dict[str, Any],
    is_cancelled: Callable[[], bool],
    on_progress: Callable[[int, int, str], None],
) -> Path:
    """Shared `run_item` wrapper for standalone `audio_generate` adapters."""
    audio_cfg, video_path, video_meta = resolve_standalone_audio_context(
        project_root, item, resolved_inputs
    )
    out_path = project_root / str(item["output_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return run_audio_fn(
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


def resolve_audio_prompt_text(
    item: dict[str, Any],
    audio_cfg: dict[str, Any],
    project_root: Path | None = None,
) -> str:
    """Resolves the effective audio prompt, honoring `expand_prompt` + `expanded_prompt` and
    audio reference descriptions, falling back to parent video prompt if audio prompt is blank."""
    if audio_cfg.get("expand_prompt"):
        expanded = audio_cfg.get("expanded_prompt")
        if isinstance(expanded, str) and expanded.strip():
            return expanded.strip()

    descs = audio_cfg.get("input_descriptions") or []
    parts = [str(d).strip() for d in descs if isinstance(d, str) and str(d).strip()]
    base = str(audio_cfg.get("prompt", "")).strip()
    if not base and audio_cfg.get("prompt_file"):
        raw_pf = str(audio_cfg["prompt_file"]).strip()
        pf: Path | None = None
        if project_root is not None:
            from ..postprocess.models import resolve_safe_project_file

            try:
                pf = resolve_safe_project_file(project_root, raw_pf)
            except ValueError:
                pf = None
        else:
            pf = Path(raw_pf)
        if pf is not None and pf.is_file():
            try:
                base = pf.read_text(encoding="utf-8").strip()
            except OSError:
                pass
    if base:
        parts.append(base)
    if parts:
        return "\n\n".join(parts)
    return str(item.get("prompt", "")).strip()


def resolve_audio_negative_prompt(audio_cfg: dict[str, Any]) -> str:
    if audio_cfg.get("expand_prompt") and audio_cfg.get("expand_negative_prompt", True):
        expanded_neg = audio_cfg.get("expanded_negative_prompt")
        if isinstance(expanded_neg, str) and expanded_neg.strip():
            return expanded_neg.strip()
    return str(audio_cfg.get("negative_prompt", "")).strip()


def target_audio_duration(audio_cfg: dict[str, Any], video_meta: dict[str, Any]) -> float:
    tuning = audio_cfg.get("tuning") or {}
    override = tuning.get("duration_override_s")
    if override is None:
        override = tuning.get("duration_s")
    if isinstance(override, (int, float)) and float(override) > 0.2:
        return float(override)
    return max(0.5, float(video_meta.get("duration_s") or 5.0))


def resolve_standalone_audio_context(
    project_root: Path,
    item: dict[str, Any],
    resolved_inputs: list[dict[str, Any]],
) -> tuple[dict[str, Any], Path | None, dict[str, Any]]:
    """Prepares `(audio_cfg, video_path, video_meta)` for standalone `audio_generate` work items,
    auto-detecting any attached video clip input for V2A models while falling back to the user's
    `tuning.duration_s` setting for text-to-audio / music / speech models."""
    is_standalone = str(item.get("kind", "")) == "audio_generate"
    audio_cfg = item if is_standalone else (item.get("audio") or item)
    tuning = audio_cfg.get("tuning") or {}

    video_path: Path | None = None
    for entry in resolved_inputs:
        rel = str(entry.get("path", ""))
        role = str(entry.get("role", ""))
        cand = project_root / rel
        if not cand.is_file():
            continue
        if role == "video_clip" or cand.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm"}:
            video_path = cand
            break

    if video_path is not None:
        video_meta = probe_video_metadata(video_path, tuning)
    else:
        dur = tuning.get("duration_s")
        if dur is None:
            dur = tuning.get("duration_override_s")
        dur_f = float(dur) if isinstance(dur, (int, float)) and float(dur) > 0.2 else 10.0
        video_meta = {"duration_s": dur_f, "fps": 24.0, "has_audio": False}

    return audio_cfg, video_path, video_meta


def save_wav(out_path: Path, audio: Any, sample_rate: int) -> Path:
    """Writes float/int audio array (1D `[T]`, 2D `[C, T]`, or 2D `[T, C]`) to a PCM WAV file."""
    import wave

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sr = max(8000, int(sample_rate))

    if hasattr(audio, "detach"):
        audio = audio.detach().float().cpu().numpy()

    try:
        import numpy as np

        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim == 2 and arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            # Convert channel-first (C, T) -> frames-first (T, C)
            arr = arr.T
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
        arr = np.clip(arr, -1.0, 1.0)
        try:
            import soundfile as sf

            sf.write(str(out_path), arr, sr, subtype="PCM_16")
            return out_path
        except Exception:
            pass

        pcm16 = (arr * 32767.0).astype(np.int16)
        channels = 1 if pcm16.ndim == 1 else pcm16.shape[1]
        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm16.tobytes())
        return out_path
    except ImportError:
        # Pure-Python fallback for environments without numpy (e.g. minimal mock tests)
        import array

        samples = [max(-32767, min(32767, int(float(x) * 32767.0))) for x in audio]
        buf = array.array("h", samples)
        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(buf.tobytes())
        return out_path


def load_reference_audio(path: Path, target_sr: int) -> tuple[Any, int]:
    """Loads an audio reference file as float32 numpy array `(channels, samples)` at `target_sr`."""
    import subprocess
    import numpy as np

    try:
        import soundfile as sf

        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        arr = data.T  # (C, T)
        if sr != target_sr:
            try:
                import torch
                import torchaudio

                t = torch.from_numpy(arr)
                arr = torchaudio.functional.resample(t, sr, target_sr).numpy()
                sr = target_sr
            except Exception:
                # Linear fallback resample via numpy
                n_out = max(1, int(round(arr.shape[1] * (target_sr / float(sr)))))
                x_old = np.linspace(0.0, 1.0, arr.shape[1], endpoint=False)
                x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
                arr = np.stack([np.interp(x_new, x_old, ch) for ch in arr], axis=0).astype(np.float32)
                sr = target_sr
        return arr, sr
    except Exception:
        pass

    # Fallback via ffmpeg decoding any container (mp3/m4a/mp4/ogg/flac) to stereo float32 PCM
    ffmpeg = resolve_ffmpeg_bin()
    proc = subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ac",
            "2",
            "-ar",
            str(target_sr),
            "pipe:1",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=False,
        timeout=60,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if proc.returncode != 0:
        err = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"ffmpeg reference audio decode failed (exit {proc.returncode}): {err[-800:]}"
        )
    raw = np.frombuffer(proc.stdout, dtype=np.float32)
    frames = raw.size // 2
    arr = raw[: frames * 2].reshape(frames, 2).T.copy()
    return arr, target_sr


def build_mux_command(
    ffmpeg_bin: str,
    video_path: Path,
    audio_path: Path,
    out_path: Path,
    mix_mode: str = "replace",
    gain_db: float = 0.0,
    video_has_audio: bool = False,
) -> list[str]:
    """Constructs the exact FFmpeg command to merge a video stream with a generated WAV track."""
    mode = (mix_mode or "replace").strip().lower()
    gain = float(gain_db or 0.0)
    cmd = [ffmpeg_bin, "-nostdin", "-y", "-i", str(video_path), "-i", str(audio_path)]

    if mode == "mix" and video_has_audio:
        a1_filter = f"[1:a]volume={gain:.2f}dB[a1]" if abs(gain) > 0.05 else "[1:a]anull[a1]"
        filter_complex = (
            f"[0:a]anull[a0];{a1_filter};"
            "[a0][a1]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[aout]"
        )
        cmd += [
            "-filter_complex",
            filter_complex,
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
        ]
    else:
        cmd += ["-map", "0:v:0", "-map", "1:a:0"]
        af_parts = [f"volume={gain:.2f}dB"] if abs(gain) > 0.05 else []
        af_parts.append("apad")
        cmd += ["-af", ",".join(af_parts)]

    cmd += [
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        "-shortest",
        str(out_path),
    ]
    return cmd


def atomic_temp_path(out_path: Path, tag: str = "tmp") -> Path:
    """Returns a sibling hidden temporary file path preserving `out_path`'s suffix so
    video encoders/FFmpeg infer the right container format while keeping the final path
    invisible until atomically published via `os.replace`."""
    suffix = out_path.suffix or ".mp4"
    return out_path.with_name(f".{out_path.stem}.{tag}.{os.getpid()}{suffix}")


def export_to_video_atomic(frames: list[Any], out_path: Path, fps: float | int) -> Path:
    """Writes video frames to a hidden sibling temp file and atomically replaces `out_path`
    so the UI can never open a partially-written MP4 missing its trailing `moov` atom."""
    from diffusers.utils import export_to_video

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = atomic_temp_path(out_path, "vidtmp")
    try:
        export_to_video(frames, str(tmp_path), fps=fps)
        os.replace(tmp_path, out_path)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return out_path


def mux_video_and_audio(
    video_path: Path,
    audio_path: Path,
    out_path: Path,
    mix_mode: str = "replace",
    gain_db: float = 0.0,
    video_has_audio: bool = False,
) -> Path:
    """Merges `video_path` and `audio_path` into `out_path` via FFmpeg atomically without
    re-encoding video."""
    import subprocess

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = resolve_ffmpeg_bin()
    tmp_out = atomic_temp_path(out_path, "muxtmp")
    cmd = build_mux_command(
        ffmpeg_bin=ffmpeg_bin,
        video_path=video_path,
        audio_path=audio_path,
        out_path=tmp_out,
        mix_mode=mix_mode,
        gain_db=gain_db,
        video_has_audio=video_has_audio,
    )
    try:
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            timeout=300,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"ffmpeg audio/video merge failed (exit {proc.returncode}): {proc.stderr.strip()}"
            )
        os.replace(tmp_out, out_path)
    except Exception:
        try:
            if tmp_out.exists():
                tmp_out.unlink()
        except OSError:
            pass
        raise
    return out_path
