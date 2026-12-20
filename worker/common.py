"""Shared utilities for the ligma local Python diffusion worker.

Note: call `configure_cuda_env(system)` before importing `torch` so
`PYTORCH_CUDA_ALLOC_CONF` takes effect on process startup.
"""

from __future__ import annotations

import gc
import json
import os
import sys
from pathlib import Path
from typing import Any


class CancelledError(RuntimeError):
    """Raised cooperatively inside step callbacks when the user cancels a run."""


def emit_event(payload: dict[str, Any]) -> None:
    """Write a single JSONL event line to stdout and flush immediately."""
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def configure_cuda_env(system: dict[str, Any]) -> None:
    alloc_conf = system.get("cuda_alloc_conf")
    if alloc_conf:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", str(alloc_conf))


def configure_torch_runtime(torch_mod: Any, system: dict[str, Any], device: str) -> None:
    if device == "cuda" and torch_mod.cuda.is_available():
        allow_tf32 = bool(system.get("allow_tf32", True))
        torch_mod.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch_mod.backends.cudnn.allow_tf32 = allow_tf32
        frac = system.get("cuda_memory_fraction")
        if isinstance(frac, (int, float)) and 0.1 <= float(frac) <= 1.0:
            try:
                torch_mod.cuda.set_per_process_memory_fraction(float(frac), 0)
            except Exception as exc:  # pragma: no cover
                sys.stderr.write(f"[ligma-worker] memory fraction note: {exc}\n")


def pick_device(torch_mod: Any, system: dict[str, Any]) -> str:
    requested = str(system.get("device", "auto")).lower()
    if requested != "auto":
        return requested
    if torch_mod.cuda.is_available():
        return "cuda"
    if hasattr(torch_mod.backends, "mps") and torch_mod.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_dtype(torch_mod: Any, system: dict[str, Any], device: str) -> Any:
    name = str(system.get("dtype", "bfloat16")).lower()
    if name == "float32":
        return torch_mod.float32
    if name == "float16":
        return torch_mod.float16
    if device == "cpu":
        return torch_mod.float32
    return torch_mod.bfloat16


def apply_vae_memory_opts(pipe: Any, system: dict[str, Any]) -> None:
    vae = getattr(pipe, "vae", None)
    if vae is None:
        return
    if system.get("vae_tiling", True) and hasattr(vae, "enable_tiling"):
        vae.enable_tiling()
    if system.get("vae_slicing", True) and hasattr(vae, "enable_slicing"):
        vae.enable_slicing()


def apply_offload(pipe: Any, torch_mod: Any, system: dict[str, Any], device: str) -> None:
    mode = str(system.get("offload_mode", "sequential_cpu")).lower()
    if device != "cuda":
        pipe.to(device)
        return
    if mode == "none":
        pipe.to("cuda")
    elif mode == "model_cpu":
        pipe.enable_model_cpu_offload()
    elif mode == "group_leaf":
        pipe.enable_group_offload(
            onload_device=torch_mod.device("cuda"),
            offload_device=torch_mod.device("cpu"),
            offload_type="leaf_level",
            non_blocking=bool(system.get("group_offload_non_blocking", True)),
            use_stream=bool(system.get("group_offload_use_stream", False)),
        )
    else:
        pipe.enable_sequential_cpu_offload()


def cleanup_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
    except ImportError:
        pass


def load_reference_image(path: Path, max_dim: int = 768, align: int = 16) -> Any:
    """EXIF-transpose, convert to RGB, cap longest edge to `max_dim`, snap to `align` px."""
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        img = im.convert("RGB")
        img.load()
    w, h = img.size
    scale = min(max_dim / max(w, h), 1.0) if max_dim > 0 else 1.0
    new_w = max(align, (int(w * scale) // align) * align)
    new_h = max(align, (int(h * scale) // align) * align)
    if (new_w, new_h) != (w, h):
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    return img


def to_uint8_pil(frame: Any) -> Any:
    import numpy as np
    from PIL import Image

    if isinstance(frame, Image.Image):
        return frame.convert("RGB")
    arr = np.asarray(frame)
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr).convert("RGB")


def resolve_prompt_text(project_root: Path, item: dict[str, Any]) -> str:
    prompt_file = item.get("prompt_file")
    if prompt_file:
        p = project_root / prompt_file
        if p.is_file():
            base = p.read_text(encoding="utf-8").strip()
        else:
            base = str(item.get("prompt", "")).strip()
    else:
        base = str(item.get("prompt", "")).strip()

    if item.get("_using_expanded_prompt"):
        return base

    descs = item.get("input_descriptions") or []
    parts = [str(d).strip() for d in descs if isinstance(d, str) and str(d).strip()]
    if base:
        parts.append(base)
    return "\n\n".join(parts)


def inputs_by_role(project_root: Path, resolved_inputs: list[dict[str, Any]], role: str) -> list[Path]:
    paths: list[Path] = []
    for entry in resolved_inputs:
        if entry.get("role") == role:
            paths.append(project_root / str(entry["path"]))
    return paths


def maybe_resize_output(img: Any, tuning: dict[str, Any]) -> Any:
    from PIL import Image

    resize_out = tuning.get("resize_output")
    if isinstance(resize_out, list) and len(resize_out) == 2:
        rw, rh = int(resize_out[0]), int(resize_out[1])
        if img.size != (rw, rh):
            return img.resize((rw, rh), Image.Resampling.LANCZOS)
    return img


def maybe_load_lora(pipe: Any, tuning: dict[str, Any]) -> None:
    lora_weights = tuning.get("lora_weights")
    if lora_weights:
        pipe.load_lora_weights(str(lora_weights))


def apply_classic_scheduler(pipe: Any, scheduler_name: str | None) -> None:
    if not scheduler_name:
        return
    name = scheduler_name.strip().lower()
    if name in ("", "default"):
        return
    if name == "euler_a":
        from diffusers import EulerAncestralDiscreteScheduler

        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    elif name == "dpmpp_2m":
        from diffusers import DPMSolverMultistepScheduler

        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config, use_karras_sigmas=True
        )
    elif name == "unipc":
        from diffusers import UniPCMultistepScheduler

        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    elif name == "euler":
        from diffusers import EulerDiscreteScheduler

        pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)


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
                capture_output=True,
                text=True,
                check=False,
                timeout=15,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                info = json.loads(proc.stdout)
                streams = info.get("streams") or []
                v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
                has_audio = any(s.get("codec_type") == "audio" for s in streams)
                fps = fallback_fps
                frame_count = fallback_frames
                duration_s = None
                if v_stream:
                    rfr = str(v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate") or "")
                    if "/" in rfr:
                        num, den = rfr.split("/", 1)
                        if float(den) > 0 and float(num) > 0:
                            fps = float(num) / float(den)
                    if v_stream.get("nb_frames") and str(v_stream["nb_frames"]).isdigit():
                        frame_count = int(v_stream["nb_frames"])
                    if v_stream.get("duration"):
                        try:
                            duration_s = float(v_stream["duration"])
                        except ValueError:
                            pass
                fmt_dur = (info.get("format") or {}).get("duration")
                if duration_s is None and fmt_dur is not None:
                    try:
                        duration_s = float(fmt_dur)
                    except ValueError:
                        pass
                if duration_s is not None and duration_s > 0.05:
                    return {
                        "duration_s": float(duration_s),
                        "fps": float(fps),
                        "frame_count": int(frame_count),
                        "has_audio": bool(has_audio),
                    }
        except Exception:
            pass

    return {
        "duration_s": float(fallback_dur),
        "fps": float(fallback_fps),
        "frame_count": int(fallback_frames),
        "has_audio": False,
    }


def resolve_audio_prompt_text(item: dict[str, Any], audio_cfg: dict[str, Any]) -> str:
    """Resolves the effective audio prompt, honoring `expand_prompt` + `expanded_prompt` and
    audio reference descriptions, falling back to parent video prompt if audio prompt is blank."""
    if audio_cfg.get("expand_prompt"):
        expanded = audio_cfg.get("expanded_prompt")
        if isinstance(expanded, str) and expanded.strip():
            return expanded.strip()

    descs = audio_cfg.get("input_descriptions") or []
    parts = [str(d).strip() for d in descs if isinstance(d, str) and str(d).strip()]
    base = str(audio_cfg.get("prompt", "")).strip()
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
    if isinstance(override, (int, float)) and float(override) > 0.2:
        return float(override)
    return max(0.5, float(video_meta.get("duration_s") or 5.0))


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
        capture_output=True,
        check=True,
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
    cmd = [ffmpeg_bin, "-y", "-i", str(video_path), "-i", str(audio_path)]

    if mode == "mix" and video_has_audio:
        a1_filter = f"[1:a]volume={gain:.2f}dB[a1]" if abs(gain) > 0.05 else "[1:a]anull[a1]"
        filter_complex = (
            f"[0:a]anull[a0];{a1_filter};"
            "[a0][a1]amix=inputs=2:duration=first:dropout_transition=2[aout]"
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
        if abs(gain) > 0.05:
            cmd += ["-af", f"volume={gain:.2f}dB"]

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


def mux_video_and_audio(
    video_path: Path,
    audio_path: Path,
    out_path: Path,
    mix_mode: str = "replace",
    gain_db: float = 0.0,
    video_has_audio: bool = False,
) -> Path:
    """Merges `video_path` and `audio_path` into `out_path` via FFmpeg without re-encoding video."""
    import subprocess

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = resolve_ffmpeg_bin()
    cmd = build_mux_command(
        ffmpeg_bin=ffmpeg_bin,
        video_path=video_path,
        audio_path=audio_path,
        out_path=out_path,
        mix_mode=mix_mode,
        gain_db=gain_db,
        video_has_audio=video_has_audio,
    )
    proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg audio/video merge failed (exit {proc.returncode}): {proc.stderr.strip()}"
        )
    return out_path
