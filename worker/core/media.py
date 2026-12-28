"""Image, video frame, GGUF discovery, and scheduler helpers."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Callable

from .protocol import opt_float, opt_int



_VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}


def load_image_or_video_frame(
    path: Path,
    size: tuple[int, int] | None = None,
    which: str = "last",
) -> Any:
    """Loads an image file directly, or extracts the last (or first) RGB frame if `path` is a video.
    Enables seamless `Video 1 -> Video 2` chaining without PIL.UnidentifiedImageError."""
    from PIL import Image, ImageOps

    if path.suffix.lower() in _VIDEO_EXTENSIONS:
        img = None
        # 1. Try OpenCV (`opencv-python-headless`, installed in .venv)
        try:
            import cv2

            cap = cv2.VideoCapture(str(path))
            try:
                if cap.isOpened():
                    if which == "last":
                        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                        if total > 1:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total - 1))
                    ok, frame = cap.read()
                    if not ok and which == "last":
                        # Fallback sequential read to last decodable frame
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        last_f = None
                        while True:
                            r_ok, f = cap.read()
                            if not r_ok:
                                break
                            last_f = f
                        if last_f is not None:
                            ok, frame = True, last_f
                    if ok and frame is not None:
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        img = Image.fromarray(rgb).convert("RGB")
            finally:
                cap.release()
        except Exception:
            pass

        # 2. Try PyAV (`av`)
        if img is None:
            try:
                import av

                with av.open(str(path)) as container:
                    last_frame = None
                    for frame in container.decode(video=0):
                        last_frame = frame
                        if which == "first":
                            break
                    if last_frame is not None:
                        img = last_frame.to_image().convert("RGB")
            except Exception:
                pass

        # 3. Try imageio
        if img is None:
            try:
                import imageio.v3 as iio

                frames = list(iio.imiter(str(path)))
                if frames:
                    chosen = frames[0] if which == "first" else frames[-1]
                    img = Image.fromarray(chosen).convert("RGB")
            except Exception:
                pass

        if img is None:
            raise RuntimeError(f"Failed to extract {which} frame from video `{path}`")
    else:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            img = im.convert("RGB")
            img.load()

    if size is not None and img.size != size:
        img = img.resize(size, Image.Resampling.LANCZOS)
    return img


def load_reference_image(path: Path, max_dim: int = 768, align: int = 16) -> Any:
    """EXIF-transpose (or extract last frame if video), convert to RGB, cap longest edge to `max_dim`, snap to `align` px."""
    from PIL import Image

    img = load_image_or_video_frame(path, size=None, which="last")
    w, h = img.size
    scale = min(max_dim / max(w, h), 1.0) if max_dim > 0 else 1.0
    new_w = max(align, (int(w * scale) // align) * align)
    new_h = max(align, (int(h * scale) // align) * align)
    if (new_w, new_h) != (w, h):
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    return img


def save_generated_images(images: list[Any], out_path: Path, tuning: dict[str, Any]) -> list[Path]:
    """Saves 1 or N generated images (honoring `resize_output`), writing extra batch images
    to `<stem>_b2<ext>`, `<stem>_b3<ext>`, ... so `Num Images > 1` never discards results."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for idx, raw_img in enumerate(images):
        img = maybe_resize_output(raw_img.convert("RGB"), tuning)
        if hasattr(img, "getextrema"):
            try:
                extrema = img.getextrema()
                if extrema and all(isinstance(pair, tuple) and pair[1] == 0 for pair in extrema):
                    sys.stderr.write(
                        "[ligma-worker] warning: generated image is completely black (all pixels 0). "
                        "This usually indicates NaN/Inf overflow during denoising or VAE decode — "
                        "verify `bfloat16` precision, try lowering stacked LoRA strengths, or test LoRAs individually.\n"
                    )
            except Exception:
                pass
        if idx == 0:
            target = out_path
        else:
            target = out_path.with_name(f"{out_path.stem}_b{idx + 1}{out_path.suffix or '.png'}")
        img.save(target)
        saved.append(target)
    return saved


def resolve_gguf_source(
    model_id: str,
    gguf_file: str | None,
    default_base_repo: str,
) -> tuple[str | None, str]:
    """Resolves `(local_gguf_path_or_none, base_diffusers_repo)` for GGUF-quantized models.
    When `model_id` is a GGUF-only repo (e.g. `unsloth/Qwen-Image-Edit-2511-GGUF`), resolves
    the concrete cached/downloaded `.gguf` file and maps `base_repo` to the base Diffusers repo."""
    lower = model_id.lower()
    is_gguf_repo = "gguf" in lower
    base_repo = default_base_repo if is_gguf_repo else model_id

    if not gguf_file and not is_gguf_repo:
        return None, base_repo

    # Direct local file path provided
    if gguf_file:
        direct = Path(str(gguf_file))
        if direct.is_file():
            return str(direct), base_repo

    # Search HF hub cache snapshots for `model_id`
    hf_home = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface"))
    snap_root = hf_home / "hub" / f"models--{model_id.replace('/', '--')}" / "snapshots"
    if snap_root.is_dir():
        candidates: list[Path] = []
        for snap in sorted(snap_root.iterdir()):
            if not snap.is_dir():
                continue
            if gguf_file:
                exact = snap / str(gguf_file)
                if exact.is_file():
                    return str(exact), base_repo
            for p in snap.rglob("*.gguf"):
                if "mmproj" not in p.name.lower() and p.is_file():
                    candidates.append(p)
        if gguf_file:
            wanted = Path(str(gguf_file)).name.lower()
            for c in candidates:
                if c.name.lower() == wanted:
                    return str(c), base_repo
        if candidates:
            candidates.sort(key=lambda p: (0 if "q4_k_m" in p.name.lower() else 1, p.name.lower()))
            return str(candidates[0]), base_repo

    if gguf_file:
        try:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(repo_id=model_id, filename=str(gguf_file))
            return str(downloaded), base_repo
        except Exception:
            return str(gguf_file), base_repo

    return None, base_repo


def trim_audio_leading_frame(audio_arr: Any, sample_rate: int, fps: float) -> Any:
    """Slices one video frame (`round(sample_rate / fps)` samples) off the start of a waveform
    when `drop_first_frame=True`, preserving synchronized built-in audio on multi-clip continuations."""
    if sample_rate <= 0 or fps <= 0:
        return audio_arr
    trim = max(1, int(round(float(sample_rate) / float(fps))))
    if getattr(audio_arr, "ndim", 1) == 1:
        return audio_arr[trim:] if audio_arr.shape[0] > trim else audio_arr
    if getattr(audio_arr, "ndim", 1) == 2:
        # Handle both (samples, channels) and (channels, samples)
        if audio_arr.shape[0] <= 8 and audio_arr.shape[1] > audio_arr.shape[0]:
            return audio_arr[:, trim:] if audio_arr.shape[1] > trim else audio_arr
        return audio_arr[trim:, :] if audio_arr.shape[0] > trim else audio_arr
    return audio_arr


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


def inputs_by_role(project_root: Path, resolved_inputs: list[dict[str, Any]], role: str) -> list[Path]:
    paths: list[Path] = []
    anchors: list[Path] = []
    for entry in resolved_inputs:
        entry_role = entry.get("role")
        if entry_role == role:
            paths.append(project_root / str(entry["path"]))
        elif role == "reference" and entry_role == "anchor":
            anchors.append(project_root / str(entry["path"]))
    if anchors:
        paths.extend(anchors)
    return paths


def maybe_resize_output(img: Any, tuning: dict[str, Any]) -> Any:
    resize_out = tuning.get("resize_output")
    if isinstance(resize_out, list) and len(resize_out) == 2:
        rw, rh = int(resize_out[0]), int(resize_out[1])
        if img.size != (rw, rh):
            from PIL import Image

            return img.resize((rw, rh), Image.Resampling.LANCZOS)
    return img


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

