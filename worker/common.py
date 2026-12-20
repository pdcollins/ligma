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
