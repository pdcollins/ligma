"""Modular LoRA training backends for ligma's `+LoRA` work item.

Supports `FLUX.2-klein`, `FLUX.1` (`dev`/`schnell`/`Kontext`), `Z-Image`, `Qwen-Image`, and `SDXL`
(plus `mock/*` for CI/integration tests).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from . import dit_extra, flux1, flux2_klein, sdxl


def detect_trainer_family(model_id: str) -> str | None:
    lower = (model_id or "").strip().lower()
    if not lower:
        return None
    if lower.startswith("mock/"):
        return "mock"
    if "gguf" in lower:
        return None
    if (
        lower.startswith("mlx-community/")
        or lower.startswith("mflux-community/")
        or lower.startswith("argmaxinc/mlx-")
        or "-mlx" in lower
        or "_mlx" in lower
    ):
        return None
    if ("flux.2" in lower or "flux2" in lower or "flux-2" in lower) and "klein" in lower:
        return "flux2_klein"
    if (
        "flux.2" not in lower
        and "flux2" not in lower
        and "flux-2" not in lower
        and (
            "flux.1" in lower
            or "flux1" in lower
            or "flux-1" in lower
            or "kontext" in lower
            or "/flux-" in lower
        )
    ):
        return "flux1"
    if "z-image" in lower or "z_image" in lower or "zimage" in lower:
        return "z_image"
    if (
        ("qwen-image" in lower or "qwen_image" in lower)
        and "edit" not in lower
        and "2.1" not in lower
        and "2_1" not in lower
    ):
        return "qwen_image"
    if (
        "sdxl" in lower
        or "stable-diffusion-xl" in lower
        or "realvisxl" in lower
        or "juggernaut-xl" in lower
        or "juggernautxl" in lower
        or "animagine-xl" in lower
        or "pony" in lower
        or "xl-base" in lower
        or "xl-turbo" in lower
        or "xl_v" in lower
    ):
        return "sdxl"
    return None


def get_trainer_module(model_id: str) -> Any:
    family = detect_trainer_family(model_id)
    if family == "flux2_klein":
        return flux2_klein
    if family == "flux1":
        return flux1
    if family == "sdxl":
        return sdxl
    if family == "z_image":
        return SimpleNamespace(train_lora=dit_extra.train_z_image_lora)
    if family == "qwen_image":
        return SimpleNamespace(train_lora=dit_extra.train_qwen_image_lora)
    if family == "mock":
        return None
    raise ValueError(
        f"Base model `{model_id}` is not yet supported for built-in LoRA training. "
        "Supported families: FLUX.2-klein, FLUX.1 (dev/schnell/Kontext), Z-Image, Qwen-Image, and SDXL."
    )
