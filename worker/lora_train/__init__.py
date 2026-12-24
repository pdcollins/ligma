"""Modular LoRA training backends for ligma's `+LoRA` work item.

Each architecture backend implements `train_lora(...) -> Path` so new base models
(FLUX.1, SDXL, Qwen-Image, Z-Image, Wan 2.2, etc.) plug cleanly into `TRAINERS`.
"""

from __future__ import annotations

from typing import Any

from . import flux2_klein


def detect_trainer_family(model_id: str) -> str | None:
    lower = (model_id or "").strip().lower()
    if not lower:
        return None
    if lower.startswith("mock/"):
        return "mock"
    if "gguf" in lower:
        return None
    if ("flux.2" in lower or "flux2" in lower or "flux-2" in lower) and "klein" in lower:
        return "flux2_klein"
    return None


def get_trainer_module(model_id: str) -> Any:
    family = detect_trainer_family(model_id)
    if family == "flux2_klein":
        return flux2_klein
    if family == "mock":
        return None
    raise ValueError(
        f"Base model `{model_id}` is not yet supported for built-in LoRA training. "
        "Currently supported: FLUX.2-klein checkpoints (recommended: "
        "black-forest-labs/FLUX.2-klein-base-9B or black-forest-labs/FLUX.2-klein-base-4B)."
    )
