"""Backwards-compatible re-export shim for Z-Image and Qwen-Image LoRA trainers."""

from __future__ import annotations

from .qwen_image import train_qwen_image_lora  # noqa: F401
from .z_image import (  # noqa: F401
    DIT_ATTN_MLP_MODULES,
    DIT_ATTN_ONLY_MODULES,
    _build_dit_metadata,
    _filter_existing_targets,
    dit_target_modules,
    train_z_image_lora,
)
