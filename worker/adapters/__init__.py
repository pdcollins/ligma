"""Adapter registry for ligma Python worker."""

from __future__ import annotations

from typing import Any, Callable

from . import flux2_klein, ideogram46, mock, qwen_image_edit, video_concat, wan22

ADAPTERS: dict[str, Any] = {
    "flux2_klein_kv": flux2_klein,
    "ideogram46": ideogram46,
    "qwen_image_edit": qwen_image_edit,
    "wan22": wan22,
    "video_concat": video_concat,
    "mock": mock,
}


def get_adapter(name: str) -> Any:
    if name not in ADAPTERS:
        raise ValueError(f"unknown model adapter `{name}` (available: {', '.join(sorted(ADAPTERS))})")
    return ADAPTERS[name]
