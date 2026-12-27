"""Adapter registry for ligma Python worker."""

from __future__ import annotations

from typing import Any

from . import (
    audioldm2,
    bark,
    cogvideox,
    flux1,
    flux2_dev,
    flux2_klein,
    flux3_klein,
    hidream_i1,
    hunyuan_foley,
    hunyuan_video,
    ideogram46,
    lora_train,
    ltx_video,
    minimax_h3,
    mlx_audio,
    mmaudio,
    mock,
    musicgen,
    qwen_image,
    qwen_image_edit,
    sd15,
    sd35,
    sdxl,
    stable_audio,
    tangoflux,
    video_concat,
    video_post_process,
    wan22,
    z_image,
)

ADAPTERS: dict[str, Any] = {
    "flux3_klein": flux3_klein,
    "flux2_klein_kv": flux2_klein,
    "flux2_dev": flux2_dev,
    "flux1": flux1,
    "ideogram46": ideogram46,
    "qwen_image_edit": qwen_image_edit,
    "qwen_image": qwen_image,
    "z_image": z_image,
    "sdxl": sdxl,
    "sd35": sd35,
    "sd15": sd15,
    "hidream_i1": hidream_i1,
    "wan22": wan22,
    "ltx_video": ltx_video,
    "minimax_h3": minimax_h3,
    "hunyuan_video": hunyuan_video,
    "cogvideox": cogvideox,
    "stable_audio": stable_audio,
    "audioldm2": audioldm2,
    "musicgen": musicgen,
    "mmaudio": mmaudio,
    "hunyuan_foley": hunyuan_foley,
    "tangoflux": tangoflux,
    "bark": bark,
    "mlx_audio": mlx_audio,
    "video_concat": video_concat,
    "video_post_process": video_post_process,
    "lora_train": lora_train,
    "mock": mock,
}


_ADAPTER_ALIASES: dict[str, str] = {
    "hi_dream_i1": "hidream_i1",
    "mini_max_h3": "minimax_h3",
    "cog_video_x": "cogvideox",
    "audio_ldm2": "audioldm2",
    "music_gen": "musicgen",
    "mm_audio": "mmaudio",
    "tango_flux": "tangoflux",
}


def get_adapter(name: str) -> Any:
    canonical = _ADAPTER_ALIASES.get(name, name)
    if canonical not in ADAPTERS:
        raise ValueError(f"unknown model adapter `{name}` (available: {', '.join(sorted(ADAPTERS))})")
    return ADAPTERS[canonical]
