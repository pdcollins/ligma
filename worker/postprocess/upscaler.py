"""Cosine-blended tiled Spandrel neural super-resolution upscaler."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np


def _even(n: int) -> int:
    return max(16, (int(round(n)) // 2) * 2)


def compute_target_dimensions(
    src_w: int, src_h: int, upscale_cfg: dict[str, Any]
) -> tuple[int, int]:
    """Computes aspect-ratio-preserving, H.264/H.265-safe even `(target_w, target_h)`."""
    if not upscale_cfg.get("enabled", False):
        return _even(src_w), _even(src_h)

    mode = str(upscale_cfg.get("target_mode", "scale_factor")).lower()
    if mode == "target_resolution":
        target_short = max(240, int(upscale_cfg.get("target_height", 1080)))
        if src_w >= src_h:
            # Landscape or square: target_height sets vertical height
            scale = target_short / float(max(1, src_h))
        else:
            # Portrait (e.g. 704x1280): target_height sets short edge (width) for 1080p vertical
            scale = target_short / float(max(1, src_w))
        return _even(src_w * scale), _even(src_h * scale)

    scale = max(0.5, min(8.0, float(upscale_cfg.get("scale_factor", 2.0))))
    return _even(src_w * scale), _even(src_h * scale)


def resolve_tile_size(tile_mode: str, device: str, width: int, height: int) -> int:
    """Returns tile size in source pixels (`0` disables tiling)."""
    m = str(tile_mode or "auto").lower()
    if m == "off":
        return 0
    if m == "px256":
        return 256
    if m == "px512":
        return 512
    if m == "px768":
        return 768

    # Auto VRAM-aware selection
    max_dim = max(width, height)
    if max_dim <= 512:
        return 0
    if device.startswith("cuda"):
        try:
            import torch

            props = torch.cuda.get_device_properties(device)
            vram_gb = props.total_memory / (1024**3)
            if vram_gb >= 20.0:
                return 768 if max_dim > 960 else 0
            if vram_gb >= 11.0:
                return 512
            return 384
        except Exception:
            return 512
    # Apple Silicon MPS or CPU
    return 512


def _make_tile_weight_1d(length: int, overlap_left: int, overlap_right: int) -> np.ndarray:
    """Smooth raised-cosine feather mask along 1D to guarantee zero tile seams."""
    import numpy as np

    w = np.ones(length, dtype=np.float32)
    if overlap_left > 0:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, overlap_left, endpoint=False, dtype=np.float32)))
        w[:overlap_left] = np.maximum(ramp, 1e-4)
    if overlap_right > 0:
        ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, overlap_right, endpoint=False, dtype=np.float32)))
        w[-overlap_right:] = np.maximum(ramp, 1e-4)
    return w


def run_tiled_sr_tensor(
    infer_fn: Any,
    img_rgb: np.ndarray,
    *,
    model_scale: int,
    tile_size: int = 512,
    tile_overlap: int = 32,
) -> np.ndarray:
    """Runs an RGB `[H, W, 3]` uint8 -> `[H*S, W*S, 3]` float32 `[0, 1]` super-resolution callable
    with seamless cosine-blended overlapping tiles. Pure NumPy orchestration so it is unit-testable
    without GPU weights."""
    import numpy as np

    h, w = img_rgb.shape[:2]
    if tile_size <= 0 or (h <= tile_size and w <= tile_size):
        out = np.asarray(infer_fn(img_rgb), dtype=np.float32)
        return np.clip(out, 0.0, 1.0)

    overlap = min(tile_overlap, tile_size // 4)
    stride = max(16, tile_size - overlap)
    out_h = h * model_scale
    out_w = w * model_scale

    acc = np.zeros((out_h, out_w, 3), dtype=np.float32)
    weight_sum = np.zeros((out_h, out_w, 1), dtype=np.float32)

    ys = list(range(0, max(1, h - overlap), stride))
    if not ys or ys[-1] + tile_size < h:
        ys.append(max(0, h - tile_size))
    xs = list(range(0, max(1, w - overlap), stride))
    if not xs or xs[-1] + tile_size < w:
        xs.append(max(0, w - tile_size))
    # Deduplicate while preserving order
    ys = list(dict.fromkeys(ys))
    xs = list(dict.fromkeys(xs))

    for yi, y0 in enumerate(ys):
        y1 = min(h, y0 + tile_size)
        oy0, oy1 = y0 * model_scale, y1 * model_scale
        ov_top = overlap * model_scale if yi > 0 else 0
        ov_bot = overlap * model_scale if yi + 1 < len(ys) else 0
        wy = _make_tile_weight_1d(oy1 - oy0, ov_top, ov_bot)[:, None, None]

        for xi, x0 in enumerate(xs):
            x1 = min(w, x0 + tile_size)
            ox0, ox1 = x0 * model_scale, x1 * model_scale
            ov_left = overlap * model_scale if xi > 0 else 0
            ov_right = overlap * model_scale if xi + 1 < len(xs) else 0
            wx = _make_tile_weight_1d(ox1 - ox0, ov_left, ov_right)[None, :, None]

            tile = img_rgb[y0:y1, x0:x1]
            pred = np.asarray(infer_fn(tile), dtype=np.float32)
            mask = wy * wx
            acc[oy0:oy1, ox0:ox1] += pred * mask
            weight_sum[oy0:oy1, ox0:ox1] += mask

    merged = acc / np.maximum(weight_sum, 1e-6)
    return np.clip(merged, 0.0, 1.0)


class SpandrelUpscaler:
    """Stateful wrapper around a loaded Spandrel SR model descriptor."""

    def __init__(
        self,
        model_desc: Any,
        device: str,
        dtype: Any,
        *,
        tile_mode: str = "auto",
        detail_blend: float = 1.0,
    ) -> None:
        self.model_desc = model_desc
        self.device = device
        self.dtype = dtype
        self.scale = max(1, int(getattr(model_desc, "scale", 4)))
        self.tile_mode = tile_mode
        self.detail_blend = max(0.0, min(1.0, float(detail_blend)))

    def upscale_frame(self, frame_rgb: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
        import numpy as np
        import torch
        from PIL import Image

        src_h, src_w = frame_rgb.shape[:2]
        tile_px = resolve_tile_size(self.tile_mode, self.device, src_w, src_h)

        def _infer(tile_u8: np.ndarray) -> np.ndarray:
            ten = (
                torch.from_numpy(np.ascontiguousarray(tile_u8))
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(device=self.device, dtype=self.dtype)
                / 255.0
            )
            with torch.inference_mode():
                out = self.model_desc(ten)
            out_np = (
                out.squeeze(0)
                .clamp(0.0, 1.0)
                .permute(1, 2, 0)
                .float()
                .cpu()
                .numpy()
            )
            return out_np

        sr_f32 = run_tiled_sr_tensor(
            _infer,
            frame_rgb,
            model_scale=self.scale,
            tile_size=tile_px,
            tile_overlap=32,
        )
        sr_u8 = np.clip(np.round(sr_f32 * 255.0), 0, 255).astype(np.uint8)
        if (sr_u8.shape[1], sr_u8.shape[0]) != (target_w, target_h):
            sr_u8 = np.asarray(
                Image.fromarray(sr_u8).resize((target_w, target_h), Image.Resampling.LANCZOS),
                dtype=np.uint8,
            )

        if self.detail_blend < 0.995:
            lanczos_u8 = np.asarray(
                Image.fromarray(frame_rgb).resize((target_w, target_h), Image.Resampling.LANCZOS),
                dtype=np.uint8,
            )
            alpha = self.detail_blend
            blended = (
                sr_u8.astype(np.float32) * alpha
                + lanczos_u8.astype(np.float32) * (1.0 - alpha)
            )
            return np.clip(np.round(blended), 0, 255).astype(np.uint8)
        return sr_u8
