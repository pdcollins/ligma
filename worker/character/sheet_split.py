"""2x2 canonical character turnaround sheet auto-splitter."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

# Canonical Stage 1 shot IDs corresponding to the 4 quadrants of a 2x2 turnaround grid:
#   top-left     -> s1-front
#   top-right    -> s1-3q-left
#   bottom-left  -> s1-profile
#   bottom-right -> s1-fullbody
TURNAROUND_QUADRANT_SHOT_IDS: tuple[tuple[str, str], ...] = (
    ("s1-front", "front"),
    ("s1-3q-left", "3q_left"),
    ("s1-profile", "profile"),
    ("s1-fullbody", "fullbody"),
)


def _trim_panel_borders(panel: Any, max_trim_frac: float = 0.035) -> Any:
    """Trims up to `max_trim_frac` from panel edges if razor-thin dark/light grid divider
    lines are detected, then aligns dimensions cleanly to a 16-px grid."""
    import numpy as np
    from PIL import Image

    arr = np.asarray(panel.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    max_x = max(1, int(w * max_trim_frac))
    max_y = max(1, int(h * max_trim_frac))

    # Measure median interior luminance to distinguish border lines from backdrop.
    interior = arr[max_y : max(max_y + 1, h - max_y), max_x : max(max_x + 1, w - max_x)]
    if interior.size == 0:
        return panel
    interior_mean = float(interior.mean())

    def _is_border_strip(strip: Any) -> bool:
        # Check per-channel std so solid colored divider lines (e.g. bright red/blue) are detected too.
        strip_std = float(strip.std(axis=0).max())
        strip_mean = float(strip.mean())
        return strip_std < 8.0 and abs(strip_mean - interior_mean) > 28.0

    top = 0
    while top < max_y and _is_border_strip(arr[top, :, :]):
        top += 1
    bottom = h
    while (h - bottom) < max_y and bottom > top + 32 and _is_border_strip(arr[bottom - 1, :, :]):
        bottom -= 1
    left = 0
    while left < max_x and _is_border_strip(arr[:, left, :]):
        left += 1
    right = w
    while (w - right) < max_x and right > left + 32 and _is_border_strip(arr[:, right - 1, :]):
        right -= 1

    cropped = panel.crop((left, top, right, bottom))
    cw, ch = cropped.size
    aligned_w = max(64, (cw // 16) * 16)
    aligned_h = max(64, (ch // 16) * 16)
    if (aligned_w, aligned_h) != (cw, ch):
        cropped = cropped.resize((aligned_w, aligned_h), Image.Resampling.LANCZOS)
    return cropped


def _sanitize_stem_prefix(stem_prefix: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (stem_prefix or "").strip())
    cleaned = cleaned.replace("..", "_").strip("._-")
    return cleaned or "turnaround"


def split_turnaround_2x2(
    sheet_path: Path,
    out_dir: Path,
    stem_prefix: str,
) -> list[dict[str, Any]]:
    """Splits a 2x2 turnaround image into 4 PNGs and writes them atomically into `out_dir`."""
    from PIL import Image, ImageOps

    safe_prefix = _sanitize_stem_prefix(stem_prefix)

    if not sheet_path.is_file():
        raise FileNotFoundError(f"Turnaround sheet not found: `{sheet_path}`")

    with Image.open(sheet_path) as raw:
        img = ImageOps.exif_transpose(raw).convert("RGB")
        img.load()

    w, h = img.size
    if w < 128 or h < 128:
        raise ValueError(f"Turnaround sheet is too small to split ({w}x{h})")

    mid_x = w // 2
    mid_y = h // 2
    boxes = [
        (0, 0, mid_x, mid_y),
        (mid_x, 0, w, mid_y),
        (0, mid_y, mid_x, h),
        (mid_x, mid_y, w, h),
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[dict[str, Any]] = []
    for (shot_id, suffix), box in zip(TURNAROUND_QUADRANT_SHOT_IDS, boxes, strict=True):
        panel = _trim_panel_borders(img.crop(box))
        dest = out_dir / f"{safe_prefix}_{suffix}.png"
        tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
        try:
            panel.save(tmp, format="PNG")
            os.replace(tmp, dest)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
        saved.append(
            {
                "shot_id": shot_id,
                "path": str(dest),
                "width": panel.size[0],
                "height": panel.size[1],
            }
        )
    return saved
