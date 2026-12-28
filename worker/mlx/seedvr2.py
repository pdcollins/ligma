"""Native Apple Silicon MLX SeedVR2 (3B / 7B) upscaler via `mflux`."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable

from ..core.protocol import CancelledError
from ..core.subprocess_utils import filter_kwargs as _filter_kwargs
from .env import (
    cleanup_mlx,
    configure_mlx_memory,
    is_mlx_repo_id,
    require_mlx_core,
    resolve_mlx_quant_bits,
)
from .image import _extract_pil_image, _import_first

class MlxSeedVr2Upscaler:
    """Native Apple Silicon MLX SeedVR2 (3B / 7B) upscaler powered by `mflux`."""

    def __init__(
        self,
        system: dict[str, Any],
        *,
        custom_repo: str | None = None,
        detail_blend: float = 1.0,
        on_status: Callable[[str], None] | None = None,
    ) -> None:
        require_mlx_core()
        configure_mlx_memory(system)
        self.system = dict(system)
        self.detail_blend = max(0.0, min(1.0, float(detail_blend)))
        self.repo_id = (custom_repo or "").strip() or "ByteDance-Seed/SeedVR2-3B"

        SeedVR2 = _import_first(
            [
                ("mflux.models.seedvr2", "SeedVR2"),
                ("mflux.models.seedvr2.variants.upscale.seedvr2", "SeedVR2"),
            ]
        )
        ModelConfig = _import_first(
            [
                ("mflux.models.common.config", "ModelConfig"),
                ("mflux.config.model_config", "ModelConfig"),
            ]
        )
        lower = self.repo_id.lower()
        cfg_fn = (
            getattr(ModelConfig, "seedvr2_7b", None)
            if "7b" in lower
            else getattr(ModelConfig, "seedvr2_3b", None)
        )
        model_cfg = cfg_fn() if callable(cfg_fn) else None
        if on_status:
            on_status(f"Loading native MLX SeedVR2 upscaler ({self.repo_id})...")
        repo_path = self.repo_id if is_mlx_repo_id(self.repo_id) else None
        init_kwargs = {
            "model_config": model_cfg,
            "quantize": resolve_mlx_quant_bits(self.repo_id, system),
            "model_path": repo_path,
            "local_path": repo_path,
        }
        self.model = SeedVR2(**_filter_kwargs(SeedVR2.__init__, init_kwargs))

    def process_video_frames(
        self,
        frames_rgb: list[Any],
        target_w: int,
        target_h: int,
        *,
        is_cancelled: Callable[[], bool],
        on_progress: Callable[[int, int, str], None],
    ) -> list[Any]:
        import numpy as np
        from PIL import Image

        total = max(1, len(frames_rgb))
        out_frames: list[Any] = []
        tmp_dir = Path(tempfile.mkdtemp(prefix="ligma_mlx_seedvr2_"))
        try:
            for idx, frame in enumerate(frames_rgb):
                if is_cancelled():
                    raise CancelledError("cancelled during MLX SeedVR2 upscaling")
                on_progress(
                    idx + 1,
                    total,
                    f"MLX SeedVR2 upscaling frame {idx + 1}/{total}...",
                )
                src_pil = Image.fromarray(frame).convert("RGB")
                in_path = tmp_dir / f"in_{idx}.png"
                src_pil.save(in_path)
                gen_kwargs = {
                    "seed": 42 + idx,
                    "image_path": str(in_path),
                    "resolution": max(target_w, target_h),
                    "softness": 0.25,
                }
                raw = self.model.generate_image(
                    **_filter_kwargs(self.model.generate_image, gen_kwargs)
                )
                sr_pil = _extract_pil_image(raw).convert("RGB")
                if sr_pil.size != (target_w, target_h):
                    sr_pil = sr_pil.resize((target_w, target_h), Image.Resampling.LANCZOS)
                sr_u8 = np.asarray(sr_pil, dtype=np.uint8)
                if self.detail_blend < 0.995:
                    ref_u8 = np.asarray(
                        src_pil.resize((target_w, target_h), Image.Resampling.LANCZOS),
                        dtype=np.uint8,
                    )
                    alpha = self.detail_blend
                    blended = (
                        sr_u8.astype(np.float32) * alpha
                        + ref_u8.astype(np.float32) * (1.0 - alpha)
                    )
                    sr_u8 = np.clip(np.round(blended), 0, 255).astype(np.uint8)
                out_frames.append(sr_u8)
                if (idx + 1) % 8 == 0:
                    cleanup_mlx()
            return out_frames
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            cleanup_mlx()

    def unload(self) -> None:
        self.model = None
        cleanup_mlx()
