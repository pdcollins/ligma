"""Phase 2 Temporal Diffusion Video Super-Resolution (SeedVR2 / FlashVSR) runner.

Processes video in `4n+1` overlapping temporal chunks with linear cross-fade blending across
chunk boundaries so 1080p/4K diffusion video upscaling fits comfortably on 8–24 GB consumer GPUs.
"""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    import numpy as np

from ..common import CancelledError, apply_offload, apply_vae_memory_opts, cleanup_gpu, pick_dtype
from .models import DIFFUSION_VSR_DEFAULT_REPOS


def snap_chunk_4n_plus_1(frames: int) -> int:
    """Rounds `frames` to the nearest `4n + 1` in `[5, 65]` using half-up integer arithmetic
    matching Rust's `snap_diffusion_chunk_frames`."""
    clamped = max(5, min(65, int(frames)))
    n = max(1, (clamped - 1 + 2) // 4)
    return min(65, n * 4 + 1)


def plan_temporal_chunks(total_frames: int, chunk_size: int, overlap: int = 4) -> list[tuple[int, int]]:
    """Splits `total_frames` into `(start_idx, end_idx)` overlapping temporal windows."""
    if total_frames <= 0:
        return []
    c = snap_chunk_4n_plus_1(chunk_size)
    if total_frames <= c:
        return [(0, total_frames)]
    ov = min(overlap, max(1, c // 4))
    stride = max(1, c - ov)
    windows: list[tuple[int, int]] = []
    start = 0
    while start < total_frames:
        end = min(total_frames, start + c)
        windows.append((start, end))
        if end >= total_frames:
            break
        start += stride
    return windows


class DiffusionVideoUpscaler:
    """Chunked temporal Diffusion VSR runner for SeedVR2 (`ByteDance-Seed/SeedVR2-3B`) and
    FlashVSR (`JunhaoZhuang/FlashVSR-v1.1`)."""

    def __init__(
        self,
        engine: str,
        system: dict[str, Any],
        device: str,
        *,
        custom_repo: str | None = None,
        chunk_frames: int = 21,
        num_steps: int = 1,
        detail_blend: float = 1.0,
        on_status: Callable[[str], None] | None = None,
    ) -> None:
        import torch

        self.engine = engine.lower()
        self.device = device
        self.dtype = pick_dtype(torch, system, device)
        self.repo_id = (
            custom_repo.strip()
            if isinstance(custom_repo, str) and custom_repo.strip()
            else DIFFUSION_VSR_DEFAULT_REPOS.get(self.engine, "ByteDance-Seed/SeedVR2-3B")
        )
        self.chunk_frames = snap_chunk_4n_plus_1(chunk_frames)
        self.num_steps = max(1, min(8, int(num_steps)))
        self.detail_blend = max(0.0, min(1.0, float(detail_blend)))
        self.pipe: Any = None
        self._mlx_upscaler: Any = None

        # On Apple Silicon macOS, prefer native MLX SeedVR2 via `mflux` when available so
        # SeedVR2 works out-of-the-box without requiring a non-standard Diffusers conversion.
        import platform
        import sys

        if (
            self.engine == "seed_vr2"
            and sys.platform == "darwin"
            and platform.machine() == "arm64"
            and str(system.get("device", "auto")).lower() != "cpu"
        ):
            try:
                from ..mlx_runtime import MlxSeedVr2Upscaler

                self._mlx_upscaler = MlxSeedVr2Upscaler(
                    system,
                    custom_repo=self.repo_id,
                    detail_blend=self.detail_blend,
                    on_status=on_status,
                )
                return
            except ImportError:
                pass

        if on_status:
            on_status(f"Loading {self.engine} Diffusion VSR ({self.repo_id})...")
        self.pipe = self._load_pipeline(system)

    def _load_pipeline(self, system: dict[str, Any]) -> Any:
        import torch
        from diffusers import DiffusionPipeline

        try:
            pipe = DiffusionPipeline.from_pretrained(
                self.repo_id,
                torch_dtype=self.dtype,
                trust_remote_code=False,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load Diffusion VSR pipeline `{self.repo_id}` via diffusers: {exc}. "
                "Ensure a Diffusers-compatible SeedVR2 / FlashVSR repository is cached (or select a fast Spandrel upscaler like SPAN / 4x-UltraSharp / AnimeVideo v3)."
            ) from exc

        apply_vae_memory_opts(pipe, system)
        apply_offload(pipe, torch, system, self.device)
        return pipe

    def upscale_chunk(
        self,
        frames_rgb: list[np.ndarray],
        target_w: int,
        target_h: int,
    ) -> list[np.ndarray]:
        from PIL import Image

        orig_len = len(frames_rgb)
        if orig_len == 0:
            return []
        # Pad tail chunk to a valid `4n + 1` length (>= 5) by repeating the last frame,
        # then trim back to `orig_len` so temporal VAEs never fail on short tail windows.
        padded_len = orig_len
        if padded_len < 5:
            padded_len = 5
        elif (padded_len - 1) % 4 != 0:
            padded_len = ((padded_len - 1) // 4 + 1) * 4 + 1
        padded_frames = list(frames_rgb)
        while len(padded_frames) < padded_len:
            padded_frames.append(frames_rgb[-1])

        pil_inputs = [Image.fromarray(f).convert("RGB") for f in padded_frames]
        call_kwargs: dict[str, Any] = {
            "num_inference_steps": self.num_steps,
            "height": target_h,
            "width": target_w,
        }

        # Inspect pipeline `__call__` signature rather than broadly catching `TypeError`
        # (which could otherwise mask unrelated runtime TypeErrors inside the pipeline).
        param_names: set[str] = set()
        has_varkw = False
        try:
            sig = inspect.signature(self.pipe.__call__)
            for p in sig.parameters.values():
                if p.kind == inspect.Parameter.VAR_KEYWORD:
                    has_varkw = True
                else:
                    param_names.add(p.name)
        except (TypeError, ValueError):
            has_varkw = True

        if "video" in param_names:
            res = self.pipe(video=pil_inputs, **call_kwargs)
        elif "frames" in param_names:
            res = self.pipe(frames=pil_inputs, **call_kwargs)
        elif "image" in param_names and not has_varkw:
            out_list: list[np.ndarray] = []
            for pil_im in pil_inputs[:orig_len]:
                r = self.pipe(image=pil_im, **call_kwargs)
                img = r.images[0] if hasattr(r, "images") else r[0]
                out_list.append(self._finalize_frame(img, pil_im, target_w, target_h))
            return out_list
        else:
            # Unknown **kwargs wrapper: narrow TypeError fallback strictly to unexpected-keyword errors
            try:
                res = self.pipe(video=pil_inputs, **call_kwargs)
            except TypeError as exc:
                if "unexpected keyword argument" not in str(exc):
                    raise
                try:
                    res = self.pipe(frames=pil_inputs, **call_kwargs)
                except TypeError as exc2:
                    if "unexpected keyword argument" not in str(exc2):
                        raise
                    out_list = []
                    for pil_im in pil_inputs[:orig_len]:
                        r = self.pipe(image=pil_im, **call_kwargs)
                        img = r.images[0] if hasattr(r, "images") else r[0]
                        out_list.append(self._finalize_frame(img, pil_im, target_w, target_h))
                    return out_list

        raw_frames = getattr(res, "frames", None)
        if raw_frames is None:
            raw_frames = getattr(res, "images", None)
        if isinstance(raw_frames, list) and raw_frames and isinstance(raw_frames[0], list):
            raw_frames = raw_frames[0]
        if not raw_frames:
            raise RuntimeError(f"Diffusion VSR `{self.repo_id}` returned no output frames")

        out_frames: list[np.ndarray] = []
        for idx, raw in enumerate(raw_frames[:orig_len]):
            out_frames.append(self._finalize_frame(raw, pil_inputs[idx], target_w, target_h))
        return out_frames

    def _finalize_frame(
        self,
        raw: Any,
        src_pil: Any,
        target_w: int,
        target_h: int,
    ) -> np.ndarray:
        import numpy as np
        from PIL import Image

        if isinstance(raw, Image.Image):
            sr_pil = raw.convert("RGB")
        else:
            arr = np.asarray(raw)
            if np.issubdtype(arr.dtype, np.floating):
                arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
            sr_pil = Image.fromarray(arr).convert("RGB")

        if sr_pil.size != (target_w, target_h):
            sr_pil = sr_pil.resize((target_w, target_h), Image.Resampling.LANCZOS)
        sr_u8 = np.asarray(sr_pil, dtype=np.uint8)

        if self.detail_blend < 0.995:
            ref_u8 = np.asarray(
                src_pil.resize((target_w, target_h), Image.Resampling.LANCZOS),
                dtype=np.uint8,
            )
            alpha = self.detail_blend
            blended = sr_u8.astype(np.float32) * alpha + ref_u8.astype(np.float32) * (1.0 - alpha)
            return np.clip(np.round(blended), 0, 255).astype(np.uint8)
        return sr_u8

    def process_video_frames(
        self,
        frames_rgb: list[np.ndarray],
        target_w: int,
        target_h: int,
        *,
        is_cancelled: Callable[[], bool],
        on_progress: Callable[[int, int, str], None],
    ) -> list[np.ndarray]:
        if self._mlx_upscaler is not None:
            return self._mlx_upscaler.process_video_frames(
                frames_rgb,
                target_w,
                target_h,
                is_cancelled=is_cancelled,
                on_progress=on_progress,
            )
        import numpy as np

        windows = plan_temporal_chunks(len(frames_rgb), self.chunk_frames, overlap=4)
        out: list[np.ndarray] = []
        total_w = max(1, len(windows))
        for w_idx, (start, end) in enumerate(windows):
            if is_cancelled():
                raise CancelledError("cancelled during Diffusion VSR")
            on_progress(
                w_idx + 1,
                total_w,
                f"Diffusion VSR ({self.engine}) chunk {w_idx + 1}/{total_w} (frames {start + 1}-{end})",
            )
            chunk_out = self.upscale_chunk(frames_rgb[start:end], target_w, target_h)
            if not out:
                out.extend(chunk_out)
            else:
                overlap_len = max(0, len(out) - start)
                for k in range(min(overlap_len, len(chunk_out))):
                    alpha = float(k + 1) / float(overlap_len + 1)
                    prev_f = out[start + k].astype(np.float32)
                    next_f = chunk_out[k].astype(np.float32)
                    out[start + k] = np.clip(
                        np.round(prev_f * (1.0 - alpha) + next_f * alpha), 0, 255
                    ).astype(np.uint8)
                out.extend(chunk_out[overlap_len:])
        return out

    def unload(self) -> None:
        if self._mlx_upscaler is not None:
            self._mlx_upscaler.unload()
            self._mlx_upscaler = None
        if self.pipe is not None:
            from ..common import release_pipeline_hooks

            release_pipeline_hooks(self.pipe)
            self.pipe = None
        cleanup_gpu()
