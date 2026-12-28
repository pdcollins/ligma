"""Native Apple Silicon MLX runtime, memory controls, and unified backend runners.

Backwards-compatible re-export facade over `worker/mlx/`.
Kept strictly stdlib-only at import time so non-macOS and bare-CI Python environments
never fail when importing `worker.main` or `worker.adapters`.
"""

from __future__ import annotations

from .core.subprocess_utils import filter_kwargs as _filter_kwargs  # noqa: F401
from .mlx import (  # noqa: F401
    MlxPipelineHandle,
    MlxSeedVr2Upscaler,
    _extract_pil_image,
    _import_first,
    _publish_file_atomic,
    _resolve_mflux_loras,
    _run_cancellable_subprocess,
    cleanup_mlx,
    configure_mlx_memory,
    is_mlx_available,
    is_mlx_low_ram,
    is_mlx_repo_id,
    load_mflux_pipeline,
    load_mlx_video_pipeline,
    mlx_core_error,
    require_mlx_core,
    resolve_mlx_quant_bits,
    run_mflux_image,
    run_mlx_ltx2_audio,
    run_mlx_video,
    should_use_mlx,
    try_import_mlx_core,
)
