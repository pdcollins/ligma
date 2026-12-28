"""Apple Silicon MLX environment detection, memory tuning, and atomic helpers."""

from __future__ import annotations

import gc
import os
import re
import shutil
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ..core.audio import atomic_temp_path
from ..core.protocol import CancelledError
from ..core.subprocess_utils import run_cancellable_subprocess as _run_sub

_PREQUANT_RE = re.compile(r"(?:^|[-_/])(?:q?[34568]bit|q[34568](?:_k)?|mxfp4|int4|int8)(?:$|[-_/])")

_MLX_CORE_LOCK = threading.Lock()
_MLX_CORE_FAILED_ERROR: str | None = None


def mlx_core_error() -> str | None:
    """Returns the cached error string if importing `mlx.core` previously failed in this process."""
    return _MLX_CORE_FAILED_ERROR


def try_import_mlx_core() -> Any | None:
    """Safely imports `mlx.core` at most once per process.

    `mlx.core` uses `nanobind`, which registers C++ types/enums globally during module execution.
    If the first import fails (e.g. Metal unavailable in a headless or sandboxed macOS session),
    Python drops `mlx.core` from `sys.modules` while `nanobind`'s registry remains populated; any
    subsequent `import mlx.core` in the same process calls `abort()` (`SIGABRT`). Latching the
    first failure prevents that fatal double-import.
    """
    global _MLX_CORE_FAILED_ERROR

    existing = sys.modules.get("mlx.core")
    if existing is not None:
        return existing

    import platform

    if sys.platform != "darwin" or platform.machine() != "arm64":
        return None

    with _MLX_CORE_LOCK:
        existing = sys.modules.get("mlx.core")
        if existing is not None:
            return existing
        if _MLX_CORE_FAILED_ERROR is not None:
            return None
        try:
            import mlx.core as mx

            return mx
        except Exception as exc:
            _MLX_CORE_FAILED_ERROR = f"{type(exc).__name__}: {exc}"
            return None


def require_mlx_core() -> Any:
    """Returns the loaded `mlx.core` module or raises `ImportError` without re-importing after failure."""
    mx = try_import_mlx_core()
    if mx is not None:
        return mx
    if _MLX_CORE_FAILED_ERROR is not None:
        raise ImportError(f"mlx.core failed to initialize earlier in this process: {_MLX_CORE_FAILED_ERROR}")
    raise ImportError("mlx.core requires macOS on Apple Silicon (arm64).")


def _run_cancellable_subprocess(
    cmd: list[str],
    is_cancelled: Callable[[], bool],
    label: str,
) -> tuple[int, str]:
    return _run_sub(cmd, is_cancelled, label, on_cancel_exc=CancelledError)


def _publish_file_atomic(src_path: Path, out_path: Path, tag: str = "mlxtmp") -> None:
    """Safely publishes `src_path` to `out_path` even across filesystems (avoids EXDEV)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sibling_tmp = atomic_temp_path(out_path, tag)
    try:
        shutil.move(str(src_path), str(sibling_tmp))
        os.replace(sibling_tmp, out_path)
    except Exception:
        try:
            if sibling_tmp.exists():
                sibling_tmp.unlink()
        except OSError:
            pass
        raise


def is_mlx_repo_id(model_id: str) -> bool:
    """Returns True if `model_id` identifies an Apple Silicon MLX repository."""
    lower = str(model_id or "").strip().lower()
    if not lower:
        return False
    return (
        lower.startswith("mlx-community/")
        or lower.startswith("mflux-community/")
        or lower.startswith("argmaxinc/mlx-")
        or "/mlx-" in lower
        or "/mlx_" in lower
        or "-mlx-" in lower
        or "_mlx_" in lower
        or lower.endswith("-mlx")
        or lower.endswith("_mlx")
    )


def is_mlx_available() -> bool:
    """Returns True when Apple's `mlx.core` module is importable on this host."""
    return try_import_mlx_core() is not None


def should_use_mlx(
    model_id: str,
    system: dict[str, Any],
    tuning: dict[str, Any] | None = None,
    *,
    require_mlx_repo: bool = False,
) -> bool:
    """Determines whether `model_id` + `system` should execute on the native Apple Silicon MLX backend.

    Raises a clear RuntimeError if MLX execution is explicitly required on a non-Apple-Silicon host.
    Never hijacks GGUF checkpoints or (when `require_mlx_repo=True`) standard PyTorch/Diffusers repos.
    """
    import platform

    lower = str(model_id or "").lower()
    if "gguf" in lower or (tuning and str(tuning.get("gguf_file") or "").strip()):
        return False

    device = str(system.get("device", "auto")).lower()
    quant = str(system.get("quantization", "none")).lower()
    mlx_repo = is_mlx_repo_id(model_id)
    mlx_quant = quant in ("mlx_4bit", "mlx_8bit")
    if require_mlx_repo:
        wants_mlx = mlx_repo
    else:
        wants_mlx = device == "mlx" or mlx_repo or (device in ("auto", "mps") and mlx_quant)
    if not wants_mlx:
        return False
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise RuntimeError(
            f"Apple Silicon MLX execution was requested (`model={model_id}`, `device={device}`, "
            f"`quantization={quant}`), which requires macOS on Apple Silicon (arm64)."
        )
    return True


def resolve_mlx_quant_bits(model_id: str, system: dict[str, Any]) -> int | None:
    """Maps `SystemConfig.quantization` to an integer bit-width (`4` or `8`) for `mflux`,
    returning `None` when `model_id` is already pre-quantized on disk to avoid double quantization."""
    lower = str(model_id or "").lower()
    if _PREQUANT_RE.search(lower):
        return None
    quant = str(system.get("quantization", "none")).lower()
    if quant == "mlx_4bit":
        return 4
    if quant == "mlx_8bit":
        return 8
    return None


def is_mlx_low_ram(system: dict[str, Any]) -> bool:
    """Returns True when unified-memory staged unloading / `--low-ram` mode should be active."""
    offload = str(system.get("offload_mode", "sequential_cpu")).lower()
    return offload == "staged_unload"


def configure_mlx_memory(system: dict[str, Any]) -> dict[str, int | None]:
    """Applies `mlx_cache_limit_gb` and `mlx_wired_limit_gb` to `mlx.core`, clamping wired
    limits safely to Metal's `max_recommended_working_set_size` so macOS never rejects them."""
    applied: dict[str, int | None] = {"cache_limit_bytes": None, "wired_limit_bytes": None}
    mx = try_import_mlx_core()
    if mx is None:
        return applied

    cache_gb = system.get("mlx_cache_limit_gb")
    if isinstance(cache_gb, (int, float)) and float(cache_gb) > 0.0:
        cache_bytes = int(float(cache_gb) * (1024**3))
        setter = getattr(mx, "set_cache_limit", None) or getattr(
            getattr(mx, "metal", None), "set_cache_limit", None
        )
        if callable(setter):
            try:
                setter(cache_bytes)
                applied["cache_limit_bytes"] = cache_bytes
            except Exception as exc:
                sys.stderr.write(f"[ligma-mlx] cache limit note: {exc}\n")

    wired_gb = system.get("mlx_wired_limit_gb")
    if isinstance(wired_gb, (int, float)) and float(wired_gb) > 0.0:
        wired_bytes = int(float(wired_gb) * (1024**3))
        max_ws: int | None = None
        info_fn = getattr(getattr(mx, "metal", None), "device_info", None) or getattr(
            mx, "device_info", None
        )
        if callable(info_fn):
            try:
                info = info_fn()
                raw_max = info.get("max_recommended_working_set_size")
                if isinstance(raw_max, int) and raw_max > 0:
                    max_ws = raw_max
            except Exception:
                pass
        if max_ws is not None and wired_bytes > max_ws:
            wired_bytes = max_ws
        wired_setter = getattr(mx, "set_wired_limit", None) or getattr(
            getattr(mx, "metal", None), "set_wired_limit", None
        )
        if callable(wired_setter):
            try:
                wired_setter(wired_bytes)
                applied["wired_limit_bytes"] = wired_bytes
            except Exception as exc:
                sys.stderr.write(f"[ligma-mlx] wired limit note: {exc}\n")

    return applied


def cleanup_mlx() -> None:
    """Reclaims Metal buffer pool caches in MLX without importing `mlx` unless already active."""
    mx = sys.modules.get("mlx.core")
    if mx is None:
        return
    gc.collect()
    clear_fn = getattr(mx, "clear_cache", None) or getattr(
        getattr(mx, "metal", None), "clear_cache", None
    )
    if callable(clear_fn):
        try:
            clear_fn()
        except Exception:
            pass


@dataclass
class MlxPipelineHandle:
    """Wrapper returned by `load_*_mlx_pipeline` so `run_item` / `run_audio` dispatches cleanly."""

    backend: str  # "mflux" | "diffusionkit" | "mlx_video" | "mlx_audio"
    family: str
    model_id: str
    model: Any
    system: dict[str, Any]
    tuning: dict[str, Any]

    def unload(self) -> None:
        self.model = None
        cleanup_mlx()

