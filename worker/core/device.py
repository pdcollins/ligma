"""PyTorch device/dtype selection, unified-memory MPS/CUDA offload, and cleanup."""

from __future__ import annotations

import ctypes
import gc
import importlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

from .protocol import CancelledError, emit_active_status

_MALLOC_TRIM_FN: Any = None
_MALLOC_TRIM_CHECKED = False
_STAGED_DEVICE_PATCHED = False
_EVICT_MIN_TENSOR_BYTES = 65_536


def detect_host_ram_bytes() -> int:
    """Returns total physical host RAM in bytes (0 if unavailable)."""
    try:
        if hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if isinstance(pages, int) and isinstance(page_size, int) and pages > 0 and page_size > 0:
                return int(pages) * int(page_size)
    except (ValueError, OSError, AttributeError):
        pass
    if sys.platform == "win32":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = _MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
                return int(st.ullTotalPhys)
        except Exception:
            pass
    if sys.platform == "linux":
        try:
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return kb * 1024
        except OSError:
            pass
    return 0


def resolve_optimal_memory_fraction(
    torch_mod: Any,
    system: dict[str, Any],
    device: str,
    *,
    host_ram_bytes: int | None = None,
) -> float | None:
    """Computes the per-process GPU memory fraction to apply on CUDA or Apple Silicon MPS.

    - If `system['cuda_memory_fraction']` is explicitly set (`0.1..=1.0`), honors it directly.
    - When `None` (Auto), calculates an optimal fraction dynamically from the actual GPU VRAM
      (CUDA) or unified RAM + Metal `recommended_max_memory()` (MPS), eliminating hardcoded
      single-machine caps while preserving OS/desktop headroom so macOS never swap-thrash panics.
    """
    explicit = system.get("cuda_memory_fraction")
    if isinstance(explicit, (int, float)) and 0.1 <= float(explicit) <= 1.0:
        return float(explicit)

    dev_lower = device.lower()
    if is_cuda_device(dev_lower) and hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
        total_bytes = 0
        idx = cuda_device_index(dev_lower)
        try:
            if hasattr(torch_mod.cuda, "get_device_properties"):
                total_bytes = int(getattr(torch_mod.cuda.get_device_properties(idx), "total_memory", 0) or 0)
        except Exception:
            total_bytes = 0
        if total_bytes <= 0:
            try:
                if hasattr(torch_mod.cuda, "mem_get_info"):
                    _free, total_bytes = torch_mod.cuda.mem_get_info(idx)
                    total_bytes = int(total_bytes)
            except Exception:
                total_bytes = 0
        if total_bytes <= 0:
            return 0.92
        vram_gib = total_bytes / float(1024**3)
        if vram_gib <= 8.5:
            return 0.90
        if vram_gib <= 16.5:
            return 0.92
        if vram_gib <= 24.5:
            return 0.94
        if vram_gib <= 48.5:
            return 0.96
        return 0.97

    if dev_lower == "mps" and hasattr(torch_mod, "mps"):
        total_ram = detect_host_ram_bytes() if host_ram_bytes is None else int(host_ram_bytes)
        rec_bytes = 0
        try:
            rec_fn = getattr(torch_mod.mps, "recommended_max_memory", None)
            if callable(rec_fn):
                rec_bytes = int(rec_fn() or 0)
        except Exception:
            rec_bytes = 0
        ram_gib = total_ram / float(1024**3) if total_ram > 0 else 0.0
        if ram_gib <= 0.0:
            base_ratio = 0.82
        elif ram_gib <= 24.5:
            base_ratio = 0.80
        elif ram_gib <= 48.5:
            base_ratio = 0.85
        elif ram_gib <= 96.5:
            base_ratio = 0.88
        else:
            base_ratio = 0.90
        if total_ram > 0 and rec_bytes > 0:
            os_reserve = min(max(int(total_ram * 0.15), 4 * 1024**3), 20 * 1024**3)
            safe_ceiling = max(total_ram - os_reserve, int(rec_bytes * 0.55))
            target_bytes = min(int(rec_bytes * base_ratio), safe_ceiling)
            frac = target_bytes / float(rec_bytes)
            return round(max(0.50, min(0.95, frac)), 3)
        return base_ratio

    return None


def install_torch_jit_script_shim(torch_mod: Any) -> None:
    """Restores a no-op `torch.jit.script` shim on PyTorch 2.16+ where TorchScript was removed."""
    jit = getattr(torch_mod, "jit", None)
    if jit is not None and not hasattr(jit, "script"):
        jit.script = lambda fn, *a, **kw: fn


def configure_cuda_env(system: dict[str, Any]) -> None:
    alloc_conf = system.get("cuda_alloc_conf")
    if alloc_conf:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", str(alloc_conf))
    requested_device = str(system.get("device", "auto")).lower()
    if sys.platform == "darwin" or requested_device == "mps":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def is_cuda_device(device: str) -> bool:
    return device.lower().startswith("cuda")


def resolve_bnb_nf4(
    system: dict[str, Any],
    device: str,
    model_id: str = "",
    *,
    pre_4bit: bool = False,
) -> bool:
    """Returns True when 4-bit bitsandbytes NF4 quantization should be applied on `device`.

    Pre-quantized bitsandbytes repos raise a clear RuntimeError on non-CUDA/ROCm devices (e.g.
    Apple Silicon MPS or AMD ROCm), while a configured `quantization='bnb_nf4'` flag logs a
    warning and falls back to unquantized `dtype` loading so projects stay runnable without
    crashing on import.
    """
    is_rocm = False
    if is_cuda_device(device):
        try:
            import torch as _torch

            is_rocm = bool(getattr(getattr(_torch, "version", None), "hip", None))
        except Exception:
            is_rocm = False
    bnb_supported = is_cuda_device(device) and not is_rocm

    lower = model_id.lower()
    is_pre_bnb = pre_4bit or "-bnb" in lower or "_bnb" in lower or "bitsandbytes" in lower
    if is_pre_bnb and not bnb_supported:
        target = "AMD ROCm" if is_rocm else device
        raise RuntimeError(
            f"Model `{model_id}` is pre-quantized with bitsandbytes (NVIDIA CUDA only) "
            f"and cannot run on `{target}`. Select the standard BF16/FP16 Diffusers checkpoint "
            f"(or a GGUF variant where supported) instead."
        )
    quant = str(system.get("quantization", "none")).lower()
    if quant != "bnb_nf4":
        return False
    if not bnb_supported:
        target = "AMD ROCm" if is_rocm else device
        sys.stderr.write(
            f"[ligma-worker] note: 4-bit NF4 (bitsandbytes) is NVIDIA CUDA-only; ignoring on `{target}` "
            f"and loading `{model_id or 'model'}` in {system.get('dtype', 'bfloat16')}.\n"
        )
        return False
    return True


def seed_all_devices(torch_mod: Any, seed: int) -> None:
    """Seeds CPU, CUDA, and Apple Silicon MPS PRNGs deterministically."""
    torch_mod.manual_seed(seed)
    try:
        if hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
            torch_mod.cuda.manual_seed_all(seed)
    except Exception:
        pass
    try:
        mps_backend = getattr(getattr(torch_mod, "backends", None), "mps", None)
        if mps_backend is not None and mps_backend.is_available() and hasattr(torch_mod, "mps"):
            torch_mod.mps.manual_seed(seed)
    except Exception:
        pass


def attach_transformer_step_hooks(
    pipe: Any,
    steps: int,
    label: str,
    on_progress: Callable[[int, int, str], None],
    is_cancelled: Callable[[], bool],
    torch_mod: Any,
    *,
    passes_per_step: int = 1,
) -> list[Any]:
    """Attaches lightweight pre/post forward hooks on `pipe.transformer` for pipelines that
    do not accept `callback_on_step_end` (e.g. `ModularPipeline`, `HunyuanVideo15Pipeline`)."""
    tx = getattr(pipe, "transformer", None) or getattr(pipe, "transformer_ref", None)
    if tx is None or not hasattr(tx, "register_forward_hook"):
        return []
    step_handles: list[Any] = []
    denom = max(1, int(passes_per_step))
    counter = {"passes": 0}

    def _pre_cancel(_mod: Any, _args: Any) -> None:
        if is_cancelled():
            raise CancelledError(f"cancelled during {label} denoising")

    def _post_step(_mod: Any, _args: Any, _out: Any) -> None:
        counter["passes"] += 1
        if counter["passes"] % denom == 0:
            cur_step = min(steps, counter["passes"] // denom)
            mps_backend = getattr(getattr(torch_mod, "backends", None), "mps", None)
            if mps_backend is not None and mps_backend.is_available() and hasattr(torch_mod, "mps"):
                try:
                    torch_mod.mps.synchronize()
                except Exception:
                    pass
            on_progress(cur_step, steps, f"{label} step {cur_step}/{steps}")
            if is_cancelled():
                raise CancelledError(f"cancelled during {label} denoising")

    try:
        step_handles.append(tx.register_forward_pre_hook(_pre_cancel))
        step_handles.append(tx.register_forward_hook(_post_step))
    except Exception:
        pass
    return step_handles


def cuda_device_index(device: str) -> int:
    lower = device.lower()
    if lower.startswith("cuda:"):
        try:
            return int(lower.split(":", 1)[1])
        except ValueError:
            return 0
    return 0


def make_step_callback(
    label: str,
    steps: int,
    is_cancelled: Callable[[], bool],
    on_progress: Callable[[int, int, str], None],
) -> Callable[..., dict[str, Any]]:
    def _cb(_pipe: Any, step_idx: int, _timestep: Any, cb_kwargs: dict[str, Any]) -> dict[str, Any]:
        if is_cancelled():
            raise CancelledError(f"cancelled during {label}")
        on_progress(step_idx + 1, steps, f"{label} step {step_idx + 1}/{steps}")
        return cb_kwargs

    return _cb


def configure_torch_runtime(torch_mod: Any, system: dict[str, Any], device: str) -> None:
    if is_cuda_device(device) and torch_mod.cuda.is_available():
        allow_tf32 = bool(system.get("allow_tf32", True))
        torch_mod.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch_mod.backends.cudnn.allow_tf32 = allow_tf32
        frac = resolve_optimal_memory_fraction(torch_mod, system, device)
        if frac is not None and hasattr(torch_mod.cuda, "set_per_process_memory_fraction"):
            try:
                torch_mod.cuda.set_per_process_memory_fraction(
                    float(frac), cuda_device_index(device)
                )
            except Exception as exc:  # pragma: no cover
                sys.stderr.write(f"[ligma-worker] memory fraction note: {exc}\n")
    elif device.lower() == "mps" and hasattr(torch_mod, "mps"):
        frac = resolve_optimal_memory_fraction(torch_mod, system, device)
        if frac is not None and hasattr(torch_mod.mps, "set_per_process_memory_fraction"):
            try:
                torch_mod.mps.set_per_process_memory_fraction(float(frac))
            except Exception as exc:  # pragma: no cover
                sys.stderr.write(f"[ligma-worker] MPS memory fraction note: {exc}\n")


def pick_device(torch_mod: Any, system: dict[str, Any]) -> str:
    requested = str(system.get("device", "auto")).lower()
    if requested == "mlx":
        # Fallback for PyTorch-only adapters when the project selects DeviceMode::Mlx on Apple Silicon.
        if hasattr(torch_mod.backends, "mps") and torch_mod.backends.mps.is_available():
            return "mps"
        return "cpu"
    if requested != "auto":
        return requested
    if torch_mod.cuda.is_available():
        return "cuda"
    if hasattr(torch_mod.backends, "mps") and torch_mod.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_dtype(torch_mod: Any, system: dict[str, Any], device: str) -> Any:
    name = str(system.get("dtype", "bfloat16")).lower()
    if name == "float32":
        return torch_mod.float32
    if name == "float16":
        return torch_mod.float16
    if device == "cpu":
        return torch_mod.float32
    return torch_mod.bfloat16


def apply_vae_memory_opts(pipe: Any, system: dict[str, Any]) -> None:
    vae = getattr(pipe, "vae", None)
    if vae is None:
        return
    if system.get("vae_tiling", True) and hasattr(vae, "enable_tiling"):
        vae.enable_tiling()
    if system.get("vae_slicing", True) and hasattr(vae, "enable_slicing"):
        vae.enable_slicing()


_MPS_STAGE_COMPONENT_NAMES = (
    "text_encoder",
    "text_encoder_2",
    "text_encoder_3",
    "text_encoder_4",
    "language_model",
    "prompt_upsampler",
    "projection_model",
    "image_encoder",
    "connectors",
    "transformer",
    "transformer_2",
    "transformer_ref",
    "unet",
    "vae",
    "audio_vae",
    "vocoder",
)

_MPS_VAE_ENTRY_SUBMODULES = (
    "encoder",
    "decoder",
    "quant_conv",
    "post_quant_conv",
    "dec_in_proj",
    "pre_block",
    "conv_in",
)

_MPS_TEXT_ENCODER_ENTRY_SUBMODULES = (
    "text_model",
    "text_projection",
    "text_encoder",
)


def _supports_native_mps_cpu_offload(pipe: Any) -> bool:
    """Returns True when `pipe.enable_model_cpu_offload(device="mps")` is supported natively."""
    fn = getattr(pipe, "enable_model_cpu_offload", None)
    if not callable(fn):
        return False
    if getattr(pipe, "model_cpu_offload_seq", None):
        return True
    # Custom overrides (e.g. `AudioLDM2Pipeline`) define their own offload sequence without
    # `model_cpu_offload_seq`, whereas legacy overrides like `MusicLDMPipeline(gpu_id=0)` lack `device`.
    cls_fn = getattr(type(pipe), "enable_model_cpu_offload", None)
    if cls_fn is None or getattr(cls_fn, "__qualname__", "").startswith("DiffusionPipeline."):
        return False
    try:
        import inspect

        return "device" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _move_tensors_to_device(obj: Any, target_device: Any, torch_mod: Any) -> Any:
    """Recursively moves PyTorch tensors in nested args/kwargs to `target_device`."""
    tensor_cls = getattr(torch_mod, "Tensor", None)
    if tensor_cls is not None and isinstance(obj, tensor_cls):
        if str(obj.device).split(":")[0] != str(target_device).split(":")[0]:
            return obj.to(target_device)
        return obj
    if isinstance(obj, tuple):
        return tuple(_move_tensors_to_device(v, target_device, torch_mod) for v in obj)
    if isinstance(obj, list):
        return [_move_tensors_to_device(v, target_device, torch_mod) for v in obj]
    if isinstance(obj, dict):
        return {k: _move_tensors_to_device(v, target_device, torch_mod) for k, v in obj.items()}
    return obj


class _LigmaMpsExecutionHook:
    """Minimal Accelerate-compatible `_hf_hook` shim so `DiffusionPipeline._execution_device`
    returns `mps` (instead of `cpu`) and Diffusers' `@apply_forward_hook` (on `vae.encode`,
    `vae.decode`, `audio_vae.encode`, `audio_vae.decode`, etc.) stages the component onto
    `mps` before any sub-layer such as `post_quant_conv` or `dec_in_proj` runs."""

    def __init__(
        self,
        execution_device: Any,
        on_pre_forward: Callable[[], None] | None = None,
        torch_mod: Any = None,
    ) -> None:
        self.execution_device = execution_device
        self._on_pre_forward = on_pre_forward
        self._torch_mod = torch_mod

    def pre_forward(self, module: Any, *args: Any, **kwargs: Any) -> tuple[Any, Any]:
        if self._on_pre_forward is not None:
            self._on_pre_forward()
        if self._torch_mod is not None and (args or kwargs):
            return (
                _move_tensors_to_device(args, self.execution_device, self._torch_mod),
                _move_tensors_to_device(kwargs, self.execution_device, self._torch_mod),
            )
        return args, kwargs


def _ensure_staged_device_property_patch() -> None:
    """Idempotently guards `ModelMixin.device`, `get_parameter_device`, and
    `PreTrainedModel.device` so disk-evicted `meta` components report their logical execution
    device (`_ligma_staged_device`) rather than `torch.device('meta')` when pipelines inspect
    `self.text_encoder.device` or `self.vae.device` before forward hooks run."""
    global _STAGED_DEVICE_PATCHED
    if _STAGED_DEVICE_PATCHED:
        return
    _STAGED_DEVICE_PATCHED = True
    try:
        from diffusers.models import modeling_utils as _dm

        orig_get_param_dev = _dm.get_parameter_device

        def _ligma_get_parameter_device(parameter: Any) -> Any:
            staged = getattr(parameter, "_ligma_staged_device", None)
            if staged is not None:
                return staged
            return orig_get_param_dev(parameter)

        _dm.get_parameter_device = _ligma_get_parameter_device
        if hasattr(_dm, "ModelMixin") and hasattr(_dm.ModelMixin, "device"):
            orig_mm_dev = _dm.ModelMixin.device.fget

            def _ligma_mm_device(self: Any) -> Any:
                staged = getattr(self, "_ligma_staged_device", None)
                if staged is not None:
                    return staged
                return orig_mm_dev(self)

            _dm.ModelMixin.device = property(_ligma_mm_device)
    except Exception:
        pass
    try:
        from transformers import modeling_utils as _tm

        if hasattr(_tm, "PreTrainedModel") and hasattr(_tm.PreTrainedModel, "device"):
            orig_ptm_dev = _tm.PreTrainedModel.device.fget

            def _ligma_ptm_device(self: Any) -> Any:
                staged = getattr(self, "_ligma_staged_device", None)
                if staged is not None:
                    return staged
                return orig_ptm_dev(self)

            _tm.PreTrainedModel.device = property(_ligma_ptm_device)
    except Exception:
        pass


def _resolve_local_snapshot_dir(model_id: str) -> Path | None:
    """Resolves `model_id` to a local snapshot directory if already cached or on disk."""
    p = Path(model_id)
    if p.is_dir():
        return p
    try:
        from huggingface_hub import snapshot_download

        snap = snapshot_download(model_id, local_files_only=True)
        snap_p = Path(snap)
        if snap_p.is_dir():
            return snap_p
    except Exception:
        pass
    return None


def _estimate_snapshot_weight_bytes(snapshot_dir: Path) -> int:
    total = 0
    try:
        for root, _, files in os.walk(snapshot_dir):
            for fname in files:
                low = fname.lower()
                if low.endswith((".safetensors", ".bin", ".pt", ".pth", ".gguf")):
                    try:
                        total += os.path.getsize(os.path.realpath(os.path.join(root, fname)))
                    except OSError:
                        pass
    except OSError:
        return 0
    return total


def should_use_disk_staged_unload(
    system: dict[str, Any],
    device: str,
    *,
    model_id: str | None = None,
    host_ram_bytes: int | None = None,
) -> bool:
    """Returns True when multi-component pipelines should truly load/unload heavy components
    between stages (freeing RAM/Metal between Text Encoder -> Transformer -> VAE) instead of
    retaining all components simultaneously in RAM."""
    mode = str(system.get("offload_mode", "sequential_cpu")).lower()
    if mode == "none":
        return False
    if mode == "staged_unload":
        return True
    if not bool(system.get("precompute_and_unload_text_encoder", True)):
        return False
    dev_lower = device.lower()
    if dev_lower == "mps":
        return True
    # On non-MPS hosts (CUDA/CPU), also enable true disk-backed staged unload when the cached
    # model's weights exceed 55% of host physical RAM so CPU offloading cannot exhaust host RAM.
    if model_id:
        snap = _resolve_local_snapshot_dir(model_id)
        if snap is not None:
            ram = detect_host_ram_bytes() if host_ram_bytes is None else int(host_ram_bytes)
            if ram > 0 and _estimate_snapshot_weight_bytes(snap) > int(ram * 0.55):
                return True
    return False


def _is_module_evicted(mod: Any) -> bool:
    if getattr(mod, "_ligma_staged_evicted", False):
        return True
    if not hasattr(mod, "parameters"):
        return False
    try:
        for p in mod.parameters():
            if getattr(getattr(p, "device", None), "type", None) == "meta":
                return True
    except Exception:
        pass
    return False


def _is_quantized_module(mod: Any) -> bool:
    if getattr(mod, "is_quantized", False) or getattr(mod, "quantization_method", None):
        return True
    if hasattr(mod, "parameters"):
        try:
            for idx, p in enumerate(mod.parameters()):
                cls_name = type(p).__name__.lower()
                if "gguf" in cls_name or "4bit" in cls_name or "8bit" in cls_name:
                    return True
                if idx >= 16:
                    break
        except Exception:
            pass
    return False


def evict_module_to_meta(
    mod: Any,
    torch_mod: Any,
    *,
    staged_device: Any = None,
    min_tensor_bytes: int = _EVICT_MIN_TENSOR_BYTES,
) -> int:
    """Replaces large parameters/buffers in `mod` with 0-byte `meta` tensors, freeing RAM and
    Metal/CUDA memory while keeping `mod.config`, `mod.dtype`, hooks, and submodule structure."""
    if not hasattr(mod, "modules"):
        return 0
    _ensure_staged_device_property_patch()
    nn_mod = getattr(torch_mod, "nn", None)
    param_cls = getattr(nn_mod, "Parameter", None)
    freed = 0
    for sub in mod.modules():
        params = getattr(sub, "_parameters", None)
        if isinstance(params, dict):
            for pname, p in list(params.items()):
                if p is None:
                    continue
                if getattr(getattr(p, "device", None), "type", None) == "meta":
                    continue
                try:
                    nbytes = int(p.numel()) * int(p.element_size())
                except Exception:
                    continue
                if nbytes >= min_tensor_bytes:
                    meta_t = torch_mod.empty(p.shape, dtype=p.dtype, device="meta")
                    params[pname] = (
                        param_cls(meta_t, requires_grad=False) if param_cls is not None else meta_t
                    )
                    freed += nbytes
        buffers = getattr(sub, "_buffers", None)
        if isinstance(buffers, dict):
            for bname, b in list(buffers.items()):
                if b is None:
                    continue
                if getattr(getattr(b, "device", None), "type", None) == "meta":
                    continue
                try:
                    nbytes = int(b.numel()) * int(b.element_size())
                except Exception:
                    continue
                if nbytes >= min_tensor_bytes:
                    buffers[bname] = torch_mod.empty(b.shape, dtype=b.dtype, device="meta")
                    freed += nbytes
    if staged_device is not None:
        try:
            mod._ligma_staged_device = staged_device
        except Exception:
            pass
    try:
        mod._ligma_staged_evicted = True
    except Exception:
        pass
    return freed


def _copy_real_module_into_skeleton(skel: Any, real_mod: Any, torch_mod: Any) -> None:
    """Transfers parameters, persistent & non-persistent buffers, plain tensor attributes,
    and tied weights from `real_mod` into `skel` in place (preserving hooks & submodule refs)."""
    sd = real_mod.state_dict()
    try:
        skel.load_state_dict(sd, assign=True)
    except TypeError:
        skel.load_state_dict(sd)
    except RuntimeError:
        skel.load_state_dict(sd, strict=False, assign=True)

    tensor_cls = getattr(torch_mod, "Tensor", None)
    real_mods = dict(real_mod.named_modules())
    for mname, mskel in skel.named_modules():
        mreal = real_mods.get(mname)
        if mreal is None:
            continue
        for bname, buf in getattr(mreal, "_buffers", {}).items():
            if buf is not None:
                mskel._buffers[bname] = buf
        if tensor_cls is not None:
            for attr, val in list(getattr(mskel, "__dict__", {}).items()):
                if (
                    isinstance(val, tensor_cls)
                    and getattr(getattr(val, "device", None), "type", None) == "meta"
                    and hasattr(mreal, attr)
                ):
                    real_val = getattr(mreal, attr)
                    if isinstance(real_val, tensor_cls):
                        setattr(mskel, attr, real_val)
    if hasattr(skel, "tie_weights") and callable(skel.tie_weights):
        try:
            skel.tie_weights()
        except Exception:
            pass


def _save_module_spill(comp_name: str, mod: Any, pipe: Any, torch_mod: Any) -> Path | None:
    """Saves an in-memory/LoRA-modified module's state dict once to a per-pipeline temp file
    so it can be evicted from RAM and restored identically on its next stage activation."""
    spill_dir = getattr(pipe, "_ligma_staged_tempdir", None)
    if spill_dir is None:
        spill_dir = tempfile.mkdtemp(prefix="ligma_staged_")
        pipe._ligma_staged_tempdir = spill_dir
    spill_map = getattr(pipe, "_ligma_staged_spills", None)
    if not isinstance(spill_map, dict):
        spill_map = {}
        pipe._ligma_staged_spills = spill_map
    existing = spill_map.get(comp_name)
    if existing is not None and Path(existing).is_file() and not getattr(mod, "_ligma_staged_dirty", False):
        return Path(existing)
    state_dict = {k: v.detach().to("cpu").contiguous() for k, v in mod.state_dict().items()}
    try:
        from safetensors.torch import save_file

        path = Path(spill_dir) / f"{comp_name}.safetensors"
        save_file(state_dict, str(path))
        spill_map[comp_name] = str(path)
        mod._ligma_staged_dirty = False
        return path
    except Exception:
        try:
            path = Path(spill_dir) / f"{comp_name}.pt"
            torch_mod.save(state_dict, str(path))
            spill_map[comp_name] = str(path)
            mod._ligma_staged_dirty = False
            return path
        except Exception:
            return None


def _restore_module_from_spill(spill_path: Path, mod: Any, torch_mod: Any) -> bool:
    try:
        if spill_path.suffix == ".safetensors":
            from safetensors.torch import load_file

            sd = load_file(str(spill_path), device="cpu")
        else:
            sd = torch_mod.load(str(spill_path), map_location="cpu", weights_only=True)
        try:
            mod.load_state_dict(sd, assign=True)
        except TypeError:
            mod.load_state_dict(sd)
        except RuntimeError:
            mod.load_state_dict(sd, strict=False, assign=True)
        if hasattr(mod, "tie_weights") and callable(mod.tie_weights):
            try:
                mod.tie_weights()
            except Exception:
                pass
        return True
    except Exception:
        return False


def materialize_staged_component(
    pipe: Any,
    comp_name: str,
    torch_mod: Any | None = None,
    *,
    target_device: Any = None,
    mark_dirty: bool = False,
) -> Any:
    """Ensures `getattr(pipe, comp_name)` has real materialized weights in memory (used both by
    stage pre-hooks and by `maybe_load_lora` / `maybe_load_ip_adapter` before mutating weights)."""
    comp = getattr(pipe, comp_name, None)
    if comp is None:
        return None
    if torch_mod is None:
        import torch as _torch

        torch_mod = _torch
    specs = getattr(pipe, "_ligma_staged_specs", None)
    spill_map = getattr(pipe, "_ligma_staged_spills", None)
    if _is_module_evicted(comp):
        spill_path_str = spill_map.get(comp_name) if isinstance(spill_map, dict) else None
        restored = False
        if spill_path_str and Path(spill_path_str).is_file():
            emit_active_status(f"Reloading staged {comp_name} from disk...")
            restored = _restore_module_from_spill(Path(spill_path_str), comp, torch_mod)
        if not restored and isinstance(specs, dict) and comp_name in specs:
            emit_active_status(f"Loading staged {comp_name} from cache...")
            reload_fn = specs[comp_name]
            real_mod = reload_fn()
            _copy_real_module_into_skeleton(comp, real_mod, torch_mod)
            del real_mod
            gc.collect()
            restored = True
        if restored:
            try:
                comp._ligma_staged_device = None
                comp._ligma_staged_evicted = False
            except Exception:
                pass
    if mark_dirty:
        try:
            comp._ligma_staged_dirty = True
        except Exception:
            pass
    if target_device is not None and hasattr(comp, "to"):
        comp.to(target_device)
    return comp


def _build_empty_component_skeleton(
    cls: Any,
    snapshot_dir: Path,
    subfolder: str,
    comp_dtype: Any,
    staged_device: Any,
) -> Any | None:
    """Instantiates a 0-byte `meta` skeleton for a diffusers/transformers component using its
    local config so `DiffusionPipeline.from_pretrained` never allocates heavy weights upfront."""
    try:
        from accelerate import init_empty_weights
    except Exception:
        return None
    try:
        with init_empty_weights():
            if hasattr(cls, "load_config") and hasattr(cls, "from_config"):
                cfg = cls.load_config(str(snapshot_dir), subfolder=subfolder)
                skel = cls.from_config(cfg)
            else:
                from transformers import AutoConfig

                cfg = AutoConfig.from_pretrained(str(snapshot_dir), subfolder=subfolder)
                if hasattr(cls, "_from_config"):
                    skel = cls._from_config(cfg)
                else:
                    skel = cls(cfg)
        if comp_dtype is not None and hasattr(skel, "to"):
            skel.to(dtype=comp_dtype)
        _ensure_staged_device_property_patch()
        skel._ligma_staged_device = staged_device
        skel._ligma_staged_evicted = True
        return skel
    except Exception:
        return None


def staged_from_pretrained(
    pipeline_cls: Any,
    model_id: str,
    *,
    device: str,
    dtype: Any,
    system: dict[str, Any],
    component_dtypes: dict[str, Any] | None = None,
    **load_kwargs: Any,
) -> Any:
    """Loads a `DiffusionPipeline` with true zero-peak staged component loading when
    `should_use_disk_staged_unload(...)` is active.

    Heavy `nn.Module` components (`text_encoder*`, `transformer*`, `unet`, `vae`, `audio_vae`,
    `vocoder`, `language_model`, `image_encoder`, `connectors`, `projection_model`) are built as
    0-byte `meta` skeletons during pipeline initialization and materialized on demand one stage
    at a time via their official `cls.from_pretrained(..., low_cpu_mem_usage=True)`, then evicted
    back to `meta` before the next stage runs — preventing unified-memory / low-RAM swap panics.
    Falls back transparently to `pipeline_cls.from_pretrained(model_id, **load_kwargs)` whenever
    staged unload is inactive, the repo isn't cached locally yet, or a component uses custom
    quantization kwargs.
    """
    import torch

    if not should_use_disk_staged_unload(system, device, model_id=model_id):
        return pipeline_cls.from_pretrained(model_id, **load_kwargs)

    # Quantized BnB/custom loaders handle their own placement; don't bypass quantization_config.
    if load_kwargs.get("quantization_config") is not None:
        return pipeline_cls.from_pretrained(model_id, **load_kwargs)

    snap = _resolve_local_snapshot_dir(model_id)
    if snap is None or not (snap / "model_index.json").is_file():
        return pipeline_cls.from_pretrained(model_id, **load_kwargs)

    try:
        model_index = json.loads((snap / "model_index.json").read_text(encoding="utf-8"))
    except Exception:
        return pipeline_cls.from_pretrained(model_id, **load_kwargs)
    if not isinstance(model_index, dict):
        return pipeline_cls.from_pretrained(model_id, **load_kwargs)

    heavy_set = set(_MPS_STAGE_COMPONENT_NAMES)
    staged_device = torch.device(device)
    overrides: dict[str, Any] = {}
    staged_specs: dict[str, Callable[[], Any]] = {}
    variant = load_kwargs.get("variant")
    comp_dtype_map = component_dtypes or {}

    for comp_name, spec in model_index.items():
        if comp_name.startswith("_") or comp_name not in heavy_set or comp_name in load_kwargs:
            continue
        if not isinstance(spec, list) or len(spec) != 2:
            continue
        lib_name, cls_name = spec
        if not lib_name or not cls_name:
            continue
        if not (snap / comp_name).is_dir():
            continue
        try:
            mod = importlib.import_module(str(lib_name))
            cls = getattr(mod, str(cls_name))
        except Exception:
            continue
        comp_dtype = comp_dtype_map.get(comp_name, dtype)
        skel = _build_empty_component_skeleton(cls, snap, comp_name, comp_dtype, staged_device)
        if skel is None:
            continue
        overrides[comp_name] = skel

        def _make_loader(
            _cls: Any = cls,
            _snap: str = str(snap),
            _sub: str = comp_name,
            _dt: Any = comp_dtype,
            _var: Any = variant,
        ) -> Callable[[], Any]:
            def _load() -> Any:
                kw: dict[str, Any] = {"subfolder": _sub, "low_cpu_mem_usage": True}
                if _dt is not None:
                    kw["torch_dtype"] = _dt
                if _var is not None:
                    kw["variant"] = _var
                try:
                    return _cls.from_pretrained(_snap, **kw)
                except TypeError:
                    kw.pop("low_cpu_mem_usage", None)
                    return _cls.from_pretrained(_snap, **kw)

            return _load

        staged_specs[comp_name] = _make_loader()

    if not overrides:
        return pipeline_cls.from_pretrained(model_id, **load_kwargs)

    emit_active_status(f"Preparing staged pipeline ({len(overrides)} on-demand components)...")
    merged_kwargs = dict(load_kwargs)
    merged_kwargs.update(overrides)
    try:
        pipe = pipeline_cls.from_pretrained(str(snap), **merged_kwargs)
    except Exception as exc:
        sys.stderr.write(
            f"[ligma-worker] staged_from_pretrained fallback to standard load for `{model_id}`: {exc}\n"
        )
        return pipeline_cls.from_pretrained(model_id, **load_kwargs)

    pipe._ligma_staged_specs = staged_specs
    pipe._ligma_staged_target_device = staged_device
    return pipe


def _has_tensor_on_device(obj: Any, target_dev_type: str, torch_mod: Any) -> bool:
    tensor_cls = getattr(torch_mod, "Tensor", None)
    if tensor_cls is not None and isinstance(obj, tensor_cls):
        return getattr(getattr(obj, "device", None), "type", None) == target_dev_type
    if isinstance(obj, (list, tuple)):
        return any(_has_tensor_on_device(v, target_dev_type, torch_mod) for v in obj)
    if isinstance(obj, dict):
        return any(_has_tensor_on_device(v, target_dev_type, torch_mod) for v in obj.values())
    return False


def _place_modular_component(
    comp: Any,
    comp_name: str,
    device: str,
    system: dict[str, Any],
    torch_mod: Any,
) -> None:
    """Places a single freshly loaded ModularPipeline heavy component on `device`, using
    group/CPU offload on low-VRAM CUDA cards when the component alone would exceed free VRAM."""
    if not hasattr(comp, "to"):
        return
    if is_cuda_device(device) and str(system.get("offload_mode", "sequential_cpu")).lower() != "none":
        comp_bytes = 0
        try:
            if hasattr(comp, "get_memory_footprint"):
                comp_bytes = int(comp.get_memory_footprint())
        except Exception:
            comp_bytes = 0
        free_bytes = 0
        try:
            if hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
                free_bytes, _total = torch_mod.cuda.mem_get_info(cuda_device_index(device))
        except Exception:
            free_bytes = 0
        # If this single component exceeds 85% of free CUDA VRAM (e.g. 62 GB MiniMax-H3
        # text_encoder or transformer on a 24 GB GPU), apply leaf-level group offload to it.
        if free_bytes > 0 and comp_bytes > int(free_bytes * 0.85):
            offloaded = False
            try:
                from diffusers.hooks import apply_group_offloading

                apply_group_offloading(
                    comp,
                    onload_device=torch_mod.device(device),
                    offload_device=torch_mod.device("cpu"),
                    offload_type="leaf_level",
                    non_blocking=bool(system.get("group_offload_non_blocking", True)),
                    use_stream=bool(system.get("group_offload_use_stream", False)),
                    low_cpu_mem_usage=True,
                )
                offloaded = True
            except Exception:
                try:
                    from accelerate import cpu_offload

                    cpu_offload(comp, execution_device=torch_mod.device(device))
                    offloaded = True
                except Exception:
                    offloaded = False
            if offloaded:
                return
    emit_active_status(f"Moving {comp_name} to {device}...")
    comp.to(device)


def run_modular_pipeline_staged(
    pipe: Any,
    call_kwargs: dict[str, Any],
    *,
    device: str,
    dtype: Any,
    system: dict[str, Any],
    tuning: dict[str, Any],
    output: str | list[str] | None = None,
    skip_blocks: set[str] | None = None,
    preloaded_components: set[str] | None = None,
    on_before_denoise: Callable[[Any], list[Any]] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> Any:
    """Executes any Diffusers `ModularPipeline` strictly one heavy stage at a time using
    `pipe.load_components(names=...)` and `pipe.unload_components(names=...)`.

    Guarantees that massive multi-component modular pipelines (such as MiniMax-H3's 62 GB
    Qwen3-VL + 62 GB DiT + 10 GB VAE, or FLUX.3's 9 GB Qwen3-VL + 11 GB DiT) never hold two
    heavy components in unified RAM simultaneously — cutting peak memory to the single active
    component (~70 GB instead of ~134 GB for MiniMax-H3).
    """
    import torch
    from diffusers.modular_pipelines.modular_pipeline import PipelineState

    from .lora import maybe_load_lora

    heavy_set = set(_MPS_STAGE_COMPONENT_NAMES)
    locked = set(preloaded_components or ())
    skipped = set(skip_blocks or ())
    comp_specs = getattr(pipe, "_component_specs", {}) or {}

    # 1. Load lightweight (non-heavy) components once (tokenizers, processors, schedulers, etc.).
    light_to_load = [
        name
        for name, spec in comp_specs.items()
        if name not in heavy_set
        and getattr(spec, "default_creation_method", None) == "from_pretrained"
        and getattr(spec, "pretrained_model_name_or_path", None) is not None
        and getattr(pipe, name, None) is None
    ]
    if light_to_load:
        pipe.load_components(names=light_to_load, dtype=dtype)

    # 2. Initialize PipelineState identically to `ModularPipeline.__call__`.
    state = PipelineState()
    passed_kwargs = dict(call_kwargs)
    for expected_input_param in pipe._blocks.inputs:
        name = expected_input_param.name
        default = expected_input_param.default
        kwargs_type = expected_input_param.kwargs_type
        if name in passed_kwargs:
            state.set(name, passed_kwargs.pop(name), kwargs_type)
        elif kwargs_type is not None and kwargs_type in passed_kwargs:
            for k, v in passed_kwargs.pop(kwargs_type).items():
                state.set(k, v, kwargs_type)
        elif name is not None and name not in state.values and default is not None:
            state.set(name, default, kwargs_type)

    sub_items = list(pipe._blocks.sub_blocks.items())
    dev_type = torch.device(device).type
    exec_device = torch.device(device)
    parked_keys: set[str] = set()
    active_heavy: set[str] = set()
    lora_applied_components: set[str] = set()
    denoise_handles: list[Any] = []

    def _needed_heavy_for_index(idx: int) -> list[str]:
        bname, blk = sub_items[idx]
        direct = [
            spec.name
            for spec in getattr(blk, "expected_components", [])
            if spec.name in heavy_set and spec.name in comp_specs
        ]
        if direct:
            return direct
        # For zero-component prep sub-blocks inside `denoise.*` (e.g. `denoise.prepare_latents`),
        # look ahead to the upcoming denoiser block so `pipe._execution_device` already resolves
        # to `device` and allocates latents on `device` without needing the previous stage resident.
        if bname.startswith("denoise.") or bname == "denoise":
            for next_bname, next_blk in sub_items[idx + 1 :]:
                if not (next_bname.startswith("denoise.") or next_bname == "denoise"):
                    break
                nxt = [
                    spec.name
                    for spec in getattr(next_blk, "expected_components", [])
                    if spec.name in heavy_set and spec.name in comp_specs
                ]
                if nxt:
                    return nxt
        return []

    def _park_state_tensors_to_cpu() -> None:
        stores = [state.values]
        inter = getattr(state, "intermediates", None)
        if isinstance(inter, dict) and inter is not state.values:
            stores.append(inter)
        for store in stores:
            for k, v in list(store.items()):
                if _has_tensor_on_device(v, dev_type, torch):
                    store[k] = _move_tensors_to_device(v, torch.device("cpu"), torch)
                    parked_keys.add(k)

    def _restore_parked_tensors_to_device(input_names: set[str] | None = None) -> None:
        if not parked_keys:
            return
        stores = [state.values]
        inter = getattr(state, "intermediates", None)
        if isinstance(inter, dict) and inter is not state.values:
            stores.append(inter)
        for k in list(parked_keys):
            if input_names is not None and k not in input_names:
                continue
            moved = False
            for store in stores:
                if k in store:
                    store[k] = _move_tensors_to_device(store[k], exec_device, torch)
                    moved = True
            if moved:
                parked_keys.discard(k)

    def _unload_heavy(names: list[str]) -> None:
        if not names:
            return
        _park_state_tensors_to_cpu()
        removable = [n for n in names if n not in locked]
        kept_locked = [n for n in names if n in locked]
        for cname in kept_locked:
            comp = getattr(pipe, cname, None)
            if comp is not None and hasattr(comp, "to"):
                try:
                    comp.to("cpu")
                except Exception:
                    pass
        if removable:
            for cname in removable:
                comp = getattr(pipe, cname, None)
                if comp is not None:
                    release_pipeline_hooks(comp)
            pipe.unload_components(removable)
            for cname in removable:
                active_heavy.discard(cname)
                lora_applied_components.discard(cname)
        cleanup_gpu()

    try:
        with torch.inference_mode():
            for idx, (block_name, block) in enumerate(sub_items):
                if is_cancelled is not None and is_cancelled():
                    raise CancelledError(f"cancelled before modular stage `{block_name}`")
                if block_name in skipped:
                    continue

                needed = _needed_heavy_for_index(idx)
                needed_set = set(needed)

                # Unload any currently resident heavy components not needed by this stage BEFORE
                # loading the next heavy component so RAM never peaks at 2x components.
                if needed_set:
                    currently_loaded = [
                        n
                        for n in heavy_set
                        if getattr(pipe, n, None) is not None and n not in needed_set
                    ]
                    if currently_loaded:
                        emit_active_status(
                            f"Unloading {', '.join(sorted(currently_loaded))} to free memory..."
                        )
                        _unload_heavy(currently_loaded)

                    missing = [n for n in needed if getattr(pipe, n, None) is None]
                    if missing:
                        emit_active_status(f"Loading staged {', '.join(missing)}...")
                        pipe.load_components(names=missing, dtype=dtype)

                    tx_names = [
                        n
                        for n in needed
                        if n in ("transformer", "transformer_ref", "transformer_2", "unet")
                        and n not in lora_applied_components
                    ]
                    if tx_names:
                        maybe_load_lora(pipe, tuning, system)
                        lora_applied_components.update(tx_names)

                    if any(n in ("vae", "audio_vae") for n in needed):
                        apply_vae_memory_opts(pipe, system)

                    for cname in needed:
                        comp = getattr(pipe, cname, None)
                        if comp is not None and cname not in active_heavy:
                            _place_modular_component(comp, cname, device, system, torch)
                            active_heavy.add(cname)

                    if on_before_denoise is not None and (
                        block_name == "denoise"
                        or block_name.endswith(".denoise")
                        or any(
                            n in ("transformer", "transformer_ref", "transformer_2", "unet")
                            for n in needed
                        )
                    ):
                        if not denoise_handles:
                            denoise_handles = list(on_before_denoise(pipe) or [])

                block_input_names = {
                    p.name for p in getattr(block, "inputs", []) if getattr(p, "name", None)
                }
                if parked_keys:
                    if block_input_names:
                        _restore_parked_tensors_to_device(block_input_names)
                    elif needed_set:
                        _restore_parked_tensors_to_device(None)
                # Ensure nested denoiser_input_fields dicts also move back to device before denoise.
                if parked_keys and (block_name == "denoise" or block_name.endswith(".denoise")):
                    _restore_parked_tensors_to_device(None)

                _, state = block(pipe, state)

                if is_cancelled is not None and is_cancelled():
                    raise CancelledError(f"cancelled after modular stage `{block_name}`")
    finally:
        for h in denoise_handles:
            try:
                h.remove()
            except Exception:
                pass
        denoise_handles.clear()
        for component in list(getattr(pipe, "components", {}).values()):
            if component is not None and hasattr(component, "_reset_stateful_cache"):
                try:
                    component._reset_stateful_cache()
                except Exception:
                    pass
        # Unload the final stage's heavy components so idle unified RAM returns to ~0 GB
        # (and next item starts clean without holding stale VAE/transformer weights).
        final_heavy = [n for n in heavy_set if getattr(pipe, n, None) is not None]
        if final_heavy:
            _unload_heavy(final_heavy)

    if output is None:
        return state
    if isinstance(output, str):
        return state.get(output)
    if isinstance(output, (list, tuple)):
        return state.get(output)
    raise ValueError(f"Output '{output}' is not a valid output type")


def enable_mps_staged_offload(
    pipe: Any,
    torch_mod: Any,
    *,
    target_device: Any = None,
    system: dict[str, Any] | None = None,
) -> list[str]:
    """Unified-memory & low-RAM component staging (`OffloadMode::StagedUnload` / MPS).

    When disk-backed staged unload is active (either via `staged_from_pretrained` zero-RAM
    skeletons OR when `should_use_disk_staged_unload(system, device)` holds on real PyTorch
    modules), inactive heavy components are **evicted completely from RAM/Metal** (`meta`
    placeholders) between stages and reloaded on demand from the local HF cache (or temp spill
    file for LoRA/GGUF-modified weights). Peak memory is bounded by the single active component
    rather than the sum of all components.

    Falls back to lightweight CPU<->MPS component staging for small/mock pipelines or when
    `precompute_and_unload_text_encoder` is explicitly disabled.
    """
    dev_str = str(target_device) if target_device is not None else "mps"
    staged_specs = getattr(pipe, "_ligma_staged_specs", None)
    has_staged_specs = isinstance(staged_specs, dict) and len(staged_specs) > 0
    nn_module_cls = getattr(getattr(torch_mod, "nn", None), "Module", None)

    components: list[tuple[str, Any]] = []
    seen_names: set[str] = set()
    for name in _MPS_STAGE_COMPONENT_NAMES:
        comp = getattr(pipe, name, None)
        if comp is not None and hasattr(comp, "to") and hasattr(comp, "register_forward_pre_hook"):
            components.append((name, comp))
            seen_names.add(name)
    pipe_comps = getattr(pipe, "components", None)
    if isinstance(pipe_comps, dict):
        for name, comp in pipe_comps.items():
            if (
                name not in seen_names
                and comp is not None
                and hasattr(comp, "to")
                and hasattr(comp, "register_forward_pre_hook")
            ):
                components.append((name, comp))
                seen_names.add(name)

    real_torch_modules = (
        nn_module_cls is not None
        and any(isinstance(c, nn_module_cls) for _, c in components)
    )
    use_disk_evict = has_staged_specs or (
        real_torch_modules
        and system is not None
        and should_use_disk_staged_unload(system, dev_str)
        and len(components) >= 2
    )

    if not use_disk_evict and dev_str.startswith("mps") and _supports_native_mps_cpu_offload(pipe):
        try:
            pipe.enable_model_cpu_offload(device="mps")
            staged = [
                name
                for name in _MPS_STAGE_COMPONENT_NAMES
                if getattr(pipe, name, None) is not None
            ]
            return staged
        except Exception as exc:
            sys.stderr.write(
                f"[ligma-worker] enable_model_cpu_offload(device='mps') fallback to manual staging: {exc}\n"
            )

    if not components:
        if hasattr(pipe, "to"):
            pipe.to(dev_str)
        return []

    exec_device = torch_mod.device(dev_str) if hasattr(torch_mod, "device") else dev_str
    state: dict[str, Any] = {"active_name": None, "active_mod": None}
    handles: list[Any] = []
    hook_comps: list[Any] = []
    staged_names: list[str] = []

    def _evict_component(cname: str, cmod: Any) -> None:
        if use_disk_evict and not _is_quantized_module(cmod) and nn_module_cls is not None and isinstance(cmod, nn_module_cls):
            has_cache_loader = isinstance(staged_specs, dict) and cname in staged_specs
            is_dirty = bool(getattr(cmod, "_ligma_staged_dirty", False))
            if not _is_module_evicted(cmod):
                can_reload = has_cache_loader and not is_dirty
                if not can_reload:
                    spill = _save_module_spill(cname, cmod, pipe, torch_mod)
                    can_reload = spill is not None
                if can_reload:
                    evict_module_to_meta(cmod, torch_mod, staged_device=exec_device)
                    return
        try:
            cmod.to("cpu")
        except Exception:
            pass

    def _clear_exec_cache() -> None:
        gc.collect()
        if dev_str.startswith("mps") and hasattr(torch_mod, "mps") and hasattr(torch_mod.mps, "empty_cache"):
            try:
                if hasattr(torch_mod.mps, "synchronize"):
                    torch_mod.mps.synchronize()
                torch_mod.mps.empty_cache()
            except Exception:
                pass
        elif is_cuda_device(dev_str) and hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
            try:
                torch_mod.cuda.empty_cache()
            except Exception:
                pass
        _trim_process_heap()

    def _activate_stage(comp_name: str, comp_mod: Any) -> None:
        prev_name = state["active_name"]
        prev_mod = state["active_mod"]
        if prev_name == comp_name and not _is_module_evicted(comp_mod):
            return
        if prev_mod is not None and prev_name != comp_name:
            _evict_component(str(prev_name), prev_mod)
            _clear_exec_cache()
        if _is_module_evicted(comp_mod):
            materialize_staged_component(pipe, comp_name, torch_mod, target_device=exec_device)
        else:
            comp_mod.to(exec_device)
        state["active_name"] = comp_name
        state["active_mod"] = comp_mod

    def _make_activator(comp_name: str, comp_mod: Any) -> Callable[[], None]:
        def _activate() -> None:
            _activate_stage(comp_name, comp_mod)

        return _activate

    def _attach_pre_hook(target_mod: Any, comp_name: str, comp_mod: Any) -> None:
        def _pre_hook_kw(_mod: Any, args: Any, kwargs: Any) -> tuple[Any, Any]:
            _activate_stage(comp_name, comp_mod)
            return (
                _move_tensors_to_device(args, exec_device, torch_mod),
                _move_tensors_to_device(kwargs, exec_device, torch_mod),
            )

        def _pre_hook_pos(_mod: Any, args: Any) -> Any:
            _activate_stage(comp_name, comp_mod)
            return _move_tensors_to_device(args, exec_device, torch_mod)

        try:
            handles.append(target_mod.register_forward_pre_hook(_pre_hook_kw, with_kwargs=True))
        except TypeError:
            handles.append(target_mod.register_forward_pre_hook(_pre_hook_pos))

    for name, comp in components:
        if _is_module_evicted(comp):
            try:
                comp._ligma_staged_device = exec_device
            except Exception:
                pass
        elif use_disk_evict:
            _evict_component(name, comp)
        else:
            try:
                comp.to("cpu")
            except Exception:
                continue
        staged_names.append(name)
        if not hasattr(comp, "_hf_hook"):
            try:
                comp._hf_hook = _LigmaMpsExecutionHook(
                    exec_device,
                    on_pre_forward=_make_activator(name, comp),
                    torch_mod=torch_mod,
                )
                hook_comps.append(comp)
            except Exception:
                pass
        _attach_pre_hook(comp, name, comp)
        # Pipelines invoke `vae.encode(...)` / `vae.decode(...)` rather than `vae.__call__`,
        # often entering `post_quant_conv`, `quant_conv`, or `dec_in_proj` before `encoder`/`decoder`;
        # CLAP/VITS text encoders similarly call `get_text_features()` -> `text_model`/`text_projection`
        # without invoking `text_encoder.__call__`. Hook these entry submodules so the parent stages cleanly.
        if name in ("vae", "audio_vae"):
            for sub_attr in _MPS_VAE_ENTRY_SUBMODULES:
                sub = getattr(comp, sub_attr, None)
                if sub is not None and hasattr(sub, "register_forward_pre_hook"):
                    _attach_pre_hook(sub, name, comp)
        elif name.startswith("text_encoder"):
            for sub_attr in _MPS_TEXT_ENCODER_ENTRY_SUBMODULES:
                sub = getattr(comp, sub_attr, None)
                if sub is not None and hasattr(sub, "register_forward_pre_hook"):
                    _attach_pre_hook(sub, name, comp)

    if use_disk_evict:
        _clear_exec_cache()

    pipe._ligma_mps_stage_handles = handles
    pipe._ligma_mps_stage_state = state
    pipe._ligma_mps_hook_comps = hook_comps
    return staged_names


def apply_offload(pipe: Any, torch_mod: Any, system: dict[str, Any], device: str) -> None:
    mode = str(system.get("offload_mode", "sequential_cpu")).lower()
    emit_active_status(
        "Configuring model offload & device staging..."
        if mode != "none"
        else f"Moving pipeline to {device}..."
    )
    has_staged_specs = bool(getattr(pipe, "_ligma_staged_specs", None))
    if not is_cuda_device(device):
        if (device.lower() == "mps" and mode != "none") or mode == "staged_unload" or has_staged_specs:
            enable_mps_staged_offload(pipe, torch_mod, target_device=device, system=system)
            if hasattr(pipe, "enable_attention_slicing"):
                try:
                    pipe.enable_attention_slicing("auto")
                except Exception:
                    pass
            return
        pipe.to(device)
        return
    if mode == "none":
        pipe.to(device)
    elif mode == "staged_unload" or has_staged_specs:
        enable_mps_staged_offload(pipe, torch_mod, target_device=device, system=system)
    elif mode == "model_cpu":
        pipe.enable_model_cpu_offload()
    elif mode == "group_leaf":
        offload_kwargs = dict(
            onload_device=torch_mod.device(device),
            offload_device=torch_mod.device("cpu"),
            offload_type="leaf_level",
            non_blocking=bool(system.get("group_offload_non_blocking", True)),
            use_stream=bool(system.get("group_offload_use_stream", False)),
            low_cpu_mem_usage=True,
        )
        try:
            pipe.enable_group_offload(**offload_kwargs)
        except TypeError:
            offload_kwargs.pop("low_cpu_mem_usage", None)
            pipe.enable_group_offload(**offload_kwargs)
    else:
        pipe.enable_sequential_cpu_offload()


def _trim_process_heap() -> None:
    """Returns freed glibc heap pages back to the OS on Linux so multi-GB offloaded
    models do not remain stranded in heap arenas across batch items or model switches."""
    global _MALLOC_TRIM_FN, _MALLOC_TRIM_CHECKED
    if sys.platform != "linux":
        return
    if not _MALLOC_TRIM_CHECKED:
        _MALLOC_TRIM_CHECKED = True
        try:
            libc = ctypes.CDLL("libc.so.6")
            fn = getattr(libc, "malloc_trim", None)
            if fn is not None:
                fn.argtypes = [ctypes.c_size_t]
                fn.restype = ctypes.c_int
                _MALLOC_TRIM_FN = fn
        except Exception:
            _MALLOC_TRIM_FN = None
    if _MALLOC_TRIM_FN is not None:
        try:
            _MALLOC_TRIM_FN(0)
        except Exception:
            pass


def release_pipeline_hooks(pipe: Any) -> None:
    """Explicitly removes Accelerate and Diffusers HookRegistry hooks (including cyclic
    `GroupOffloadingHook`/`ModuleGroup` references) before dropping a cached pipeline."""
    if pipe is None:
        return
    if hasattr(pipe, "unload") and callable(pipe.unload):
        try:
            pipe.unload()
        except Exception:
            pass
    mps_handles = getattr(pipe, "_ligma_mps_stage_handles", None)
    if isinstance(mps_handles, list):
        for h in mps_handles:
            try:
                h.remove()
            except Exception:
                pass
        mps_handles.clear()
    mps_state = getattr(pipe, "_ligma_mps_stage_state", None)
    if isinstance(mps_state, dict):
        mps_state.clear()
    mps_hook_comps = getattr(pipe, "_ligma_mps_hook_comps", None)
    if isinstance(mps_hook_comps, list):
        for comp in mps_hook_comps:
            if isinstance(getattr(comp, "_hf_hook", None), _LigmaMpsExecutionHook):
                try:
                    delattr(comp, "_hf_hook")
                except Exception:
                    pass
            for attr in ("_ligma_staged_device", "_ligma_staged_evicted", "_ligma_staged_dirty"):
                if hasattr(comp, attr):
                    try:
                        delattr(comp, attr)
                    except Exception:
                        pass
        mps_hook_comps.clear()
    staged_specs = getattr(pipe, "_ligma_staged_specs", None)
    if isinstance(staged_specs, dict):
        staged_specs.clear()
    staged_spills = getattr(pipe, "_ligma_staged_spills", None)
    if isinstance(staged_spills, dict):
        staged_spills.clear()
    staged_tempdir = getattr(pipe, "_ligma_staged_tempdir", None)
    if isinstance(staged_tempdir, str) and staged_tempdir:
        try:
            shutil.rmtree(staged_tempdir, ignore_errors=True)
        except Exception:
            pass
        try:
            pipe._ligma_staged_tempdir = None
        except Exception:
            pass
    if hasattr(pipe, "remove_all_hooks") and callable(pipe.remove_all_hooks):
        try:
            pipe.remove_all_hooks()
        except Exception:
            pass
    components: list[Any] = []
    if hasattr(pipe, "components") and isinstance(pipe.components, dict):
        components.extend(pipe.components.values())
    elif isinstance(pipe, dict):
        components.extend(pipe.values())
    else:
        components.append(pipe)
    for comp in components:
        if comp is None or not hasattr(comp, "modules"):
            continue
        try:
            for mod in comp.modules():
                reg = getattr(mod, "_diffusers_hook", None)
                if reg is not None and hasattr(reg, "remove_hook"):
                    for hook_name in (
                        "group_offloading",
                        "lazy_prefetch_group_offloading",
                        "layer_execution_tracker",
                    ):
                        try:
                            reg.remove_hook(hook_name, recurse=False)
                        except Exception:
                            pass
        except Exception:
            pass


def cleanup_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
        elif (
            hasattr(torch, "backends")
            and hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
            and hasattr(torch, "mps")
            and hasattr(torch.mps, "empty_cache")
        ):
            if hasattr(torch.mps, "synchronize"):
                try:
                    torch.mps.synchronize()
                except Exception:
                    pass
            torch.mps.empty_cache()
    except ImportError:
        pass
    mx = sys.modules.get("mlx.core")
    if mx is not None:
        clear_fn = getattr(mx, "clear_cache", None) or getattr(
            getattr(mx, "metal", None), "clear_cache", None
        )
        if callable(clear_fn):
            try:
                clear_fn()
            except Exception:
                pass
    _trim_process_heap()


def switch_pipeline_class(target_cls: Any, pipe: Any) -> Any:
    """Re-wraps an already-loaded Diffusers pipeline as `target_cls` (e.g. T2V <-> I2V or
    T2I <-> Img2Img) WITHOUT calling `new_pipeline.to(dtype=torch.float32)`.

    In Diffusers, `target_cls.from_pipe(pipe)` defaults `dtype` to `torch.float32` and invokes
    `new_pipeline.to(dtype=dtype)` in place — silently doubling RAM/VRAM on BF16/FP16 models
    (or downcasting Wan's FP32 VAE if `dtype=bfloat16` is forced) and dropping `_all_hooks`
    needed by `maybe_free_model_hooks()` under `model_cpu` offload.
    """
    if isinstance(pipe, target_cls):
        return pipe
    if not hasattr(pipe, "components") or not hasattr(target_cls, "_get_signature_keys"):
        return target_cls.from_pipe(pipe)

    import inspect

    original_config = dict(getattr(pipe, "config", {}) or {})
    expected_modules, optional_kwargs = target_cls._get_signature_keys(target_cls)
    params = inspect.signature(target_cls.__init__).parameters
    true_optional = {
        k for k, v in params.items() if v.default != inspect._empty and k in expected_modules
    }
    optional_components = set(getattr(pipe, "_optional_components", None) or ())
    optional_components |= set(getattr(target_cls, "_optional_components", None) or ())
    pretrained_name = original_config.pop("_name_or_path", None)

    init_kwargs: dict[str, Any] = {}
    for name, comp in pipe.components.items():
        if name in expected_modules:
            init_kwargs[name] = comp
    for k in optional_kwargs:
        if k in original_config and k not in init_kwargs:
            init_kwargs[k] = original_config[k]
        elif f"_{k}" in original_config and k not in init_kwargs:
            init_kwargs[k] = original_config.pop(f"_{k}")

    missing = set(expected_modules) - optional_components - set(init_kwargs.keys()) - true_optional
    if missing:
        raise ValueError(
            f"Pipeline {target_cls.__name__} missing required components from "
            f"{type(pipe).__name__}: {sorted(missing)}"
        )

    new_pipe = target_cls(**init_kwargs)
    if pretrained_name is not None and hasattr(new_pipe, "register_to_config"):
        new_pipe.register_to_config(_name_or_path=pretrained_name)
    unused = {
        f"{'' if k.startswith('_') else '_'}{k}": v
        for k, v in original_config.items()
        if k not in init_kwargs
    }
    if unused and hasattr(new_pipe, "register_to_config"):
        new_pipe.register_to_config(**unused)

    for attr in (
        "_all_hooks",
        "_offload_device",
        "_offload_gpu_id",
        "_ligma_mps_stage_handles",
        "_ligma_mps_stage_state",
        "_ligma_mps_hook_comps",
        "_ligma_staged_specs",
        "_ligma_staged_spills",
        "_ligma_staged_tempdir",
        "_ligma_staged_target_device",
    ):
        if hasattr(pipe, attr):
            setattr(new_pipe, attr, getattr(pipe, attr))
    return new_pipe

