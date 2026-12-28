"""Shared utilities for the ligma local Python diffusion worker.

Note: call `configure_cuda_env(system)` before importing `torch` so
`PYTORCH_CUDA_ALLOC_CONF` takes effect on process startup.
"""

from __future__ import annotations

import ctypes
import gc
import json
import os
import re
import sys
import threading
from pathlib import Path
from typing import Any, Callable

_PROTO_LOCK = threading.Lock()
_PROTO_OUT: Any = None
_MALLOC_TRIM_FN: Any = None
_MALLOC_TRIM_CHECKED = False
_ACTIVE_STATUS_JOB_ID: int | None = None


def set_active_status_job_id(job_id: int | None) -> None:
    """Tracks the currently executing worker `job_id` for stage status notifications."""
    global _ACTIVE_STATUS_JOB_ID
    _ACTIVE_STATUS_JOB_ID = job_id


def emit_active_status(message: str) -> None:
    """Emits a `status` protocol event for the active job (no-op when invoked outside a job)."""
    if _ACTIVE_STATUS_JOB_ID is None:
        return
    try:
        sys.stderr.flush()
    except Exception:
        pass
    emit_event({"id": _ACTIVE_STATUS_JOB_ID, "event": "status", "message": message})


def attach_stage_status_hooks(
    pipe: Any,
    on_stage: Callable[[str, str], None],
) -> list[Any]:
    """Attaches lightweight temporary `forward_pre_hook`s to report major pipeline phases
    (`text_encoder`, `vae.encoder`, `transformer`/`unet`, `transformer_2`, `vae.decoder`)
    immediately BEFORE offload hooks transfer multi-GB weights or compile GPU kernels.

    Each stage fires only on transitions (never per denoising step), and all returned handles
    must be removed in a `finally:` block so no references persist on cached pipelines.
    """
    if pipe is None or type(pipe).__name__ == "MlxPipelineHandle":
        return []

    handles: list[Any] = []
    state: dict[str, Any] = {"stage": None, "denoised": False}

    def _hook_module(
        mod: Any, stage_key: str, kind: str, msg: str, require_denoised: bool = False
    ) -> None:
        if mod is None or not hasattr(mod, "register_forward_pre_hook"):
            return

        def _pre(_m: Any, _args: Any) -> None:
            if require_denoised and not state["denoised"]:
                return
            if state["stage"] == stage_key:
                return
            state["stage"] = stage_key
            if stage_key in ("transformer", "transformer_2"):
                state["denoised"] = True
            on_stage(kind, msg)

        try:
            handles.append(mod.register_forward_pre_hook(_pre))
        except Exception:
            pass

    for te_name in ("text_encoder", "text_encoder_2", "text_encoder_3", "text_encoder_4"):
        _hook_module(getattr(pipe, te_name, None), "text_encoder", "status", "Encoding prompt...")
    _hook_module(
        getattr(pipe, "language_model", None),
        "language_model",
        "status",
        "Encoding prompt (language model)...",
    )
    _hook_module(
        getattr(pipe, "image_encoder", None),
        "image_encoder",
        "status",
        "Encoding reference image...",
    )
    vae = getattr(pipe, "vae", None)
    if vae is not None:
        _hook_module(
            getattr(vae, "encoder", None),
            "vae_encode",
            "status",
            "Encoding input frames (VAE)...",
        )
    _hook_module(
        getattr(pipe, "transformer", None) or getattr(pipe, "unet", None),
        "transformer",
        "status",
        "Starting denoising (staging model & compiling GPU kernels)...",
    )
    _hook_module(
        getattr(pipe, "transformer_2", None),
        "transformer_2",
        "progress",
        "Switching to Low-Noise expert...",
    )
    if vae is not None:
        _hook_module(
            getattr(vae, "decoder", None),
            "vae_decode",
            "progress",
            "Decoding output (VAE)...",
            require_denoised=True,
        )
    audio_vae = getattr(pipe, "audio_vae", None)
    if audio_vae is not None:
        _hook_module(
            getattr(audio_vae, "decoder", None),
            "audio_vae_decode",
            "progress",
            "Decoding audio (VAE)...",
            require_denoised=True,
        )
    _hook_module(
        getattr(pipe, "vocoder", None),
        "vocoder",
        "progress",
        "Synthesizing audio waveform (vocoder)...",
        require_denoised=True,
    )
    return handles


class CancelledError(RuntimeError):
    """Raised cooperatively inside step callbacks when the user cancels a run."""


def init_protocol_stdout() -> None:
    """Duplicates fd 1 for exclusive JSONL protocol output and redirects stdout -> stderr
    so third-party Python/C `print()` calls can never corrupt the Rust <-> Python JSONL stream."""
    global _PROTO_OUT
    if _PROTO_OUT is not None:
        return
    try:
        dup_fd = os.dup(1)
        _PROTO_OUT = os.fdopen(dup_fd, "w", encoding="utf-8", buffering=1)
        os.dup2(2, 1)
        sys.stdout = sys.stderr
    except OSError:
        _PROTO_OUT = sys.stdout


def emit_event(payload: dict[str, Any]) -> None:
    """Write a single JSONL event line to the protocol stream and flush immediately."""
    line = json.dumps(payload, ensure_ascii=False) + "\n"
    with _PROTO_LOCK:
        stream = _PROTO_OUT if _PROTO_OUT is not None else sys.stdout
        stream.write(line)
        stream.flush()


def opt_float(d: dict[str, Any], key: str, default: float) -> float:
    """Reads an optional float from `d`, falling back to `default` only when missing or `None`."""
    val = d.get(key)
    return float(default) if val is None else float(val)


def opt_int(d: dict[str, Any], key: str, default: int) -> int:
    """Reads an optional int from `d`, falling back to `default` only when missing or `None`."""
    val = d.get(key)
    return int(default) if val is None else int(val)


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
    tx = getattr(pipe, "transformer", None)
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
        frac = system.get("cuda_memory_fraction")
        if isinstance(frac, (int, float)) and 0.1 <= float(frac) <= 1.0:
            try:
                torch_mod.cuda.set_per_process_memory_fraction(
                    float(frac), cuda_device_index(device)
                )
            except Exception as exc:  # pragma: no cover
                sys.stderr.write(f"[ligma-worker] memory fraction note: {exc}\n")
    elif device.lower() == "mps" and hasattr(torch_mod, "mps"):
        frac = system.get("cuda_memory_fraction")
        if (
            isinstance(frac, (int, float))
            and 0.1 <= float(frac) <= 1.0
            and hasattr(torch_mod.mps, "set_per_process_memory_fraction")
        ):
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
    "projection_model",
    "image_encoder",
    "connectors",
    "transformer",
    "transformer_2",
    "unet",
    "vae",
    "audio_vae",
    "vocoder",
)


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
    returns `mps` (instead of `cpu`) when manual MPS staging hooks are active."""

    def __init__(self, execution_device: Any) -> None:
        self.execution_device = execution_device


def enable_mps_staged_offload(pipe: Any, torch_mod: Any) -> list[str]:
    """Unified-memory component staging for Apple Silicon MPS (`OffloadMode::StagedUnload`).

    Keeps inactive heavy components in pageable CPU memory (0 Metal wired bytes) and stages
    only the active component onto `mps`, clearing Metal cache between stages (e.g.
    Text Encoder -> DiT -> VAE, or Wan 2.2 High-Noise -> Low-Noise MoE expert).

    Prefers Diffusers/Accelerate's native `pipe.enable_model_cpu_offload(device="mps")`
    when available (which sets `_execution_device` to `mps:0`, moves incoming tensors, and
    hooks `vae.encode`/`vae.decode`), falling back to hardened manual pre-hooks for custom
    pipelines that lack `model_cpu_offload_seq`.
    """
    if (
        hasattr(pipe, "enable_model_cpu_offload")
        and callable(pipe.enable_model_cpu_offload)
        and getattr(pipe, "model_cpu_offload_seq", None)
    ):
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

    components: list[tuple[str, Any]] = []
    for name in _MPS_STAGE_COMPONENT_NAMES:
        comp = getattr(pipe, name, None)
        if comp is not None and hasattr(comp, "to") and hasattr(comp, "register_forward_pre_hook"):
            components.append((name, comp))
    if not components:
        if hasattr(pipe, "to"):
            pipe.to("mps")
        return []

    mps_device = torch_mod.device("mps") if hasattr(torch_mod, "device") else "mps"
    state: dict[str, Any] = {"active_name": None, "active_mod": None}
    handles: list[Any] = []
    hook_comps: list[Any] = []
    staged_names: list[str] = []

    def _activate_stage(comp_name: str, comp_mod: Any) -> None:
        prev_name = state["active_name"]
        prev_mod = state["active_mod"]
        if prev_name == comp_name:
            return
        if prev_mod is not None:
            try:
                prev_mod.to("cpu")
            except Exception:
                pass
            if hasattr(torch_mod, "mps") and hasattr(torch_mod.mps, "empty_cache"):
                try:
                    torch_mod.mps.empty_cache()
                except Exception:
                    pass
        comp_mod.to("mps")
        state["active_name"] = comp_name
        state["active_mod"] = comp_mod

    def _attach_pre_hook(target_mod: Any, comp_name: str, comp_mod: Any) -> None:
        def _pre_hook_kw(_mod: Any, args: Any, kwargs: Any) -> tuple[Any, Any]:
            _activate_stage(comp_name, comp_mod)
            return (
                _move_tensors_to_device(args, mps_device, torch_mod),
                _move_tensors_to_device(kwargs, mps_device, torch_mod),
            )

        def _pre_hook_pos(_mod: Any, args: Any) -> Any:
            _activate_stage(comp_name, comp_mod)
            return _move_tensors_to_device(args, mps_device, torch_mod)

        try:
            handles.append(target_mod.register_forward_pre_hook(_pre_hook_kw, with_kwargs=True))
        except TypeError:
            handles.append(target_mod.register_forward_pre_hook(_pre_hook_pos))

    for name, comp in components:
        try:
            comp.to("cpu")
        except Exception:
            continue
        staged_names.append(name)
        if not hasattr(comp, "_hf_hook"):
            try:
                setattr(comp, "_hf_hook", _LigmaMpsExecutionHook(mps_device))
                hook_comps.append(comp)
            except Exception:
                pass
        _attach_pre_hook(comp, name, comp)
        # Pipelines invoke `vae.encode(...)` / `vae.decode(...)` rather than `vae.__call__`;
        # hook encoder/decoder submodules too so parent `vae` / `audio_vae` stages onto MPS cleanly.
        if name in ("vae", "audio_vae"):
            for sub_attr in ("encoder", "decoder"):
                sub = getattr(comp, sub_attr, None)
                if sub is not None and hasattr(sub, "register_forward_pre_hook"):
                    _attach_pre_hook(sub, name, comp)

    setattr(pipe, "_ligma_mps_stage_handles", handles)
    setattr(pipe, "_ligma_mps_stage_state", state)
    setattr(pipe, "_ligma_mps_hook_comps", hook_comps)
    return staged_names


def apply_offload(pipe: Any, torch_mod: Any, system: dict[str, Any], device: str) -> None:
    mode = str(system.get("offload_mode", "sequential_cpu")).lower()
    emit_active_status(
        "Configuring model offload & device staging..."
        if mode != "none"
        else f"Moving pipeline to {device}..."
    )
    if not is_cuda_device(device):
        if device.lower() == "mps" and mode != "none":
            enable_mps_staged_offload(pipe, torch_mod)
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
    elif mode in ("model_cpu", "staged_unload"):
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
        mps_hook_comps.clear()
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

    for attr in ("_all_hooks", "_offload_device", "_offload_gpu_id"):
        if hasattr(pipe, attr):
            setattr(new_pipe, attr, getattr(pipe, attr))
    return new_pipe


_VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}


def load_image_or_video_frame(
    path: Path,
    size: tuple[int, int] | None = None,
    which: str = "last",
) -> Any:
    """Loads an image file directly, or extracts the last (or first) RGB frame if `path` is a video.
    Enables seamless `Video 1 -> Video 2` chaining without PIL.UnidentifiedImageError."""
    from PIL import Image, ImageOps

    if path.suffix.lower() in _VIDEO_EXTENSIONS:
        img = None
        # 1. Try OpenCV (`opencv-python-headless`, installed in .venv)
        try:
            import cv2

            cap = cv2.VideoCapture(str(path))
            try:
                if cap.isOpened():
                    if which == "last":
                        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                        if total > 1:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total - 1))
                    ok, frame = cap.read()
                    if not ok and which == "last":
                        # Fallback sequential read to last decodable frame
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        last_f = None
                        while True:
                            r_ok, f = cap.read()
                            if not r_ok:
                                break
                            last_f = f
                        if last_f is not None:
                            ok, frame = True, last_f
                    if ok and frame is not None:
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        img = Image.fromarray(rgb).convert("RGB")
            finally:
                cap.release()
        except Exception:
            pass

        # 2. Try PyAV (`av`)
        if img is None:
            try:
                import av

                with av.open(str(path)) as container:
                    last_frame = None
                    for frame in container.decode(video=0):
                        last_frame = frame
                        if which == "first":
                            break
                    if last_frame is not None:
                        img = last_frame.to_image().convert("RGB")
            except Exception:
                pass

        # 3. Try imageio
        if img is None:
            try:
                import imageio.v3 as iio

                frames = list(iio.imiter(str(path)))
                if frames:
                    chosen = frames[0] if which == "first" else frames[-1]
                    img = Image.fromarray(chosen).convert("RGB")
            except Exception:
                pass

        if img is None:
            raise RuntimeError(f"Failed to extract {which} frame from video `{path}`")
    else:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            img = im.convert("RGB")
            img.load()

    if size is not None and img.size != size:
        img = img.resize(size, Image.Resampling.LANCZOS)
    return img


def load_reference_image(path: Path, max_dim: int = 768, align: int = 16) -> Any:
    """EXIF-transpose (or extract last frame if video), convert to RGB, cap longest edge to `max_dim`, snap to `align` px."""
    from PIL import Image

    img = load_image_or_video_frame(path, size=None, which="last")
    w, h = img.size
    scale = min(max_dim / max(w, h), 1.0) if max_dim > 0 else 1.0
    new_w = max(align, (int(w * scale) // align) * align)
    new_h = max(align, (int(h * scale) // align) * align)
    if (new_w, new_h) != (w, h):
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    return img


def save_generated_images(images: list[Any], out_path: Path, tuning: dict[str, Any]) -> list[Path]:
    """Saves 1 or N generated images (honoring `resize_output`), writing extra batch images
    to `<stem>_b2<ext>`, `<stem>_b3<ext>`, ... so `Num Images > 1` never discards results."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for idx, raw_img in enumerate(images):
        img = maybe_resize_output(raw_img.convert("RGB"), tuning)
        if hasattr(img, "getextrema"):
            try:
                extrema = img.getextrema()
                if extrema and all(isinstance(pair, tuple) and pair[1] == 0 for pair in extrema):
                    sys.stderr.write(
                        "[ligma-worker] warning: generated image is completely black (all pixels 0). "
                        "This usually indicates NaN/Inf overflow during denoising or VAE decode — "
                        "verify `bfloat16` precision, try lowering stacked LoRA strengths, or test LoRAs individually.\n"
                    )
            except Exception:
                pass
        if idx == 0:
            target = out_path
        else:
            target = out_path.with_name(f"{out_path.stem}_b{idx + 1}{out_path.suffix or '.png'}")
        img.save(target)
        saved.append(target)
    return saved


def resolve_gguf_source(
    model_id: str,
    gguf_file: str | None,
    default_base_repo: str,
) -> tuple[str | None, str]:
    """Resolves `(local_gguf_path_or_none, base_diffusers_repo)` for GGUF-quantized models.
    When `model_id` is a GGUF-only repo (e.g. `unsloth/Qwen-Image-Edit-2511-GGUF`), resolves
    the concrete cached/downloaded `.gguf` file and maps `base_repo` to the base Diffusers repo."""
    lower = model_id.lower()
    is_gguf_repo = "gguf" in lower
    base_repo = default_base_repo if is_gguf_repo else model_id

    if not gguf_file and not is_gguf_repo:
        return None, base_repo

    # Direct local file path provided
    if gguf_file:
        direct = Path(str(gguf_file))
        if direct.is_file():
            return str(direct), base_repo

    # Search HF hub cache snapshots for `model_id`
    hf_home = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface"))
    snap_root = hf_home / "hub" / f"models--{model_id.replace('/', '--')}" / "snapshots"
    if snap_root.is_dir():
        candidates: list[Path] = []
        for snap in sorted(snap_root.iterdir()):
            if not snap.is_dir():
                continue
            if gguf_file:
                exact = snap / str(gguf_file)
                if exact.is_file():
                    return str(exact), base_repo
            for p in snap.rglob("*.gguf"):
                if "mmproj" not in p.name.lower() and p.is_file():
                    candidates.append(p)
        if gguf_file:
            wanted = Path(str(gguf_file)).name.lower()
            for c in candidates:
                if c.name.lower() == wanted:
                    return str(c), base_repo
        if candidates:
            candidates.sort(key=lambda p: (0 if "q4_k_m" in p.name.lower() else 1, p.name.lower()))
            return str(candidates[0]), base_repo

    if gguf_file:
        try:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(repo_id=model_id, filename=str(gguf_file))
            return str(downloaded), base_repo
        except Exception:
            return str(gguf_file), base_repo

    return None, base_repo


def trim_audio_leading_frame(audio_arr: Any, sample_rate: int, fps: float) -> Any:
    """Slices one video frame (`round(sample_rate / fps)` samples) off the start of a waveform
    when `drop_first_frame=True`, preserving synchronized built-in audio on multi-clip continuations."""
    if sample_rate <= 0 or fps <= 0:
        return audio_arr
    trim = max(1, int(round(float(sample_rate) / float(fps))))
    if getattr(audio_arr, "ndim", 1) == 1:
        return audio_arr[trim:] if audio_arr.shape[0] > trim else audio_arr
    if getattr(audio_arr, "ndim", 1) == 2:
        # Handle both (samples, channels) and (channels, samples)
        if audio_arr.shape[0] <= 8 and audio_arr.shape[1] > audio_arr.shape[0]:
            return audio_arr[:, trim:] if audio_arr.shape[1] > trim else audio_arr
        return audio_arr[trim:, :] if audio_arr.shape[0] > trim else audio_arr
    return audio_arr


def to_uint8_pil(frame: Any) -> Any:
    import numpy as np
    from PIL import Image

    if isinstance(frame, Image.Image):
        return frame.convert("RGB")
    arr = np.asarray(frame)
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr).convert("RGB")


def active_lora_triggers(tuning: dict[str, Any]) -> list[str]:
    """Returns deduplicated, unquoted trigger phrases from active LoRAs with `auto_apply_trigger` enabled."""
    raw_list = tuning.get("loras")
    if not isinstance(raw_list, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for entry in raw_list:
        if not isinstance(entry, dict):
            continue
        if not entry.get("auto_apply_trigger", True):
            continue
        raw_trig = entry.get("trigger_word")
        if not isinstance(raw_trig, str):
            continue
        trig = raw_trig.strip()
        if trig and trig.lower() not in seen:
            seen.add(trig.lower())
            out.append(trig)
    return out


def inject_lora_triggers(prompt: str, triggers: list[str], is_ideogram_json: bool = False) -> str:
    """Prepends any missing unquoted LoRA trigger phrases (case-insensitive check) without
    duplicating user-placed triggers or breaking structured Ideogram JSON."""
    if not triggers:
        return prompt
    lower_prompt = prompt.lower()
    missing = [t for t in triggers if t.lower() not in lower_prompt]
    if not missing:
        return prompt
    prefix = ", ".join(missing)

    if is_ideogram_json or (prompt.startswith("{") and prompt.endswith("}")):
        try:
            parsed = json.loads(prompt)
            if isinstance(parsed, dict):
                target_key = (
                    "high_level_instruction"
                    if "high_level_instruction" in parsed
                    else "high_level_description"
                )
                if isinstance(parsed.get(target_key), str):
                    existing = parsed[target_key].strip()
                    parsed[target_key] = f"{prefix}, {existing}" if existing else prefix
                    return json.dumps(parsed, ensure_ascii=False)
        except (ValueError, TypeError):
            pass

    trimmed = prompt.strip()
    return f"{prefix}, {trimmed}" if trimmed else prefix


def resolve_prompt_text(project_root: Path, item: dict[str, Any]) -> str:
    tuning = item.get("tuning") if isinstance(item.get("tuning"), dict) else {}
    triggers = active_lora_triggers(tuning)
    prompt_format = str(item.get("prompt_format", "")).lower()
    is_ideogram_json = prompt_format == "ideogram_json"

    # Honor expanded prompt FIRST so `prompt_file` never clobbers LLM expansion output.
    if item.get("_using_expanded_prompt"):
        expanded = str(item.get("prompt", "")).strip()
        return inject_lora_triggers(expanded, triggers, is_ideogram_json=is_ideogram_json)

    prompt_file = item.get("prompt_file")
    if prompt_file:
        p = project_root / prompt_file
        if p.is_file():
            base = p.read_text(encoding="utf-8").strip()
        else:
            base = str(item.get("prompt", "")).strip()
    else:
        base = str(item.get("prompt", "")).strip()

    # Never prepend prose `"Reference 1: ..."` ahead of structured Ideogram JSON, CLIP-77
    # pipelines (`sd15`/`sdxl`), or pure surgical edit pipelines (`qwen_image_edit`, Kontext)
    # when prompt expansion is off (it corrupts JSON or truncates user prompt tokens).
    adapter = str(item.get("adapter", "")).lower()
    model_lower = str(item.get("model_id", "")).lower()
    if (
        is_ideogram_json
        or (base.startswith("{") and base.endswith("}"))
        or adapter in ("sd15", "sdxl", "qwen_image_edit")
        or (adapter == "flux1" and "kontext" in model_lower)
    ):
        return inject_lora_triggers(base, triggers, is_ideogram_json=is_ideogram_json)

    descs = item.get("input_descriptions") or []
    parts = [str(d).strip() for d in descs if isinstance(d, str) and str(d).strip()]
    if base:
        parts.append(base)
    combined = "\n\n".join(parts)
    return inject_lora_triggers(combined, triggers, is_ideogram_json=False)


def maybe_load_ip_adapter(
    pipe: Any,
    tuning: dict[str, Any],
    *,
    default_repo: str,
    default_subfolder: str | None = None,
    default_weight_name: str | None = None,
    default_image_encoder: str | None = None,
) -> bool:
    """Optionally attaches a Diffusers IP-Adapter (e.g. SDXL IP-Adapter-Plus-Face or FLUX.1
    IP-Adapter) when `tuning['extra']['ip_adapter_enabled']` is truthy or `ip_adapter_repo` is set.
    Must be called BEFORE `apply_offload(...)`. Returns True when active on `pipe`."""
    extra = tuning.get("extra") if isinstance(tuning.get("extra"), dict) else {}
    enabled = bool(extra.get("ip_adapter_enabled", False))
    custom_repo = str(extra.get("ip_adapter_repo") or "").strip()
    if not enabled and not custom_repo:
        setattr(pipe, "_ligma_ip_adapter_active", False)
        return False

    repo = custom_repo or default_repo
    if custom_repo:
        subfolder = (
            str(extra.get("ip_adapter_subfolder")).strip()
            if extra.get("ip_adapter_subfolder") is not None
            else None
        )
        weight_name = str(extra.get("ip_adapter_weight_name") or "").strip() or None
    else:
        subfolder = (
            str(extra.get("ip_adapter_subfolder")).strip()
            if extra.get("ip_adapter_subfolder") is not None
            else default_subfolder
        )
        weight_name = str(extra.get("ip_adapter_weight_name") or "").strip() or default_weight_name
    custom_image_encoder = str(extra.get("ip_adapter_image_encoder") or "").strip()
    image_encoder = custom_image_encoder or (None if custom_repo else default_image_encoder)

    if not hasattr(pipe, "load_ip_adapter"):
        sys.stderr.write(
            f"[ligma-worker] note: pipeline `{type(pipe).__name__}` does not support load_ip_adapter; falling back to standard img2img.\n"
        )
        setattr(pipe, "_ligma_ip_adapter_active", False)
        return False

    try:
        import inspect

        raw_scale = extra.get("ip_adapter_scale")
        scale = float(0.65 if raw_scale is None else raw_scale)
        scale = max(0.0, min(1.5, scale))

        kwargs: dict[str, Any] = {}
        if subfolder:
            kwargs["subfolder"] = subfolder
        if weight_name:
            kwargs["weight_name"] = weight_name

        # FLUX.1 `FluxPipeline.load_ip_adapter` uses `image_encoder_pretrained_model_name_or_path`
        # + `image_encoder_dtype`, whereas SDXL/SD1.5 `IPAdapterMixin` uses `image_encoder_folder`.
        try:
            sig_params = set(inspect.signature(pipe.load_ip_adapter).parameters.keys())
        except (TypeError, ValueError):
            sig_params = set()
        if image_encoder:
            if "image_encoder_pretrained_model_name_or_path" in sig_params:
                kwargs["image_encoder_pretrained_model_name_or_path"] = image_encoder
                pipe_dtype = getattr(pipe, "dtype", None)
                if "image_encoder_dtype" in sig_params and pipe_dtype is not None:
                    kwargs["image_encoder_dtype"] = pipe_dtype
            else:
                kwargs["image_encoder_folder"] = image_encoder

        pipe.load_ip_adapter(repo, **kwargs)
        if hasattr(pipe, "set_ip_adapter_scale"):
            pipe.set_ip_adapter_scale(scale)
        setattr(pipe, "_ligma_ip_adapter_active", True)
        sys.stderr.write(
            f"[ligma-worker] loaded IP-Adapter `{repo}` (weight={weight_name}, scale={scale:.2f})\n"
        )
        return True
    except Exception as exc:
        sys.stderr.write(
            f"[ligma-worker] warning: failed loading IP-Adapter `{repo}` ({exc}); falling back to img2img.\n"
        )
        setattr(pipe, "_ligma_ip_adapter_active", False)
        return False


def inputs_by_role(project_root: Path, resolved_inputs: list[dict[str, Any]], role: str) -> list[Path]:
    paths: list[Path] = []
    anchors: list[Path] = []
    for entry in resolved_inputs:
        entry_role = entry.get("role")
        if entry_role == role:
            paths.append(project_root / str(entry["path"]))
        elif role == "reference" and entry_role == "anchor":
            anchors.append(project_root / str(entry["path"]))
    if anchors:
        paths.extend(anchors)
    return paths


def maybe_resize_output(img: Any, tuning: dict[str, Any]) -> Any:
    resize_out = tuning.get("resize_output")
    if isinstance(resize_out, list) and len(resize_out) == 2:
        rw, rh = int(resize_out[0]), int(resize_out[1])
        if img.size != (rw, rh):
            from PIL import Image

            return img.resize((rw, rh), Image.Resampling.LANCZOS)
    return img


def normalize_lora_configs(tuning: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalizes structured `tuning['loras']` (with fallback to legacy `tuning['lora_weights']`)
    into a clean list of `{repo_id, weight_name, scale, target}` dicts."""
    raw_list = tuning.get("loras")
    out: list[dict[str, Any]] = []
    if isinstance(raw_list, list):
        for entry in raw_list:
            if isinstance(entry, str):
                repo = entry.strip()
                if repo:
                    out.append({"repo_id": repo, "weight_name": None, "scale": 1.0, "target": None})
            elif isinstance(entry, dict):
                repo = str(entry.get("repo_id") or "").strip()
                if not repo:
                    continue
                wn = entry.get("weight_name")
                weight_name = str(wn).strip() if isinstance(wn, str) and wn.strip() else None
                raw_scale = entry.get("scale")
                scale = 1.0 if raw_scale is None else float(raw_scale)
                tgt = entry.get("target")
                target = str(tgt).strip() if isinstance(tgt, str) and tgt.strip() else None
                out.append(
                    {
                        "repo_id": repo,
                        "weight_name": weight_name,
                        "scale": scale,
                        "target": target,
                    }
                )
    if out:
        return out
    legacy = tuning.get("lora_weights")
    if isinstance(legacy, str) and legacy.strip():
        return [{"repo_id": legacy.strip(), "weight_name": None, "scale": 1.0, "target": None}]
    return []


def _is_safe_rel_subpath(rel: str) -> bool:
    if not rel or "\x00" in rel or "\\" in rel:
        return False
    p = Path(rel)
    if p.is_absolute():
        return False
    return all(part not in ("..", "") for part in p.parts)


def _find_lora_snapshot_dir(repo_id: str) -> Path | None:
    """Locates the newest local HF hub snapshot directory for `repo_id`, if cached."""
    trimmed = repo_id.strip()
    if (
        "/" not in trimmed
        or trimmed.startswith("/")
        or trimmed.endswith("/")
        or ".." in trimmed
        or "\\" in trimmed
        or "\x00" in trimmed
    ):
        return None
    hf_home_env = os.environ.get("HF_HOME")
    if hf_home_env:
        hub_dir = Path(hf_home_env) / "hub"
    else:
        hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
    snaps_dir = hub_dir / f"models--{trimmed.replace('/', '--')}" / "snapshots"
    if not snaps_dir.is_dir():
        return None
    candidates = [p for p in snaps_dir.iterdir() if p.is_dir()]
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _pick_weight_file_in_dir(root: Path, requested: str | None) -> str | None:
    if requested:
        if not _is_safe_rel_subpath(requested):
            raise ValueError(f"Unsafe LoRA weight_name path: `{requested}`")
        return requested
    default_name = "pytorch_lora_weights.safetensors"
    if (root / default_name).exists():
        return default_name
    safetensors: list[str] = []
    bins: list[str] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(root)).replace("\\", "/")
        low = rel.lower()
        if low.endswith(".safetensors"):
            safetensors.append(rel)
        elif low.endswith(".bin") or low.endswith(".pt"):
            bins.append(rel)
    if safetensors:
        return safetensors[0]
    if bins:
        return bins[0]
    return None


def read_safetensors_trigger_word(path: Path) -> str | None:
    """Fast header-only read of the trigger phrase stored in a `.safetensors` LoRA file."""
    import struct

    if not path.is_file() or path.suffix.lower() != ".safetensors":
        return None
    try:
        with path.open("rb") as f:
            raw_len = f.read(8)
            if len(raw_len) != 8:
                return None
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len == 0 or header_len > 2 * 1024 * 1024:
                return None
            header = json.loads(f.read(header_len).decode("utf-8"))
        meta = header.get("__metadata__")
        if isinstance(meta, dict):
            for key in (
                "trigger_word",
                "modelspec.trigger_phrase",
                "ss_trigger_word",
                "instance_prompt",
                "trigger_words",
            ):
                val = meta.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
    except Exception:
        return None
    return None


def resolve_lora_source(
    repo_id: str,
    weight_name: str | None = None,
    project_root: Path | None = None,
) -> tuple[str, str | None]:
    """Resolves a LoRA repo ID, absolute path, or project-relative `.safetensors` path into
    `(source_dir_or_repo, weight_name)`. Auto-detects non-default `.safetensors` filenames inside
    cached HF snapshots so `diffusers.load_lora_weights` never fails when a repo omits
    `pytorch_lora_weights.safetensors`."""
    direct = Path(repo_id)
    if direct.is_file():
        return str(direct.parent), direct.name
    if direct.is_dir():
        picked = _pick_weight_file_in_dir(direct, weight_name)
        return str(direct), picked
    if project_root is not None and _is_safe_rel_subpath(repo_id):
        rel_candidate = project_root / repo_id
        if rel_candidate.is_file():
            return str(rel_candidate.parent), rel_candidate.name
        if rel_candidate.is_dir():
            picked = _pick_weight_file_in_dir(rel_candidate, weight_name)
            return str(rel_candidate), picked
    snap = _find_lora_snapshot_dir(repo_id)
    if snap is not None:
        picked = _pick_weight_file_in_dir(snap, weight_name)
        return str(snap), picked
    return repo_id, weight_name


def _is_lokr_safetensors(source: str, weight_name: str | None) -> bool:
    """Fast header-only check returning True when a local `.safetensors` file contains LoKr keys
    (e.g. BFL Flux2 LoKr checkpoints that target fused QKV projections `to_qkv` / `to_added_qkv`)."""
    import struct

    candidate: Path | None = None
    src_path = Path(source)
    if src_path.is_file():
        candidate = src_path
    elif src_path.is_dir():
        if weight_name and _is_safe_rel_subpath(weight_name) and (src_path / weight_name).is_file():
            candidate = src_path / weight_name
        elif (src_path / "pytorch_lora_weights.safetensors").is_file():
            candidate = src_path / "pytorch_lora_weights.safetensors"
    if candidate is None or candidate.suffix.lower() != ".safetensors":
        return False
    try:
        with candidate.open("rb") as fh:
            raw_len = fh.read(8)
            if len(raw_len) < 8:
                return False
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len == 0 or header_len > 2 * 1024 * 1024:
                return False
            header = json.loads(fh.read(header_len).decode("utf-8"))
        if not isinstance(header, dict):
            return False
        for key in header:
            if key == "__metadata__":
                continue
            if ".lokr_" in key or "lokr_w" in key:
                return True
    except Exception:
        return False
    return False


def _iter_lora_loadable_components(pipe: Any) -> list[tuple[str, Any]]:
    names = getattr(pipe, "_lora_loadable_modules", None)
    if names:
        out: list[tuple[str, Any]] = []
        for name in names:
            comp = getattr(pipe, name, None)
            if comp is not None:
                out.append((str(name), comp))
        return out
    out = []
    for name in ("transformer", "transformer_2", "unet", "text_encoder", "text_encoder_2", "connectors"):
        comp = getattr(pipe, name, None)
        if comp is not None:
            out.append((name, comp))
    return out


def _is_pipeline_quantized(pipe: Any, tuning: dict[str, Any], system: dict[str, Any] | None) -> bool:
    if str((system or {}).get("quantization", "none")).lower() != "none":
        return True
    if tuning.get("gguf_file"):
        return True
    for _, comp in _iter_lora_loadable_components(pipe):
        if getattr(comp, "is_quantized", False):
            return True
        if hasattr(comp, "parameters"):
            try:
                for idx, param in enumerate(comp.parameters()):
                    cls_name = type(param).__name__.lower()
                    if "gguf" in cls_name or "4bit" in cls_name or "8bit" in cls_name:
                        return True
                    if idx >= 16:
                        break
            except Exception:
                pass
    return False


def _has_parameter_dict_peft_layers(pipe: Any) -> bool:
    """Returns True when any loaded PEFT adapter stores weights directly inside an `nn.ParameterDict`
    (e.g. `LoKrLayer`, `LoHaLayer`, `OFTLayer`). Because `nn.ParameterDict.__getitem__` bypasses
    `Module.forward()`, `accelerate.cpu_offload` (`sequential_cpu`) leaves those tensors on `meta`
    device — causing `F.linear(cuda, meta)` to read uninitialized GPU memory / `NaN` (all-black
    outputs) — and `enable_group_offload(leaf_level)` leaves them on CPU (device mismatch crash)."""
    for _, comp in _iter_lora_loadable_components(pipe):
        if not hasattr(comp, "modules"):
            continue
        try:
            for mod in comp.modules():
                if not hasattr(mod, "base_layer"):
                    continue
                if any(hasattr(mod, attr) for attr in ("lokr_w1", "lokr_w2", "hada_w1_a", "oft_R")):
                    return True
                for child in mod.children():
                    if type(child).__name__ == "ParameterDict" and len(child) > 0:
                        return True
        except Exception:
            continue
    return False


def _bake_and_unload_active_adapters(
    pipe: Any,
    adapter_names: list[str],
    adapter_scales: list[float],
    *,
    safe_fusing: bool = True,
) -> None:
    """Merges currently loaded PEFT adapters into base weights at their exact `adapter_scales`
    and unwraps the PEFT layers back to plain `nn.Linear`/`nn.Conv` modules.
    Required both before loading fused-QKV LoKr checkpoints on top of unfused LoRAs AND before
    `apply_offload()` whenever `ParameterDict`-backed adapters (like LoKr) are loaded."""
    if not adapter_names:
        return
    if hasattr(pipe, "set_adapters"):
        pipe.set_adapters(list(adapter_names), adapter_weights=list(adapter_scales))

    loadable_names = [
        name
        for name, _ in _iter_lora_loadable_components(pipe)
        if name in set(getattr(pipe, "_lora_loadable_modules", ()))
    ]
    attempts: list[dict[str, Any]] = []
    if loadable_names:
        attempts.append(
            {
                "components": loadable_names,
                "lora_scale": 1.0,
                "safe_fusing": safe_fusing,
                "adapter_names": list(adapter_names),
            }
        )
    attempts.append(
        {"lora_scale": 1.0, "safe_fusing": safe_fusing, "adapter_names": list(adapter_names)}
    )
    attempts.append({"lora_scale": 1.0, "adapter_names": list(adapter_names)})
    attempts.append({"lora_scale": 1.0})

    last_type_err: TypeError | None = None
    for kwargs in attempts:
        try:
            pipe.fuse_lora(**kwargs)
            last_type_err = None
            break
        except TypeError as exc:
            last_type_err = exc
    if last_type_err is not None:
        raise last_type_err

    pipe.unload_lora_weights()


def maybe_load_lora(
    pipe: Any,
    tuning: dict[str, Any],
    system: dict[str, Any] | None = None,
    *,
    fuse_if_unquantized: bool = False,
) -> None:
    """Loads one or more LoRA/LoKr adapters onto `pipe` (supporting multi-LoRA stacking,
    mixed LoRA + fused-QKV LoKr stacking via automatic weight baking, custom `.safetensors`
    `weight_name`, per-LoRA `scale`, and Wan 2.2 dual-transformer routing).
    Automatically bakes & unloads `ParameterDict`-backed adapters (like LoKr) on unquantized
    pipelines before `apply_offload` so `sequential_cpu` (`meta`-device bug) and `group_leaf`
    (CPU/CUDA mismatch) work with exact bit-for-bit parity."""
    loras = normalize_lora_configs(tuning)
    if not loras:
        return
    if not hasattr(pipe, "load_lora_weights"):
        raise RuntimeError(
            f"Pipeline `{type(pipe).__name__}` does not support Diffusers LoRA loading."
        )

    is_quantized = _is_pipeline_quantized(pipe, tuning, system)
    has_transformer_2 = getattr(pipe, "transformer_2", None) is not None
    used_transformer_2 = False

    # Pre-resolve sources and detect LoKr checkpoints. When stacking standard unfused-QKV LoRAs
    # alongside BFL fused-QKV LoKrs (e.g. on FLUX.2-klein), load and bake unfused LoRAs into the
    # base linear weights FIRST so `fuse_qkv_projections()` concatenates the LoRA-adapted Q/K/V
    # weights cleanly before loading LoKr adapters on top (order-independent linear sum!).
    proj_root_raw = (system or {}).get("_project_root")
    proj_root = Path(str(proj_root_raw)) if proj_root_raw else None
    resolved_entries: list[tuple[dict[str, Any], str, str | None, bool]] = []
    for entry in loras:
        source, weight_name = resolve_lora_source(
            entry["repo_id"], entry.get("weight_name"), project_root=proj_root
        )
        is_lokr = _is_lokr_safetensors(source, weight_name)
        resolved_entries.append((entry, source, weight_name, is_lokr))

    has_lokr = any(r[3] for r in resolved_entries)
    has_non_lokr = any(not r[3] for r in resolved_entries)
    if has_lokr and has_non_lokr:
        resolved_entries.sort(key=lambda r: (1 if r[3] else 0))

    adapter_names: list[str] = []
    adapter_scales: list[float] = []
    baked_non_lokr = False
    loaded_lokr = False

    for idx, (entry, source, weight_name, is_lokr) in enumerate(resolved_entries):
        # Transitioning from unfused LoRAs -> fused-QKV LoKr: bake prior LoRAs into base weights.
        if (
            is_lokr
            and adapter_names
            and not baked_non_lokr
            and not is_quantized
            and hasattr(pipe, "fuse_lora")
            and hasattr(pipe, "unload_lora_weights")
        ):
            _bake_and_unload_active_adapters(pipe, adapter_names, adapter_scales)
            adapter_names.clear()
            adapter_scales.clear()
            baked_non_lokr = True

        repo_id = entry["repo_id"]
        adapter_name = f"ligma_lora_{idx}"
        load_kwargs: dict[str, Any] = {"adapter_name": adapter_name}
        if weight_name:
            load_kwargs["weight_name"] = weight_name

        if has_transformer_2:
            target = (entry.get("target") or "").lower()
            hint = (weight_name or repo_id).lower()
            if target == "transformer_2" or (
                not target and ("low_noise" in hint or "low-noise" in hint)
            ):
                load_kwargs["load_into_transformer_2"] = True
                used_transformer_2 = True

        def _invoke_load(kwargs: dict[str, Any]) -> str:
            try:
                pipe.load_lora_weights(source, **kwargs)
                return str(kwargs.get("adapter_name", "default_0"))
            except TypeError:
                # Fallback for custom pipelines whose `load_lora_weights` doesn't accept `adapter_name`.
                fallback = dict(kwargs)
                fallback.pop("adapter_name", None)
                pipe.load_lora_weights(source, **fallback)
                return "default_0"

        try:
            actual_name = _invoke_load(load_kwargs)
            if is_lokr:
                loaded_lokr = True
        except Exception as exc:
            msg = str(exc)
            if "peft" in msg.lower():
                raise RuntimeError(
                    "Loading LoRA adapters requires the `peft` package. "
                    "Open Settings -> Runtime Dependencies and click 'Install Required Dependencies'."
                ) from exc
            # Reactive fallback for remote/uncached LoKr checkpoints that hit the fused-QKV guard.
            if (
                "fused qkv" in msg.lower()
                and adapter_names
                and not is_quantized
                and hasattr(pipe, "fuse_lora")
                and hasattr(pipe, "unload_lora_weights")
            ):
                _bake_and_unload_active_adapters(pipe, adapter_names, adapter_scales)
                adapter_names.clear()
                adapter_scales.clear()
                baked_non_lokr = True
                actual_name = _invoke_load(load_kwargs)
                loaded_lokr = True
            else:
                raise

        adapter_names.append(actual_name)
        adapter_scales.append(float(entry.get("scale", 1.0)))

    # Always bake & unload `ParameterDict`-backed adapters (LoKr/LoHa/OFT) on unquantized pipelines
    # before `apply_offload()`: `sequential_cpu` moves `nn.ParameterDict` tensors to `meta` device
    # without firing hooks (producing NaN/black outputs) and `group_leaf` leaves them on CPU.
    has_param_dict_peft = loaded_lokr or _has_parameter_dict_peft_layers(pipe)
    if (
        has_param_dict_peft
        and adapter_names
        and not is_quantized
        and hasattr(pipe, "fuse_lora")
        and hasattr(pipe, "unload_lora_weights")
    ):
        _bake_and_unload_active_adapters(pipe, adapter_names, adapter_scales, safe_fusing=True)
        return

    if has_param_dict_peft and is_quantized:
        offload_mode = str((system or {}).get("offload_mode", "sequential_cpu")).lower()
        if offload_mode in ("sequential_cpu", "group_leaf"):
            sys.stderr.write(
                f"[ligma-worker] warning: LoKr/ParameterDict adapter loaded on a quantized model with "
                f"`offload_mode={offload_mode}`; switch offload mode to `model_cpu` or `none` if "
                f"outputs fail or turn black.\n"
            )

    if (
        fuse_if_unquantized
        and len(adapter_names) == 1
        and not is_quantized
        and not used_transformer_2
        and hasattr(pipe, "fuse_lora")
    ):
        try:
            pipe.fuse_lora(components=["transformer"], lora_scale=adapter_scales[0])
        except TypeError:
            pipe.fuse_lora(lora_scale=adapter_scales[0])
        return

    if hasattr(pipe, "set_adapters") and adapter_names:
        try:
            pipe.set_adapters(adapter_names, adapter_weights=adapter_scales)
        except Exception as exc:
            sys.stderr.write(f"[ligma-worker] set_adapters note: {exc}\n")


def apply_classic_scheduler(pipe: Any, scheduler_name: str | None) -> None:
    if not scheduler_name:
        return
    name = scheduler_name.strip().lower()
    if name in ("", "default"):
        return
    if name == "euler_a":
        from diffusers import EulerAncestralDiscreteScheduler

        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    elif name == "dpmpp_2m":
        from diffusers import DPMSolverMultistepScheduler

        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config, use_karras_sigmas=True
        )
    elif name == "unipc":
        from diffusers import UniPCMultistepScheduler

        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    elif name == "euler":
        from diffusers import EulerDiscreteScheduler

        pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)


def resolve_ffmpeg_bin() -> str:
    import shutil

    sys_bin = shutil.which("ffmpeg")
    if sys_bin:
        return sys_bin
    try:
        import imageio_ffmpeg

        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        return "ffmpeg"


def resolve_ffprobe_bin() -> str | None:
    import shutil

    return shutil.which("ffprobe")


def probe_video_metadata(video_path: Path, item_tuning: dict[str, Any] | None = None) -> dict[str, Any]:
    """Probes `(duration_s, fps, frame_count, has_audio)` directly from a rendered video file,
    falling back gracefully to tuning metadata if ffprobe/cv2 are unavailable (e.g. mock stubs)."""
    import subprocess

    tuning = item_tuning or {}
    fallback_fps = float(tuning.get("fps") or 24.0)
    fallback_frames = int(tuning.get("num_frames") or 121)
    if tuning.get("drop_first_frame") and fallback_frames > 1:
        fallback_frames -= 1
    fallback_dur = max(0.5, fallback_frames / max(fallback_fps, 1.0))

    ffprobe = resolve_ffprobe_bin()
    is_mock_stub = False
    if video_path.is_file():
        try:
            with open(video_path, "rb") as fh:
                is_mock_stub = fh.read(17).startswith(b"ligma-mock-video:")
        except OSError:
            pass
    if ffprobe and video_path.is_file() and not is_mock_stub:
        try:
            proc = subprocess.run(
                [
                    ffprobe,
                    "-v",
                    "error",
                    "-print_format",
                    "json",
                    "-show_format",
                    "-show_streams",
                    str(video_path),
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=False,
                timeout=15,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if proc.returncode == 0 and proc.stdout.strip():
                info = json.loads(proc.stdout)
                streams = info.get("streams") or []
                v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
                a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
                has_audio = a_stream is not None
                audio_codec = (
                    str(a_stream.get("codec_name")).lower()
                    if a_stream and a_stream.get("codec_name")
                    else None
                )
                audio_sample_rate = (
                    int(a_stream["sample_rate"])
                    if a_stream and str(a_stream.get("sample_rate", "")).isdigit()
                    else None
                )
                audio_channels = (
                    int(a_stream["channels"])
                    if a_stream and str(a_stream.get("channels", "")).isdigit()
                    else None
                )
                video_codec = (
                    str(v_stream.get("codec_name")).lower()
                    if v_stream and v_stream.get("codec_name")
                    else None
                )
                pix_fmt = (
                    str(v_stream.get("pix_fmt")).lower()
                    if v_stream and v_stream.get("pix_fmt")
                    else None
                )
                fps = fallback_fps
                fps_rational: str | None = None
                frame_count = fallback_frames
                duration_s = None
                width: int | None = None
                height: int | None = None
                rotation = 0
                if v_stream:
                    rfr = str(v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate") or "")
                    if "/" in rfr:
                        num, den = rfr.split("/", 1)
                        if float(den) > 0 and float(num) > 0:
                            fps = float(num) / float(den)
                            fps_rational = f"{int(round(float(num)))}/{int(round(float(den)))}"
                    if v_stream.get("nb_frames") and str(v_stream["nb_frames"]).isdigit():
                        frame_count = int(v_stream["nb_frames"])
                    if v_stream.get("duration"):
                        try:
                            duration_s = float(v_stream["duration"])
                        except ValueError:
                            pass
                    if v_stream.get("width") and v_stream.get("height"):
                        width = int(v_stream["width"])
                        height = int(v_stream["height"])
                    # Rotation from tags or displaymatrix side data
                    tags = v_stream.get("tags") or {}
                    if "rotate" in tags:
                        try:
                            rotation = int(round(float(tags["rotate"])))
                        except (ValueError, TypeError):
                            pass
                    for sd in v_stream.get("side_data_list") or []:
                        if isinstance(sd, dict) and "rotation" in sd:
                            try:
                                rotation = int(round(float(sd["rotation"])))
                                break
                            except (ValueError, TypeError):
                                pass
                    if width and height and abs(rotation) % 180 == 90:
                        width, height = height, width
                fmt_dur = (info.get("format") or {}).get("duration")
                if duration_s is None and fmt_dur is not None:
                    try:
                        duration_s = float(fmt_dur)
                    except ValueError:
                        pass
                if duration_s is not None and duration_s > 0.05:
                    out: dict[str, Any] = {
                        "duration_s": float(duration_s),
                        "fps": float(fps),
                        "fps_rational": fps_rational or f"{int(round(fps * 1000))}/1000",
                        "frame_count": int(frame_count),
                        "has_audio": bool(has_audio),
                        "audio_codec": audio_codec,
                        "audio_sample_rate": audio_sample_rate,
                        "audio_channels": audio_channels,
                        "video_codec": video_codec,
                        "pix_fmt": pix_fmt,
                        "rotation": int(rotation),
                    }
                    if width and height:
                        out["width"] = width
                        out["height"] = height
                    return out
        except Exception:
            pass

    # Fallback 1: PyAV (`av`, bundled in .venv) — accurately detects audio streams & duration
    # even when system `ffprobe` is not installed (e.g. Windows / macOS / minimal Linux).
    if video_path.is_file() and not is_mock_stub:
        try:
            import av

            with av.open(str(video_path)) as container:
                has_audio = len(container.streams.audio) > 0
                audio_codec = None
                if has_audio:
                    try:
                        ac = container.streams.audio[0].codec_context.name
                        if ac:
                            audio_codec = str(ac).lower()
                    except Exception:
                        pass
                fps = fallback_fps
                fps_rational = None
                frame_count = fallback_frames
                duration_s = None
                width = None
                height = None
                rotation = 0
                if container.streams.video:
                    vs = container.streams.video[0]
                    cctx = getattr(vs, "codec_context", None)
                    if cctx is not None and getattr(cctx, "width", 0) and getattr(cctx, "height", 0):
                        width = int(cctx.width)
                        height = int(cctx.height)
                    elif getattr(vs, "width", 0) and getattr(vs, "height", 0):
                        width = int(vs.width)
                        height = int(vs.height)
                    if vs.average_rate:
                        fps = float(vs.average_rate)
                        fps_rational = f"{vs.average_rate.numerator}/{vs.average_rate.denominator}"
                    if vs.frames and vs.frames > 0:
                        frame_count = int(vs.frames)
                    if vs.duration is not None and vs.time_base is not None:
                        duration_s = float(vs.duration * vs.time_base)
                    try:
                        rot_meta = (vs.metadata or {}).get("rotate")
                        if rot_meta is not None:
                            rotation = int(round(float(rot_meta)))
                    except (ValueError, TypeError):
                        pass
                    if width and height and abs(rotation) % 180 == 90:
                        width, height = height, width
                if duration_s is None and container.duration is not None:
                    duration_s = float(container.duration) / 1_000_000.0
                if duration_s is not None and duration_s > 0.05:
                    out = {
                        "duration_s": float(duration_s),
                        "fps": float(fps),
                        "fps_rational": fps_rational or f"{int(round(fps * 1000))}/1000",
                        "frame_count": int(frame_count),
                        "has_audio": bool(has_audio),
                        "audio_codec": audio_codec,
                        "rotation": int(rotation),
                    }
                    if width and height:
                        out["width"] = width
                        out["height"] = height
                    return out
        except Exception:
            pass

        # Fallback 2: `ffmpeg -i` stderr probe (uses bundled `imageio-ffmpeg` binary).
        try:
            ffmpeg_bin = resolve_ffmpeg_bin()
            proc = subprocess.run(
                [ffmpeg_bin, "-nostdin", "-hide_banner", "-i", str(video_path)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=False,
                timeout=15,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            stderr = proc.stderr or ""
            audio_match = re.search(r"Audio:\s*([a-zA-Z0-9_]+)", stderr)
            has_audio = audio_match is not None
            audio_codec = audio_match.group(1).lower() if audio_match else None
            dur_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
            fps_match = re.search(r"(\d+(?:\.\d+)?)\s*fps", stderr)
            dim_match = re.search(r"Video:.*?,\s*(\d{2,5})x(\d{2,5})\b", stderr)
            rot_match = re.search(r"rotation of\s*(-?\d+(?:\.\d+)?)\s*degrees|rotate\s*:\s*(-?\d+)", stderr)
            rotation = 0
            if rot_match:
                raw_rot = rot_match.group(1) or rot_match.group(2)
                try:
                    rotation = int(round(float(raw_rot)))
                except (ValueError, TypeError):
                    pass
            width = int(dim_match.group(1)) if dim_match else None
            height = int(dim_match.group(2)) if dim_match else None
            if width and height and abs(rotation) % 180 == 90:
                width, height = height, width
            if dur_match:
                h, m, s = (
                    int(dur_match.group(1)),
                    int(dur_match.group(2)),
                    float(dur_match.group(3)),
                )
                duration_s = h * 3600.0 + m * 60.0 + s
                fps = float(fps_match.group(1)) if fps_match else fallback_fps
                if duration_s > 0.05:
                    out = {
                        "duration_s": float(duration_s),
                        "fps": float(fps),
                        "fps_rational": f"{int(round(fps * 1000))}/1000",
                        "frame_count": max(1, int(round(duration_s * fps))),
                        "has_audio": bool(has_audio),
                        "audio_codec": audio_codec,
                        "rotation": int(rotation),
                    }
                    if width and height:
                        out["width"] = width
                        out["height"] = height
                    return out
        except Exception:
            pass

    return {
        "duration_s": float(fallback_dur),
        "fps": float(fallback_fps),
        "fps_rational": f"{int(round(fallback_fps * 1000))}/1000",
        "frame_count": int(fallback_frames),
        "has_audio": False,
        "audio_codec": None,
        "rotation": 0,
    }


def run_standalone_audio_item(
    run_audio_fn: Callable[..., Path],
    pipe: Any,
    project_root: Path,
    item: dict[str, Any],
    resolved_inputs: list[dict[str, Any]],
    system: dict[str, Any],
    is_cancelled: Callable[[], bool],
    on_progress: Callable[[int, int, str], None],
) -> Path:
    """Shared `run_item` wrapper for standalone `audio_generate` adapters."""
    audio_cfg, video_path, video_meta = resolve_standalone_audio_context(
        project_root, item, resolved_inputs
    )
    out_path = project_root / str(item["output_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return run_audio_fn(
        pipe=pipe,
        project_root=project_root,
        item=item,
        audio_cfg=audio_cfg,
        video_path=video_path,
        video_meta=video_meta,
        audio_resolved_inputs=resolved_inputs,
        system=system,
        is_cancelled=is_cancelled,
        on_progress=on_progress,
        out_wav_path=out_path,
    )


def resolve_audio_prompt_text(
    item: dict[str, Any],
    audio_cfg: dict[str, Any],
    project_root: Path | None = None,
) -> str:
    """Resolves the effective audio prompt, honoring `expand_prompt` + `expanded_prompt` and
    audio reference descriptions, falling back to parent video prompt if audio prompt is blank."""
    if audio_cfg.get("expand_prompt"):
        expanded = audio_cfg.get("expanded_prompt")
        if isinstance(expanded, str) and expanded.strip():
            return expanded.strip()

    descs = audio_cfg.get("input_descriptions") or []
    parts = [str(d).strip() for d in descs if isinstance(d, str) and str(d).strip()]
    base = str(audio_cfg.get("prompt", "")).strip()
    if not base and audio_cfg.get("prompt_file"):
        raw_pf = str(audio_cfg["prompt_file"]).strip()
        pf: Path | None = None
        if project_root is not None:
            from .postprocess.models import resolve_safe_project_file

            try:
                pf = resolve_safe_project_file(project_root, raw_pf)
            except ValueError:
                pf = None
        else:
            pf = Path(raw_pf)
        if pf is not None and pf.is_file():
            try:
                base = pf.read_text(encoding="utf-8").strip()
            except OSError:
                pass
    if base:
        parts.append(base)
    if parts:
        return "\n\n".join(parts)
    return str(item.get("prompt", "")).strip()


def resolve_audio_negative_prompt(audio_cfg: dict[str, Any]) -> str:
    if audio_cfg.get("expand_prompt") and audio_cfg.get("expand_negative_prompt", True):
        expanded_neg = audio_cfg.get("expanded_negative_prompt")
        if isinstance(expanded_neg, str) and expanded_neg.strip():
            return expanded_neg.strip()
    return str(audio_cfg.get("negative_prompt", "")).strip()


def target_audio_duration(audio_cfg: dict[str, Any], video_meta: dict[str, Any]) -> float:
    tuning = audio_cfg.get("tuning") or {}
    override = tuning.get("duration_override_s")
    if override is None:
        override = tuning.get("duration_s")
    if isinstance(override, (int, float)) and float(override) > 0.2:
        return float(override)
    return max(0.5, float(video_meta.get("duration_s") or 5.0))


def resolve_standalone_audio_context(
    project_root: Path,
    item: dict[str, Any],
    resolved_inputs: list[dict[str, Any]],
) -> tuple[dict[str, Any], Path | None, dict[str, Any]]:
    """Prepares `(audio_cfg, video_path, video_meta)` for standalone `audio_generate` work items,
    auto-detecting any attached video clip input for V2A models while falling back to the user's
    `tuning.duration_s` setting for text-to-audio / music / speech models."""
    is_standalone = str(item.get("kind", "")) == "audio_generate"
    audio_cfg = item if is_standalone else (item.get("audio") or item)
    tuning = audio_cfg.get("tuning") or {}

    video_path: Path | None = None
    for entry in resolved_inputs:
        rel = str(entry.get("path", ""))
        role = str(entry.get("role", ""))
        cand = project_root / rel
        if not cand.is_file():
            continue
        if role == "video_clip" or cand.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm"}:
            video_path = cand
            break

    if video_path is not None:
        video_meta = probe_video_metadata(video_path, tuning)
    else:
        dur = tuning.get("duration_s")
        if dur is None:
            dur = tuning.get("duration_override_s")
        dur_f = float(dur) if isinstance(dur, (int, float)) and float(dur) > 0.2 else 10.0
        video_meta = {"duration_s": dur_f, "fps": 24.0, "has_audio": False}

    return audio_cfg, video_path, video_meta


def save_wav(out_path: Path, audio: Any, sample_rate: int) -> Path:
    """Writes float/int audio array (1D `[T]`, 2D `[C, T]`, or 2D `[T, C]`) to a PCM WAV file."""
    import wave

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sr = max(8000, int(sample_rate))

    if hasattr(audio, "detach"):
        audio = audio.detach().float().cpu().numpy()

    try:
        import numpy as np

        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim == 2 and arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            # Convert channel-first (C, T) -> frames-first (T, C)
            arr = arr.T
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
        arr = np.clip(arr, -1.0, 1.0)
        try:
            import soundfile as sf

            sf.write(str(out_path), arr, sr, subtype="PCM_16")
            return out_path
        except Exception:
            pass

        pcm16 = (arr * 32767.0).astype(np.int16)
        channels = 1 if pcm16.ndim == 1 else pcm16.shape[1]
        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm16.tobytes())
        return out_path
    except ImportError:
        # Pure-Python fallback for environments without numpy (e.g. minimal mock tests)
        import array

        samples = [max(-32767, min(32767, int(float(x) * 32767.0))) for x in audio]
        buf = array.array("h", samples)
        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(buf.tobytes())
        return out_path


def load_reference_audio(path: Path, target_sr: int) -> tuple[Any, int]:
    """Loads an audio reference file as float32 numpy array `(channels, samples)` at `target_sr`."""
    import subprocess
    import numpy as np

    try:
        import soundfile as sf

        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        arr = data.T  # (C, T)
        if sr != target_sr:
            try:
                import torch
                import torchaudio

                t = torch.from_numpy(arr)
                arr = torchaudio.functional.resample(t, sr, target_sr).numpy()
                sr = target_sr
            except Exception:
                # Linear fallback resample via numpy
                n_out = max(1, int(round(arr.shape[1] * (target_sr / float(sr)))))
                x_old = np.linspace(0.0, 1.0, arr.shape[1], endpoint=False)
                x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
                arr = np.stack([np.interp(x_new, x_old, ch) for ch in arr], axis=0).astype(np.float32)
                sr = target_sr
        return arr, sr
    except Exception:
        pass

    # Fallback via ffmpeg decoding any container (mp3/m4a/mp4/ogg/flac) to stereo float32 PCM
    ffmpeg = resolve_ffmpeg_bin()
    proc = subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ac",
            "2",
            "-ar",
            str(target_sr),
            "pipe:1",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=False,
        timeout=60,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if proc.returncode != 0:
        err = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"ffmpeg reference audio decode failed (exit {proc.returncode}): {err[-800:]}"
        )
    raw = np.frombuffer(proc.stdout, dtype=np.float32)
    frames = raw.size // 2
    arr = raw[: frames * 2].reshape(frames, 2).T.copy()
    return arr, target_sr


def build_mux_command(
    ffmpeg_bin: str,
    video_path: Path,
    audio_path: Path,
    out_path: Path,
    mix_mode: str = "replace",
    gain_db: float = 0.0,
    video_has_audio: bool = False,
) -> list[str]:
    """Constructs the exact FFmpeg command to merge a video stream with a generated WAV track."""
    mode = (mix_mode or "replace").strip().lower()
    gain = float(gain_db or 0.0)
    cmd = [ffmpeg_bin, "-nostdin", "-y", "-i", str(video_path), "-i", str(audio_path)]

    if mode == "mix" and video_has_audio:
        a1_filter = f"[1:a]volume={gain:.2f}dB[a1]" if abs(gain) > 0.05 else "[1:a]anull[a1]"
        filter_complex = (
            f"[0:a]anull[a0];{a1_filter};"
            "[a0][a1]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[aout]"
        )
        cmd += [
            "-filter_complex",
            filter_complex,
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
        ]
    else:
        cmd += ["-map", "0:v:0", "-map", "1:a:0"]
        af_parts = [f"volume={gain:.2f}dB"] if abs(gain) > 0.05 else []
        af_parts.append("apad")
        cmd += ["-af", ",".join(af_parts)]

    cmd += [
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        "-shortest",
        str(out_path),
    ]
    return cmd


def atomic_temp_path(out_path: Path, tag: str = "tmp") -> Path:
    """Returns a sibling hidden temporary file path preserving `out_path`'s suffix so
    video encoders/FFmpeg infer the right container format while keeping the final path
    invisible until atomically published via `os.replace`."""
    suffix = out_path.suffix or ".mp4"
    return out_path.with_name(f".{out_path.stem}.{tag}.{os.getpid()}{suffix}")


def export_to_video_atomic(frames: list[Any], out_path: Path, fps: float | int) -> Path:
    """Writes video frames to a hidden sibling temp file and atomically replaces `out_path`
    so the UI can never open a partially-written MP4 missing its trailing `moov` atom."""
    from diffusers.utils import export_to_video

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = atomic_temp_path(out_path, "vidtmp")
    try:
        export_to_video(frames, str(tmp_path), fps=fps)
        os.replace(tmp_path, out_path)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return out_path


def mux_video_and_audio(
    video_path: Path,
    audio_path: Path,
    out_path: Path,
    mix_mode: str = "replace",
    gain_db: float = 0.0,
    video_has_audio: bool = False,
) -> Path:
    """Merges `video_path` and `audio_path` into `out_path` via FFmpeg atomically without
    re-encoding video."""
    import subprocess

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = resolve_ffmpeg_bin()
    tmp_out = atomic_temp_path(out_path, "muxtmp")
    cmd = build_mux_command(
        ffmpeg_bin=ffmpeg_bin,
        video_path=video_path,
        audio_path=audio_path,
        out_path=tmp_out,
        mix_mode=mix_mode,
        gain_db=gain_db,
        video_has_audio=video_has_audio,
    )
    try:
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            timeout=300,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"ffmpeg audio/video merge failed (exit {proc.returncode}): {proc.stderr.strip()}"
            )
        os.replace(tmp_out, out_path)
    except Exception:
        try:
            if tmp_out.exists():
                tmp_out.unlink()
        except OSError:
            pass
        raise
    return out_path
