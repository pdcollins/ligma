"""PyTorch device/dtype selection, unified-memory MPS/CUDA offload, and cleanup."""

from __future__ import annotations

import ctypes
import gc
import os
import sys
from typing import Any, Callable

from .protocol import CancelledError, emit_active_status

_MALLOC_TRIM_FN: Any = None
_MALLOC_TRIM_CHECKED = False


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
    if _supports_native_mps_cpu_offload(pipe):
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

    def _make_activator(comp_name: str, comp_mod: Any) -> Callable[[], None]:
        def _activate() -> None:
            _activate_stage(comp_name, comp_mod)

        return _activate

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
                comp._hf_hook = _LigmaMpsExecutionHook(
                    mps_device,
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

