"""Native Apple Silicon MLX runtime, memory controls, and unified backend runners.

Kept strictly stdlib-only at import time so non-macOS and bare-CI Python environments
never fail when importing `worker.main` or `worker.adapters`.
"""

from __future__ import annotations

import gc
import inspect
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .common import (
    CancelledError,
    atomic_temp_path,
    export_to_video_atomic,
    inputs_by_role,
    load_image_or_video_frame,
    load_reference_image,
    mux_video_and_audio,
    normalize_lora_configs,
    opt_float,
    opt_int,
    resolve_audio_prompt_text,
    resolve_lora_source,
    resolve_prompt_text,
    save_generated_images,
    save_wav,
    target_audio_duration,
    trim_audio_leading_frame,
)

_PREQUANT_RE = re.compile(r"(?:^|[-_/])(?:q?[34568]bit|q[34568](?:_k)?|mxfp4|int4|int8)(?:$|[-_/])")


def _run_cancellable_subprocess(
    cmd: list[str],
    is_cancelled: Callable[[], bool],
    label: str,
) -> tuple[int, str]:
    """Runs a subprocess with `stdin=DEVNULL` while polling `is_cancelled()` so
    worker JSONL stdin is never stolen and cancellation terminates the child promptly."""
    from collections import deque

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    stderr_chunks: deque[bytes] = deque()
    stderr_total = [0]
    stderr_cap = 65536

    def _drain_stderr() -> None:
        if proc.stderr is None:
            return
        try:
            while True:
                data = proc.stderr.read(4096)
                if not data:
                    break
                stderr_chunks.append(data)
                stderr_total[0] += len(data)
                while stderr_total[0] > stderr_cap and len(stderr_chunks) > 1:
                    removed = stderr_chunks.popleft()
                    stderr_total[0] -= len(removed)
        except Exception:
            pass
        finally:
            try:
                proc.stderr.close()
            except Exception:
                pass

    import threading

    drain_t = threading.Thread(target=_drain_stderr, daemon=True)
    drain_t.start()
    try:
        while proc.poll() is None:
            if is_cancelled():
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                drain_t.join(timeout=2.0)
                raise CancelledError(f"cancelled during {label}")
            time.sleep(0.1)
        drain_t.join(timeout=2.0)
        return int(proc.returncode or 0), b"".join(stderr_chunks).decode("utf-8", errors="replace")
    except Exception:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        drain_t.join(timeout=2.0)
        raise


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
    import platform

    if sys.platform != "darwin" or platform.machine() != "arm64":
        return False
    try:
        import mlx.core  # noqa: F401

        return True
    except Exception:
        return False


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
    try:
        import mlx.core as mx
    except ImportError:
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


def _filter_kwargs(callable_obj: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Filters `kwargs` against `callable_obj`'s signature unless it accepts `**kwargs`."""
    try:
        sig = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return {k: v for k, v in kwargs.items() if v is not None}
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return {k: v for k, v in kwargs.items() if v is not None}
    allowed = set(sig.parameters.keys())
    return {k: v for k, v in kwargs.items() if k in allowed and v is not None}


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


def _resolve_mflux_loras(tuning: dict[str, Any], system: dict[str, Any]) -> tuple[list[str], list[float]]:
    proj_root_raw = (system or {}).get("_project_root")
    proj_root = Path(str(proj_root_raw)) if proj_root_raw else None
    paths: list[str] = []
    scales: list[float] = []
    for entry in normalize_lora_configs(tuning):
        src, weight_name = resolve_lora_source(
            entry["repo_id"], entry.get("weight_name"), project_root=proj_root
        )
        src_path = Path(src)
        if src_path.is_dir() and weight_name and (src_path / weight_name).is_file():
            paths.append(str(src_path / weight_name))
        else:
            paths.append(src)
        scales.append(float(entry.get("scale", 1.0)))
    return paths, scales


def _import_first(candidates: list[tuple[str, str]]) -> Any:
    last_err: Exception | None = None
    for mod_name, attr in candidates:
        try:
            mod = __import__(mod_name, fromlist=[attr])
            obj = getattr(mod, attr, None)
            if obj is not None:
                return obj
        except Exception as exc:
            last_err = exc
    raise ImportError(
        f"None of {[f'{m}.{a}' for m, a in candidates]} could be imported ({last_err})"
    )


def load_mflux_pipeline(
    family: str,
    model_id: str,
    system: dict[str, Any],
    tuning: dict[str, Any],
) -> MlxPipelineHandle:
    """Loads an Apple Silicon MLX image pipeline via `mflux` (or `diffusionkit` for SD 3.5)."""
    configure_mlx_memory(system)
    lower = model_id.lower()

    # Optional DiffusionKit path for Argmax MLX repos (SD 3.5 or `argmaxinc/mlx-FLUX.1-*`).
    if family == "sd35" or lower.startswith("argmaxinc/mlx-"):
        try:
            if family == "sd35":
                from diffusionkit.mlx import DiffusionPipeline as DkPipe  # type: ignore[import-not-found]

                pipe = DkPipe(
                    model_version=model_id,
                    low_memory_mode=is_mlx_low_ram(system),
                    w16=True,
                    a16=True,
                )
            else:
                from diffusionkit.mlx import FluxPipeline as DkFlux  # type: ignore[import-not-found]

                pipe = DkFlux(
                    model_version=model_id,
                    low_memory_mode=is_mlx_low_ram(system),
                    w16=True,
                    a16=True,
                )
            return MlxPipelineHandle(
                backend="diffusionkit",
                family=family,
                model_id=model_id,
                model=pipe,
                system=dict(system),
                tuning=dict(tuning),
            )
        except ImportError as exc:
            if family == "sd35":
                raise RuntimeError(
                    "Running Stable Diffusion 3.5 on MLX requires `diffusionkit` "
                    "(`pip install diffusionkit`). On Apple Silicon you can also run SD 3.5 "
                    "directly on PyTorch MPS by setting Device = MPS or Auto with standard weights."
                ) from exc
            # Fall through to mflux for argmaxinc FLUX repos if mflux is available.

    try:
        import mflux  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Apple Silicon MLX image generation requires `mflux`. "
            "Open Settings -> Runtime Dependencies and click Install / Update Dependencies "
            "(or run `.venv/bin/pip install -U mlx mflux`)."
        ) from exc

    ModelConfig = _import_first(
        [
            ("mflux.models.common.config", "ModelConfig"),
            ("mflux.config.model_config", "ModelConfig"),
        ]
    )

    quant_bits = resolve_mlx_quant_bits(model_id, system)
    lora_paths, lora_scales = _resolve_mflux_loras(tuning, system)
    low_ram = is_mlx_low_ram(system)
    is_custom_or_mlx_repo = is_mlx_repo_id(model_id) or Path(model_id).exists()

    def _build_model(cls: Any, model_cfg: Any) -> Any:
        # Always pass `model_path` when the user selected a non-default HF repo (e.g. Qwen-Image-2.1,
        # 2512, or a community fine-tune) so mflux never silently downloads the stock default instead.
        default_name = str(getattr(model_cfg, "model_name", "") or "").lower()
        selected_lower = str(model_id or "").lower()
        is_default_match = bool(default_name) and default_name == selected_lower
        repo_path = (
            model_id
            if (is_custom_or_mlx_repo or (model_id and not is_default_match))
            else None
        )
        init_kwargs: dict[str, Any] = {
            "model_config": model_cfg,
            "quantize": quant_bits,
            # Modern mflux uses `model_path`; older versions used `local_path`.
            "model_path": repo_path,
            "local_path": repo_path,
            "lora_paths": lora_paths or None,
            "lora_scales": lora_scales or None,
            "low_ram": low_ram,
        }
        return cls(**_filter_kwargs(cls.__init__, init_kwargs))

    if family == "flux3_klein":
        Flux3Cls = _import_first(
            [
                ("mflux.models.flux3.variants", "Flux3KleinEdit"),
                ("mflux.models.flux3.variants.edit.flux3_klein_edit", "Flux3KleinEdit"),
                ("mflux.models.flux3.variants", "Flux3Klein"),
            ]
        )
        is_base = "base" in lower
        cfg_fn = (
            getattr(ModelConfig, "flux3_image_klein_base", None)
            if is_base
            else getattr(ModelConfig, "flux3_image_klein", None)
        )
        model_cfg = cfg_fn() if callable(cfg_fn) else ModelConfig.from_name(model_id)
        model = _build_model(Flux3Cls, model_cfg)
        if low_ram and hasattr(model, "callbacks"):
            try:
                from mflux.callbacks.instances.memory_saver import MemorySaver

                model.callbacks.register(MemorySaver(model=model))
            except Exception:
                pass
    elif family == "flux2_klein_kv":
        Flux2Klein = _import_first(
            [
                ("mflux.models.flux2.variants", "Flux2Klein"),
                ("mflux.models.flux2.variants.txt2img.flux2_klein", "Flux2Klein"),
                ("mflux.flux2", "Flux2Klein"),
            ]
        )
        is_base = "base" in lower
        is_4b = "4b" in lower and "9b" not in lower
        is_kv = "kv" in lower
        if is_base and is_4b:
            cfg_fn = getattr(ModelConfig, "flux2_klein_base_4b", None) or getattr(
                ModelConfig, "flux2_klein_4b", None
            )
        elif is_base:
            cfg_fn = getattr(ModelConfig, "flux2_klein_base_9b", None) or getattr(
                ModelConfig, "flux2_klein_9b", None
            )
        elif is_4b:
            cfg_fn = getattr(ModelConfig, "flux2_klein_4b", None)
        elif is_kv:
            cfg_fn = getattr(ModelConfig, "flux2_klein_9b_kv", None) or getattr(
                ModelConfig, "flux2_klein_9b", None
            )
        else:
            cfg_fn = getattr(ModelConfig, "flux2_klein_9b", None)
        model_cfg = cfg_fn() if callable(cfg_fn) else ModelConfig.from_name(model_id)
        model = _build_model(Flux2Klein, model_cfg)
    elif family == "flux1":
        if "kontext" in lower:
            FluxCls = _import_first(
                [
                    ("mflux.models.flux.variants.kontext.flux_kontext", "Flux1Kontext"),
                    ("mflux.models.flux.variants", "Flux1Kontext"),
                    ("mflux.models.flux.variants.txt2img.flux", "Flux1"),
                    ("mflux", "Flux1"),
                ]
            )
            cfg_fn = getattr(ModelConfig, "dev_kontext", None) or getattr(ModelConfig, "dev", None)
            model_cfg = cfg_fn() if callable(cfg_fn) else ModelConfig.from_name("dev")
        else:
            FluxCls = _import_first(
                [
                    ("mflux.models.flux.variants.txt2img.flux", "Flux1"),
                    ("mflux.models.flux.variants", "Flux1"),
                    ("mflux", "Flux1"),
                ]
            )
            alias = "schnell" if "schnell" in lower else "dev"
            cfg_fn = getattr(ModelConfig, alias, None)
            model_cfg = cfg_fn() if callable(cfg_fn) else ModelConfig.from_name(alias)
        model = _build_model(FluxCls, model_cfg)
    elif family == "qwen_image":
        if "2.1" in lower or "2_1" in lower:
            QwenCls = _import_first(
                [
                    ("mflux.models.qwen21", "QwenImage21"),
                    ("mflux.models.qwen.variants.txt2img.qwen_image", "QwenImage"),
                ]
            )
            cfg_fn = getattr(ModelConfig, "qwen_image_21", None) or getattr(ModelConfig, "qwen_image", None)
        else:
            QwenCls = _import_first(
                [
                    ("mflux.models.qwen.variants.txt2img.qwen_image", "QwenImage"),
                    ("mflux.models.qwen", "QwenImage"),
                ]
            )
            cfg_fn = getattr(ModelConfig, "qwen_image", None)
        model_cfg = cfg_fn() if callable(cfg_fn) else None
        model = _build_model(QwenCls, model_cfg)
    elif family == "qwen_image_edit":
        QwenEditCls = _import_first(
            [
                ("mflux.models.qwen.variants.edit.qwen_image_edit", "QwenImageEdit"),
                ("mflux.models.qwen", "QwenImageEdit"),
                ("mflux.models.qwen.variants.txt2img.qwen_image", "QwenImage"),
            ]
        )
        cfg_fn = (
            (getattr(ModelConfig, "qwen_image_edit_2511", None) if "2511" in lower else None)
            or getattr(ModelConfig, "qwen_image_edit", None)
            or getattr(ModelConfig, "qwen_image", None)
        )
        model_cfg = cfg_fn() if callable(cfg_fn) else None
        model = _build_model(QwenEditCls, model_cfg)
    elif family == "z_image":
        ZImgCls = _import_first(
            [
                ("mflux.models.z_image.variants.z_image", "ZImage"),
                ("mflux.models.z_image", "ZImageTurbo" if "turbo" in lower else "ZImage"),
                ("mflux.models.z_image", "ZImage"),
                ("mflux.models.z_image", "ZImageTurbo"),
            ]
        )
        cfg_fn = (
            getattr(ModelConfig, "z_image_turbo", None)
            if "turbo" in lower
            else getattr(ModelConfig, "z_image", None)
        )
        model_cfg = cfg_fn() if callable(cfg_fn) else None
        model = _build_model(ZImgCls, model_cfg)
    else:
        raise RuntimeError(
            f"Adapter `{family}` does not have a native MLX `mflux` implementation yet. "
            "Switch Device to MPS or Auto to run it via PyTorch MPS."
        )

    return MlxPipelineHandle(
        backend="mflux",
        family=family,
        model_id=model_id,
        model=model,
        system=dict(system),
        tuning=dict(tuning),
    )


def _extract_pil_image(generated: Any) -> Any:
    """Normalizes `mflux` `GeneratedImage`, tuples, or raw `PIL.Image` into a `PIL.Image`."""
    if isinstance(generated, tuple) and generated:
        generated = generated[0]
    if hasattr(generated, "image") and generated.image is not None:
        return generated.image
    return generated


def run_mflux_image(
    handle: MlxPipelineHandle,
    project_root: Path,
    item: dict[str, Any],
    resolved_inputs: list[dict[str, Any]],
    system: dict[str, Any],
    is_cancelled: Callable[[], bool],
    on_progress: Callable[[int, int, str], None],
) -> Path | list[Path]:
    """Executes image generation or editing on a loaded `mflux` or `diffusionkit` MLX handle."""
    if is_cancelled():
        raise CancelledError(f"cancelled before MLX {handle.family} generation")

    tuning = item.get("tuning", {})
    prompt = resolve_prompt_text(project_root, item)
    neg = str(item.get("negative_prompt", "")).strip()
    width = opt_int(tuning, "width", 1024)
    height = opt_int(tuning, "height", 1024)
    model_lower = handle.model_id.lower()
    if handle.family == "flux3_klein":
        default_steps = 50 if "base" in model_lower else 16
    elif handle.family == "flux2_klein_kv":
        default_steps = 40 if ("base" in model_lower and "kv" not in model_lower) else 4
    elif "turbo" in model_lower:
        default_steps = 8
    else:
        default_steps = 20
    steps = opt_int(tuning, "steps", default_steps)
    seed = opt_int(tuning, "seed", 42)
    num_images = max(1, opt_int(tuning, "num_images_per_prompt", 1))
    is_qwen21 = handle.family == "qwen_image" and ("2.1" in model_lower or "21" in model_lower)
    guidance = (
        None
        if is_qwen21
        else (
            opt_float(tuning, "true_cfg_scale", 4.0)
            if handle.family in ("qwen_image", "qwen_image_edit")
            else (None if tuning.get("guidance_scale") is None else float(tuning["guidance_scale"]))
        )
    )
    strength = None if tuning.get("strength") is None else float(tuning["strength"])

    max_dim = int(tuning.get("max_reference_dim") or system.get("max_reference_dim", 1024))
    ref_paths = inputs_by_role(project_root, resolved_inputs, "reference")
    if handle.family == "flux3_klein":
        ref_paths = ref_paths[:10]
    tmp_refs: list[Path] = []
    images: list[Any] = []

    try:
        # Prepare resized/EXIF-transposed temp files so video frames or odd-sized refs work cleanly.
        prepared_ref_strs: list[str] = []
        if ref_paths:
            td = Path(tempfile.mkdtemp(prefix="ligma_mlx_ref_"))
            tmp_refs.append(td)
            for idx, rp in enumerate(ref_paths):
                im = load_reference_image(rp, max_dim=max_dim, align=16)
                dest = td / f"ref_{idx}.png"
                im.save(dest)
                prepared_ref_strs.append(str(dest))

        for img_idx in range(num_images):
            if is_cancelled():
                raise CancelledError(f"cancelled during MLX {handle.family} batch")
            cur_seed = seed + img_idx
            on_progress(
                img_idx,
                num_images,
                f"MLX ({handle.family}) generating image {img_idx + 1}/{num_images} ({steps} steps)...",
            )

            if handle.backend == "diffusionkit":
                dk_kwargs: dict[str, Any] = {
                    "prompt": prompt,
                    "negative_text": neg or "",
                    "num_steps": steps,
                    "cfg_weight": 0.0 if guidance is None else float(guidance),
                    "seed": cur_seed,
                    "latent_size": (height // 8, width // 8),
                }
                raw = handle.model.generate_image(**_filter_kwargs(handle.model.generate_image, dk_kwargs))
            else:
                if handle.family == "flux3_klein":
                    is_f3_base = "base" in model_lower
                    f3_guidance = guidance if is_f3_base else None
                    if prepared_ref_strs:
                        gen_kwargs: dict[str, Any] = {
                            "seed": cur_seed,
                            "prompt": prompt,
                            "image_paths": prepared_ref_strs,
                            "num_inference_steps": steps,
                            "width": width,
                            "height": height,
                            "guidance": f3_guidance,
                        }
                        if is_f3_base and neg:
                            gen_kwargs["negative_prompt"] = neg
                        raw = handle.model.generate_image(
                            **_filter_kwargs(handle.model.generate_image, gen_kwargs)
                        )
                    elif hasattr(handle.model, "_generate"):
                        _gen_kw: dict[str, Any] = {
                            "seed": cur_seed,
                            "prompt": prompt,
                            "num_inference_steps": steps,
                            "height": height,
                            "width": width,
                            "guidance": f3_guidance,
                        }
                        if is_f3_base and neg:
                            _gen_kw["negative_prompt"] = neg
                        raw = handle.model._generate(
                            **_filter_kwargs(handle.model._generate, _gen_kw)
                        )
                    else:
                        gen_kwargs = {
                            "seed": cur_seed,
                            "prompt": prompt,
                            "num_inference_steps": steps,
                            "width": width,
                            "height": height,
                            "guidance": f3_guidance,
                        }
                        if is_f3_base and neg:
                            gen_kwargs["negative_prompt"] = neg
                        raw = handle.model.generate_image(
                            **_filter_kwargs(handle.model.generate_image, gen_kwargs)
                        )
                else:
                    gen_kwargs = {
                        "seed": cur_seed,
                        "prompt": prompt,
                        "num_inference_steps": steps,
                        "width": width,
                        "height": height,
                    }
                    if neg:
                        gen_kwargs["negative_prompt"] = neg
                    if guidance is not None:
                        gen_kwargs["guidance"] = guidance
                    if strength is not None:
                        gen_kwargs["image_strength"] = strength
                    if prepared_ref_strs:
                        if len(prepared_ref_strs) > 1:
                            gen_kwargs["image_paths"] = prepared_ref_strs
                        gen_kwargs["image_path"] = prepared_ref_strs[0]
                    raw = handle.model.generate_image(**_filter_kwargs(handle.model.generate_image, gen_kwargs))

            images.append(_extract_pil_image(raw))
            on_progress(
                img_idx + 1,
                num_images,
                f"MLX ({handle.family}) finished image {img_idx + 1}/{num_images}",
            )
            if is_mlx_low_ram(system):
                cleanup_mlx()
    finally:
        for td in tmp_refs:
            shutil.rmtree(td, ignore_errors=True)
        cleanup_mlx()

    out_path = project_root / str(item["output_path"])
    saved = save_generated_images(images, out_path, tuning)
    return saved if len(saved) > 1 else saved[0]


def load_mlx_video_pipeline(
    family: str,
    model_id: str,
    system: dict[str, Any],
    tuning: dict[str, Any],
) -> MlxPipelineHandle:
    """Validates `mlx_video` availability and prepares a lazy handle for LTX-2 or Wan 2.x MLX."""
    configure_mlx_memory(system)
    try:
        import mlx_video  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            f"Running `{model_id}` on Apple Silicon MLX requires `mlx-video-with-audio` (`mlx_video`). "
            "Open Settings -> Runtime Dependencies and click Install / Update Dependencies "
            "(or run `.venv/bin/pip install -U mlx-video-with-audio`)."
        ) from exc

    return MlxPipelineHandle(
        backend="mlx_video",
        family=family,
        model_id=model_id,
        model=mlx_video,
        system=dict(system),
        tuning=dict(tuning),
    )


def run_mlx_video(
    handle: MlxPipelineHandle,
    project_root: Path,
    item: dict[str, Any],
    resolved_inputs: list[dict[str, Any]],
    system: dict[str, Any],
    is_cancelled: Callable[[], bool],
    on_progress: Callable[[int, int, str], None],
) -> Path:
    """Runs native Apple Silicon MLX video generation for LTX-2 (with audio) or Wan 2.1/2.2."""
    if is_cancelled():
        raise CancelledError(f"cancelled before MLX {handle.family} video generation")

    tuning = item.get("tuning", {})
    prompt = resolve_prompt_text(project_root, item)
    neg = str(item.get("negative_prompt", "")).strip()
    width = opt_int(tuning, "width", 768 if handle.family == "ltx_video" else 704)
    height = opt_int(tuning, "height", 512 if handle.family == "ltx_video" else 1280)
    num_frames = opt_int(tuning, "num_frames", 65 if handle.family == "ltx_video" else 81)
    steps = opt_int(tuning, "steps", 30)
    fps = opt_int(tuning, "fps", 24)
    seed = opt_int(tuning, "seed", 42)
    guidance = None if tuning.get("guidance_scale") is None else float(tuning["guidance_scale"])

    first_paths = inputs_by_role(project_root, resolved_inputs, "first_frame")
    if not first_paths:
        first_paths = inputs_by_role(project_root, resolved_inputs, "reference")

    out_path = project_root / str(item["output_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="ligma_mlx_vid_"))

    try:
        image_arg: str | None = None
        if first_paths:
            img = load_image_or_video_frame(first_paths[0], size=(width, height), which="last")
            img_file = tmp_dir / "first_frame.png"
            img.save(img_file)
            image_arg = str(img_file)

        on_progress(0, steps, f"MLX ({handle.family}) generating {num_frames} frames @ {fps} fps...")
        tmp_out = tmp_dir / "out.mp4"

        if handle.family == "ltx_video":
            gen_fn = None
            for mod_name, attr in (
                ("mlx_video.generate_dev", "generate_video_dev"),
                ("mlx_video.generate", "generate_video"),
                ("mlx_video", "generate_video"),
            ):
                try:
                    mod = __import__(mod_name, fromlist=[attr])
                    cand = getattr(mod, attr, None)
                    if callable(cand):
                        gen_fn = cand
                        break
                except Exception:
                    continue

            if gen_fn is not None:
                call_kwargs: dict[str, Any] = {
                    "model_repo": handle.model_id,
                    "prompt": prompt,
                    "negative_prompt": neg or None,
                    "height": height,
                    "width": width,
                    "num_frames": num_frames,
                    "fps": fps,
                    "num_inference_steps": steps,
                    "steps": steps,
                    "guidance_scale": guidance,
                    "seed": seed,
                    "image": image_arg,
                    "image_path": image_arg,
                    "output_path": str(tmp_out),
                }
                gen_fn(**_filter_kwargs(gen_fn, call_kwargs))
            else:
                cmd = [
                    sys.executable,
                    "-m",
                    "mlx_video.generate_dev",
                    "--model-repo",
                    handle.model_id,
                    "--prompt",
                    prompt,
                    "--height",
                    str(height),
                    "--width",
                    str(width),
                    "--num-frames",
                    str(num_frames),
                    "--fps",
                    str(fps),
                    "--num-inference-steps",
                    str(steps),
                    "--seed",
                    str(seed),
                    "--output-path",
                    str(tmp_out),
                ]
                if guidance is not None:
                    cmd.extend(["--guidance-scale", str(guidance)])
                if neg:
                    cmd.extend(["--negative-prompt", neg])
                if image_arg:
                    cmd.extend(["--image", image_arg])
                rc, err_txt = _run_cancellable_subprocess(cmd, is_cancelled, "MLX LTX-2 video generation")
                if rc != 0:
                    raise RuntimeError(
                        f"mlx_video LTX-2 generation failed (exit {rc}): {err_txt[-1200:]}"
                    )
        else:
            # Wan 2.1 / Wan 2.2 via `mlx_video.wan_2.generate`
            wan_fn = None
            for mod_name, attr in (
                ("mlx_video.wan_2.generate", "generate"),
                ("mlx_video.wan_2.generate", "generate_video"),
            ):
                try:
                    mod = __import__(mod_name, fromlist=[attr])
                    cand = getattr(mod, attr, None)
                    if callable(cand):
                        wan_fn = cand
                        break
                except Exception:
                    continue
            if wan_fn is not None:
                call_kwargs = {
                    "model_dir": handle.model_id,
                    "model_repo": handle.model_id,
                    "prompt": prompt,
                    "negative_prompt": neg or None,
                    "height": height,
                    "width": width,
                    "num_frames": num_frames,
                    "fps": fps,
                    "steps": steps,
                    "num_inference_steps": steps,
                    "guidance_scale": guidance,
                    "seed": seed,
                    "image": image_arg,
                    "image_path": image_arg,
                    "output_path": str(tmp_out),
                }
                wan_fn(**_filter_kwargs(wan_fn, call_kwargs))
            else:
                cmd = [
                    sys.executable,
                    "-m",
                    "mlx_video.wan_2.generate",
                    "--model-dir",
                    handle.model_id,
                    "--prompt",
                    prompt,
                    "--height",
                    str(height),
                    "--width",
                    str(width),
                    "--num-frames",
                    str(num_frames),
                    "--fps",
                    str(fps),
                    "--steps",
                    str(steps),
                    "--seed",
                    str(seed),
                    "--output-path",
                    str(tmp_out),
                ]
                if guidance is not None:
                    cmd.extend(["--guidance-scale", str(guidance)])
                if neg:
                    cmd.extend(["--negative-prompt", neg])
                if image_arg:
                    cmd.extend(["--image", image_arg])
                rc, err_txt = _run_cancellable_subprocess(cmd, is_cancelled, "MLX Wan video generation")
                if rc != 0:
                    raise RuntimeError(
                        f"mlx_video Wan generation failed (exit {rc}): {err_txt[-1200:]}"
                    )

        if is_cancelled():
            raise CancelledError(f"cancelled after MLX {handle.family} generation")

        if not tmp_out.is_file():
            raise RuntimeError(f"MLX video backend did not produce output file `{tmp_out}`")

        # Handle `drop_first_frame` cleanly if requested for multi-clip continuations.
        if tuning.get("drop_first_frame", False):
            import av
            import numpy as np

            frames: list[Any] = []
            audio_chunks: list[Any] = []
            audio_sr: int | None = None
            with av.open(str(tmp_out)) as container:
                has_audio_stream = len(container.streams.audio) > 0
                for f in container.decode(video=0):
                    frames.append(f.to_image().convert("RGB"))
                if has_audio_stream:
                    container.seek(0)
                    audio_sr = int(container.streams.audio[0].rate or 24000)
                    for af in container.decode(audio=0):
                        arr = af.to_ndarray()
                        if arr.ndim == 2:
                            # (channels, samples) -> (samples, channels)
                            arr = arr.T
                        audio_chunks.append(arr.astype(np.float32, copy=False))
            if len(frames) > 1:
                if audio_chunks and audio_sr:
                    full_audio = np.concatenate(audio_chunks, axis=0)
                    trimmed = trim_audio_leading_frame(full_audio, audio_sr, fps)
                    vid_only = tmp_dir / "video_trimmed.mp4"
                    aud_only = tmp_dir / "audio_trimmed.wav"
                    export_to_video_atomic(frames[1:], vid_only, fps=fps)
                    save_wav(aud_only, trimmed, audio_sr)
                    mux_video_and_audio(
                        video_path=vid_only,
                        audio_path=aud_only,
                        out_path=out_path,
                        mix_mode="replace",
                        gain_db=0.0,
                        video_has_audio=False,
                    )
                else:
                    export_to_video_atomic(frames[1:], out_path, fps=fps)
            else:
                _publish_file_atomic(tmp_out, out_path, "mlxvidtmp")
        else:
            _publish_file_atomic(tmp_out, out_path, "mlxvidtmp")

        on_progress(steps, steps, f"MLX ({handle.family}) video complete")
        return out_path
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        cleanup_mlx()


def run_mlx_ltx2_audio(
    handle: MlxPipelineHandle,
    project_root: Path,
    item: dict[str, Any],
    audio_cfg: dict[str, Any],
    video_path: Path,
    video_meta: dict[str, Any],
    audio_resolved_inputs: list[dict[str, Any]],
    system: dict[str, Any],
    is_cancelled: Callable[[], bool],
    on_progress: Callable[[int, int, str], None],
    out_wav_path: Path,
) -> Path:
    """Synthesizes synchronized audio from an LTX-2 MLX checkpoint into `out_wav_path`."""
    if is_cancelled():
        raise CancelledError("cancelled before MLX LTX-2 audio generation")

    prompt = resolve_audio_prompt_text(item, audio_cfg, project_root=project_root) or resolve_prompt_text(project_root, item)
    duration_s = min(12.0, target_audio_duration(audio_cfg, video_meta))
    fps = 24
    raw_frames = max(25, int(round(duration_s * fps)))
    num_frames = ((raw_frames - 1 + 4) // 8) * 8 + 1
    tmp_dir = Path(tempfile.mkdtemp(prefix="ligma_mlx_ltx_aud_"))
    try:
        tmp_vid = tmp_dir / "out.mp4"
        tmp_wav = tmp_dir / "out.wav"
        on_progress(0, 2, "MLX LTX-2 generating synchronized audio...")
        audio_tuning = audio_cfg.get("tuning") if isinstance(audio_cfg.get("tuning"), dict) else {}
        aud_steps = opt_int(audio_tuning, "steps", 0)
        aud_guidance = audio_tuning.get("guidance_scale")
        aud_seed = opt_int(audio_tuning, "seed", 42)
        aud_neg = str(audio_cfg.get("negative_prompt") or item.get("negative_prompt") or "").strip()
        cmd = [
            sys.executable,
            "-m",
            "mlx_video.generate_dev",
            "--model-repo",
            handle.model_id,
            "--prompt",
            prompt,
            "--height",
            "320",
            "--width",
            "512",
            "--num-frames",
            str(num_frames),
            "--seed",
            str(aud_seed),
            "--output-path",
            str(tmp_vid),
            "--output-audio",
            str(tmp_wav),
        ]
        if video_path and video_path.is_file():
            try:
                frame_img = load_image_or_video_frame(video_path, size=(512, 320), which="first")
                frame_path = tmp_dir / "first_frame.png"
                frame_img.save(frame_path)
                cmd.extend(["--image", str(frame_path)])
            except Exception:
                pass
        if aud_steps > 0:
            cmd.extend(["--num-inference-steps", str(aud_steps)])
        if aud_guidance is not None:
            cmd.extend(["--guidance-scale", str(aud_guidance)])
        if aud_neg:
            cmd.extend(["--negative-prompt", aud_neg])
        rc, err_txt = _run_cancellable_subprocess(cmd, is_cancelled, "MLX LTX-2 audio synthesis")
        if rc != 0 or not tmp_wav.is_file():
            raise RuntimeError(
                f"MLX LTX-2 audio synthesis failed (exit {rc}): {err_txt[-1000:]}"
            )
        out_wav_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tmp_wav, out_wav_path)
        on_progress(2, 2, "MLX LTX-2 audio complete")
        return out_wav_path
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        cleanup_mlx()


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


# Keep unused helper imports referenced for type-checkers / external reuse
_ = (mux_video_and_audio, save_wav, trim_audio_leading_frame)
