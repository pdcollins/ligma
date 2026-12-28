"""Apple Silicon MLX image pipelines (`mflux` & `diffusionkit`)."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable

from ..core.lora import normalize_lora_configs, resolve_lora_source
from ..core.media import inputs_by_role, load_reference_image, save_generated_images
from ..core.prompts import resolve_prompt_text
from ..core.protocol import CancelledError, opt_float, opt_int
from ..core.subprocess_utils import filter_kwargs as _filter_kwargs
from .env import (
    MlxPipelineHandle,
    cleanup_mlx,
    configure_mlx_memory,
    is_mlx_low_ram,
    is_mlx_repo_id,
    require_mlx_core,
    resolve_mlx_quant_bits,
)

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
    try:
        require_mlx_core()
    except ImportError as exc:
        raise RuntimeError(
            f"Apple Silicon MLX runtime unavailable ({exc}). "
            "Verify Metal GPU access or switch Device to MPS/CPU."
        ) from exc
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

