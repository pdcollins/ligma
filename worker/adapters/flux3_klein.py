"""Adapter for Black Forest Labs FLUX.3 Image Klein (`black-forest-labs/flux-3-image-klein` & `-base`).

Supports:
- Native Apple Silicon MLX via `mflux` (`Flux3Klein` / `Flux3KleinEdit`) when MLX routing is active.
- Diffusers `ModularPipeline` (`Flux3DistilledModularPipeline` / `Flux3ModularPipeline`), popping the
  optional 18.8 GB `prompt_upsampler` block so user / expanded prompts are encoded verbatim.
- Text-to-image, single-reference editing, multi-reference composition (up to 10 refs), bounding-box
  layout prompts, LoRA loading (`Flux3LoraLoaderMixin`), and optional GGUF / 4-bit NF4 transformers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from ..common import (
    CancelledError,
    apply_vae_memory_opts,
    attach_transformer_step_hooks,
    configure_torch_runtime,
    emit_active_status,
    enable_mps_staged_offload,
    inputs_by_role,
    is_cuda_device,
    load_reference_image,
    maybe_load_lora,
    opt_float,
    opt_int,
    pick_device,
    pick_dtype,
    resolve_bnb_nf4,
    resolve_gguf_source,
    resolve_prompt_text,
    run_modular_pipeline_staged,
    save_generated_images,
    should_use_disk_staged_unload,
)
from ..mlx_runtime import MlxPipelineHandle, load_mflux_pipeline, run_mflux_image, should_use_mlx

FLUX3_MAX_REFERENCES = 10


def _snap_16(val: int, default: int) -> int:
    v = int(val) if val and val > 0 else default
    return max(16, ((v + 8) // 16) * 16)


def load_pipeline(model_id: str, system: dict[str, Any], tuning: dict[str, Any]) -> Any:
    if should_use_mlx(model_id, system, tuning=tuning):
        return load_mflux_pipeline("flux3_klein", model_id, system, tuning)

    import torch
    from diffusers import ComponentsManager, ModularPipelineBlocks

    device = pick_device(torch, system)
    dtype = pick_dtype(torch, system, device)
    configure_torch_runtime(torch, system, device)

    lower = model_id.lower()
    is_base = "base" in lower
    default_base = (
        "black-forest-labs/flux-3-image-klein-base"
        if is_base
        else "black-forest-labs/flux-3-image-klein"
    )
    gguf_path, base_repo = resolve_gguf_source(model_id, tuning.get("gguf_file"), default_base)
    use_bnb_nf4 = False if gguf_path else resolve_bnb_nf4(system, device, model_id)
    repo_for_blocks = base_repo if gguf_path else model_id

    mode = str(system.get("offload_mode", "sequential_cpu")).lower()
    use_auto_offload = is_cuda_device(device) and mode != "none"
    cm: Any = None
    if use_auto_offload:
        cm = ComponentsManager()
        cm.enable_auto_cpu_offload(device=device)

    emit_active_status("Preparing FLUX.3 Image Klein modular pipeline...")
    try:
        blocks = ModularPipelineBlocks.from_pretrained(repo_for_blocks)
    except Exception:
        from diffusers.modular_pipelines.flux3 import Flux3AutoBlocks, Flux3DistilledAutoBlocks

        blocks = Flux3AutoBlocks() if is_base else Flux3DistilledAutoBlocks()

    # Pop the separate 18.8 GB Qwen3.5-9B prompt upsampler so ligma encodes user / expanded prompts
    # verbatim and never triggers an unexpected 19 GB background download.
    if hasattr(blocks, "sub_blocks"):
        blocks.sub_blocks.pop("prompt_upsampler", None)

    pipe = blocks.init_pipeline(repo_for_blocks, components_manager=cm)

    # BFL recommends FP32 for AutoencoderKLFlux2 with BF16/FP16 for transformer + Qwen3-VL.
    comp_dtype: Any = (
        dtype if dtype == torch.float32 else {"vae": torch.float32, "default": dtype}
    )

    use_staged = (
        should_use_disk_staged_unload(system, device, model_id=repo_for_blocks)
        and hasattr(pipe, "_blocks")
        and hasattr(pipe._blocks, "sub_blocks")
    )
    preloaded_components: set[str] = set()

    if gguf_path:
        from diffusers import Flux3Transformer2DModel, GGUFQuantizationConfig

        emit_active_status("Loading FLUX.3 GGUF transformer...")
        transformer = Flux3Transformer2DModel.from_single_file(
            gguf_path,
            quantization_config=GGUFQuantizationConfig(compute_dtype=dtype),
            torch_dtype=dtype,
            config=base_repo,
            subfolder="transformer",
        )
        pipe.update_components(transformer=transformer)
        preloaded_components.add("transformer")
        if not use_staged:
            non_tx_names = [
                name
                for name in getattr(pipe, "_component_specs", {}).keys()
                if name != "transformer"
            ]
            emit_active_status("Loading FLUX.3 text encoder & VAE components...")
            pipe.load_components(names=non_tx_names, dtype=comp_dtype)
    elif use_bnb_nf4:
        from diffusers import BitsAndBytesConfig as DiffusersBnBConfig
        from diffusers import Flux3Transformer2DModel

        emit_active_status("Loading FLUX.3 4-bit NF4 transformer...")
        transformer = Flux3Transformer2DModel.from_pretrained(
            model_id,
            subfolder="transformer",
            quantization_config=DiffusersBnBConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
            ),
            torch_dtype=dtype,
        )
        pipe.update_components(transformer=transformer)
        preloaded_components.add("transformer")
        if not use_staged:
            non_tx_names = [
                name
                for name in getattr(pipe, "_component_specs", {}).keys()
                if name != "transformer"
            ]
            emit_active_status("Loading FLUX.3 text encoder & VAE components...")
            pipe.load_components(names=non_tx_names, dtype=comp_dtype)
    elif not use_staged:
        emit_active_status("Loading FLUX.3 Image Klein components...")
        pipe.load_components(dtype=comp_dtype)

    if use_staged:
        # Load lightweight guider/tokenizer/scheduler upfront so `has_guider` and guidance config
        # work seamlessly before `run_modular_pipeline_staged` loads heavy stages on demand.
        light_names = [
            name
            for name in getattr(pipe, "_component_specs", {}).keys()
            if name not in ("text_encoder", "transformer", "vae", "prompt_upsampler")
            and getattr(pipe, name, None) is None
        ]
        if light_names:
            pipe.load_components(names=light_names, dtype=comp_dtype)
        if preloaded_components:
            maybe_load_lora(pipe, tuning, system)
        pipe._ligma_flux3_staged = {
            "device": device,
            "dtype": comp_dtype,
            "preloaded": preloaded_components,
        }
        return pipe

    maybe_load_lora(pipe, tuning, system)

    if not use_auto_offload:
        if device == "mps" and mode != "none":
            emit_active_status("Configuring Apple Silicon MPS staged offload for FLUX.3...")
            enable_mps_staged_offload(pipe, torch, target_device=device, system=system)
        elif hasattr(pipe, "to"):
            emit_active_status(f"Moving FLUX.3 Image Klein to {device}...")
            pipe.to(device)

    apply_vae_memory_opts(pipe, system)
    return pipe


def _extract_images(result: Any) -> list[Any]:
    if isinstance(result, list):
        return result
    if isinstance(result, dict):
        imgs = result.get("images")
        if imgs is not None:
            return list(imgs)
    imgs = getattr(result, "images", None)
    if imgs is not None:
        return list(imgs)
    raise RuntimeError(f"FLUX.3 pipeline returned unexpected output type: {type(result).__name__}")


def run_item(
    pipe: Any,
    project_root: Path,
    item: dict[str, Any],
    resolved_inputs: list[dict[str, Any]],
    system: dict[str, Any],
    is_cancelled: Callable[[], bool],
    on_progress: Callable[[int, int, str], None],
) -> Path | list[Path]:
    if isinstance(pipe, MlxPipelineHandle):
        return run_mflux_image(
            pipe, project_root, item, resolved_inputs, system, is_cancelled, on_progress
        )

    import torch

    if is_cancelled():
        raise CancelledError("cancelled before FLUX.3 generation")

    tuning = item.get("tuning", {})
    prompt = resolve_prompt_text(project_root, item)
    neg = str(item.get("negative_prompt", "")).strip()
    max_dim = int(tuning.get("max_reference_dim") or system.get("max_reference_dim", 1024))
    ref_paths = inputs_by_role(project_root, resolved_inputs, "reference")[:FLUX3_MAX_REFERENCES]
    references = [load_reference_image(p, max_dim=max_dim, align=16) for p in ref_paths]

    model_lower = str(item.get("model_id", "")).lower()
    has_guider = getattr(pipe, "guider", None) is not None
    is_base = has_guider or ("base" in model_lower)
    default_steps = 50 if is_base else 16
    steps = opt_int(tuning, "steps", default_steps)
    width = _snap_16(opt_int(tuning, "width", 1024), 1024)
    height = _snap_16(opt_int(tuning, "height", 1024), 1024)
    seed = opt_int(tuning, "seed", 42)
    num_images = max(1, opt_int(tuning, "num_images_per_prompt", 1))

    if has_guider:
        guidance_val = opt_float(tuning, "guidance_scale", 3.5)
        guider = pipe.guider
        if hasattr(guider, "new"):
            pipe.guider = guider.new(guidance_scale=guidance_val)

    gen = torch.Generator("cpu").manual_seed(seed)
    call_kwargs: dict[str, Any] = {
        "prompt": prompt,
        "height": height,
        "width": width,
        "num_inference_steps": steps,
        "num_images_per_prompt": num_images,
        "generator": gen,
        "output": "images",
    }
    if references:
        call_kwargs["image"] = references[0] if len(references) == 1 else references
    if is_base and has_guider:
        call_kwargs["negative_prompt"] = neg

    # Track per-step progress and cooperative cancellation across ModularPipeline's denoise loop.
    # (Stage status hooks are already attached by `worker/main.py`.)
    passes_per_step = 2 if getattr(pipe, "requires_unconditional_embeds", False) else 1
    staged_meta = getattr(pipe, "_ligma_flux3_staged", None)

    on_progress(0, steps, f"FLUX.3 Image Klein running ({steps} steps)...")
    if isinstance(staged_meta, dict):
        staged_kwargs = dict(call_kwargs)
        out_spec = staged_kwargs.pop("output", "images")
        result = run_modular_pipeline_staged(
            pipe,
            staged_kwargs,
            device=str(staged_meta["device"]),
            dtype=staged_meta["dtype"],
            system=system,
            tuning=tuning,
            output=out_spec,
            preloaded_components=set(staged_meta.get("preloaded") or ()),
            on_before_denoise=lambda p: attach_transformer_step_hooks(
                p,
                steps,
                "FLUX.3 Image Klein",
                on_progress,
                is_cancelled,
                torch,
                passes_per_step=passes_per_step,
            ),
            is_cancelled=is_cancelled,
        )
    else:
        step_handles = attach_transformer_step_hooks(
            pipe,
            steps,
            "FLUX.3 Image Klein",
            on_progress,
            is_cancelled,
            torch,
            passes_per_step=passes_per_step,
        )
        try:
            with torch.inference_mode():
                result = pipe(**call_kwargs)
        finally:
            for h in step_handles:
                try:
                    h.remove()
                except Exception:
                    pass

    if is_cancelled():
        raise CancelledError("cancelled after FLUX.3 generation")

    images = _extract_images(result)
    out_path = project_root / str(item["output_path"])
    saved = save_generated_images(images, out_path, tuning)
    return saved if len(saved) > 1 else saved[0]
