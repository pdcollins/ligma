"""Adapter for black-forest-labs/FLUX.2-klein-9b-kv (Flux2KleinKVPipeline)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from ..common import (
    CancelledError,
    apply_offload,
    apply_vae_memory_opts,
    configure_torch_runtime,
    inputs_by_role,
    load_reference_image,
    maybe_load_lora,
    opt_float,
    opt_int,
    pick_device,
    pick_dtype,
    resolve_prompt_text,
    save_generated_images,
    staged_from_pretrained,
)
from ..mlx_runtime import MlxPipelineHandle, load_mflux_pipeline, run_mflux_image, should_use_mlx


def load_pipeline(model_id: str, system: dict[str, Any], tuning: dict[str, Any]) -> Any:
    if should_use_mlx(model_id, system, tuning=tuning):
        return load_mflux_pipeline("flux2_klein_kv", model_id, system, tuning)
    import torch
    from diffusers import DiffusionPipeline, Flux2KleinKVPipeline

    device = pick_device(torch, system)
    dtype = pick_dtype(torch, system, device)
    configure_torch_runtime(torch, system, device)

    lower = model_id.lower()
    if "kv" in lower:
        pipe = staged_from_pretrained(
            Flux2KleinKVPipeline,
            model_id,
            device=device,
            dtype=dtype,
            system=system,
            torch_dtype=dtype,
        )
    else:
        try:
            from diffusers import Flux2KleinPipeline

            pipe = staged_from_pretrained(
                Flux2KleinPipeline,
                model_id,
                device=device,
                dtype=dtype,
                system=system,
                torch_dtype=dtype,
            )
        except Exception:
            pipe = staged_from_pretrained(
                DiffusionPipeline,
                model_id,
                device=device,
                dtype=dtype,
                system=system,
                torch_dtype=dtype,
            )
    maybe_load_lora(pipe, tuning, system)
    apply_offload(pipe, torch, system, device)
    apply_vae_memory_opts(pipe, system)
    return pipe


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
        return run_mflux_image(pipe, project_root, item, resolved_inputs, system, is_cancelled, on_progress)
    import inspect
    import torch

    tuning = item.get("tuning", {})
    prompt = resolve_prompt_text(project_root, item)
    max_dim = int(tuning.get("max_reference_dim") or system.get("max_reference_dim", 768))
    ref_paths = inputs_by_role(project_root, resolved_inputs, "reference")
    references = [load_reference_image(p, max_dim=max_dim, align=16) for p in ref_paths]

    model_lower = str(item.get("model_id", "")).lower()
    is_base_model = "base" in model_lower and "kv" not in model_lower
    default_steps = 40 if is_base_model else 4
    steps = opt_int(tuning, "steps", default_steps)
    width = opt_int(tuning, "width", 1024)
    height = opt_int(tuning, "height", 1024)
    seed = opt_int(tuning, "seed", 42)
    num_images = max(1, opt_int(tuning, "num_images_per_prompt", 1))

    def step_cb(_pipe: Any, step_idx: int, _timestep: Any, cb_kwargs: dict[str, Any]) -> dict[str, Any]:
        if is_cancelled():
            raise CancelledError("cancelled during FLUX.2-klein denoising")
        on_progress(step_idx + 1, steps, f"FLUX.2-klein step {step_idx + 1}/{steps}")
        return cb_kwargs

    gen = torch.Generator("cpu").manual_seed(seed)
    call_kwargs: dict[str, Any] = {
        "prompt": prompt,
        "image": references if references else None,
        "height": height,
        "width": width,
        "num_inference_steps": steps,
        "num_images_per_prompt": num_images,
        "generator": gen,
        "callback_on_step_end": step_cb,
        "callback_on_step_end_tensor_inputs": ["latents"],
    }
    call_params: set[str] = set()
    try:
        call_params = set(inspect.signature(pipe.__call__).parameters.keys())
    except (TypeError, ValueError):
        pass

    guidance_val = opt_float(tuning, "guidance_scale", 4.0)
    neg = str(item.get("negative_prompt", "")).strip()
    if is_base_model and tuning.get("guidance_scale") is not None:
        if not call_params or "guidance_scale" in call_params:
            call_kwargs["guidance_scale"] = guidance_val

    with torch.inference_mode():
        if is_base_model and neg and guidance_val > 1.0:
            if "negative_prompt" in call_params:
                call_kwargs["negative_prompt"] = neg
            elif "negative_prompt_embeds" in call_params and hasattr(pipe, "encode_prompt"):
                # Flux2KleinPipeline takes pre-encoded `negative_prompt_embeds` (not raw
                # `negative_prompt` text) and repeats them by `num_images_per_prompt` internally.
                exec_device = getattr(pipe, "_execution_device", None)
                neg_embeds, _ = pipe.encode_prompt(
                    prompt=neg,
                    device=exec_device,
                    num_images_per_prompt=1,
                )
                call_kwargs["negative_prompt_embeds"] = neg_embeds
        result = pipe(**call_kwargs)

    out_path = project_root / str(item["output_path"])
    saved = save_generated_images(list(result.images), out_path, tuning)
    return saved if len(saved) > 1 else saved[0]
