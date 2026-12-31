"""Adapter for Qwen-Image-Edit-2511 (GGUF or BF16 via QwenImageEditPlusPipeline)."""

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
    resolve_gguf_source,
    resolve_prompt_text,
    save_generated_images,
    staged_from_pretrained,
)
from ..mlx_runtime import MlxPipelineHandle, load_mflux_pipeline, run_mflux_image, should_use_mlx


def load_pipeline(model_id: str, system: dict[str, Any], tuning: dict[str, Any]) -> Any:
    if should_use_mlx(model_id, system, tuning=tuning):
        return load_mflux_pipeline("qwen_image_edit", model_id, system, tuning)
    import torch
    from diffusers import (
        GGUFQuantizationConfig,
        QwenImageEditPlusPipeline,
        QwenImageTransformer2DModel,
    )

    device = pick_device(torch, system)
    dtype = pick_dtype(torch, system, device)
    configure_torch_runtime(torch, system, device)

    gguf_path, base_repo = resolve_gguf_source(
        model_id, tuning.get("gguf_file"), "Qwen/Qwen-Image-Edit-2511"
    )
    if gguf_path:
        transformer = QwenImageTransformer2DModel.from_single_file(
            gguf_path,
            quantization_config=GGUFQuantizationConfig(compute_dtype=dtype),
            torch_dtype=dtype,
            config=base_repo,
            subfolder="transformer",
        )
        pipe = staged_from_pretrained(
            QwenImageEditPlusPipeline,
            base_repo,
            device=device,
            dtype=dtype,
            system=system,
            transformer=transformer,
            torch_dtype=dtype,
        )
    else:
        pipe = staged_from_pretrained(
            QwenImageEditPlusPipeline,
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
    import torch

    tuning = item.get("tuning", {})
    prompt = resolve_prompt_text(project_root, item)
    neg = str(item.get("negative_prompt", "")).strip() or " "
    max_dim = int(tuning.get("max_reference_dim") or system.get("max_reference_dim", 1024))
    ref_paths = inputs_by_role(project_root, resolved_inputs, "reference")
    references = [load_reference_image(p, max_dim=max_dim, align=16) for p in ref_paths]
    if not references:
        raise ValueError("Qwen-Image-Edit requires at least one reference image input")

    steps = opt_int(tuning, "steps", 40)
    true_cfg = opt_float(tuning, "true_cfg_scale", 4.0)
    seed = opt_int(tuning, "seed", 42)

    def step_cb(_pipe: Any, step_idx: int, _timestep: Any, cb_kwargs: dict[str, Any]) -> dict[str, Any]:
        if is_cancelled():
            raise CancelledError("cancelled during Qwen-Image-Edit denoising")
        on_progress(step_idx + 1, steps, f"Qwen-Image-Edit step {step_idx + 1}/{steps}")
        return cb_kwargs

    call_kwargs: dict[str, Any] = {
        "image": references,
        "prompt": prompt,
        "negative_prompt": neg,
        "true_cfg_scale": true_cfg,
        "guidance_scale": 1.0,
        "num_inference_steps": steps,
        "generator": torch.Generator("cpu").manual_seed(seed),
        "callback_on_step_end": step_cb,
        "callback_on_step_end_tensor_inputs": ["latents"],
    }
    if tuning.get("height") and tuning.get("width"):
        call_kwargs["height"] = int(tuning["height"])
        call_kwargs["width"] = int(tuning["width"])

    with torch.inference_mode():
        result = pipe(**call_kwargs)

    out_path = project_root / str(item["output_path"])
    saved = save_generated_images(list(result.images), out_path, tuning)
    return saved if len(saved) > 1 else saved[0]
