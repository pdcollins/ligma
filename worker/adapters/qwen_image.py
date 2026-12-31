"""Adapter for Qwen-Image-2.1 (QwenImage21Pipeline) and Qwen-Image / 2512 (QwenImagePipeline)."""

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


def _is_qwen21(model_id: str) -> bool:
    lower = model_id.lower()
    return "2.1" in lower or "2_1" in lower


def load_pipeline(model_id: str, system: dict[str, Any], tuning: dict[str, Any]) -> Any:
    if should_use_mlx(model_id, system, tuning=tuning):
        return load_mflux_pipeline("qwen_image", model_id, system, tuning)
    import torch
    from diffusers import DiffusionPipeline

    device = pick_device(torch, system)
    dtype = pick_dtype(torch, system, device)
    configure_torch_runtime(torch, system, device)

    if _is_qwen21(model_id):
        try:
            from diffusers import QwenImage21Pipeline

            pipe = staged_from_pretrained(
                QwenImage21Pipeline,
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
    else:
        default_base = "Qwen/Qwen-Image-2512" if "2512" in model_id.lower() else "Qwen/Qwen-Image"
        gguf_path, base_repo = resolve_gguf_source(model_id, tuning.get("gguf_file"), default_base)
        if gguf_path:
            from diffusers import (
                GGUFQuantizationConfig,
                QwenImagePipeline,
                QwenImageTransformer2DModel,
            )

            transformer = QwenImageTransformer2DModel.from_single_file(
                gguf_path,
                quantization_config=GGUFQuantizationConfig(compute_dtype=dtype),
                torch_dtype=dtype,
                config=base_repo,
                subfolder="transformer",
            )
            pipe = staged_from_pretrained(
                QwenImagePipeline,
                base_repo,
                device=device,
                dtype=dtype,
                system=system,
                transformer=transformer,
                torch_dtype=dtype,
            )
        else:
            try:
                from diffusers import QwenImagePipeline

                pipe = staged_from_pretrained(
                    QwenImagePipeline,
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
    import torch

    tuning = item.get("tuning", {})
    model_id = str(item.get("model_id", ""))
    is_21 = _is_qwen21(model_id)

    prompt = resolve_prompt_text(project_root, item)
    neg = str(item.get("negative_prompt", "")).strip() or " "
    max_dim = int(tuning.get("max_reference_dim") or system.get("max_reference_dim", 1024))
    ref_paths = inputs_by_role(project_root, resolved_inputs, "reference")

    steps = opt_int(tuning, "steps", 40)
    width = opt_int(tuning, "width", 1024)
    height = opt_int(tuning, "height", 1024)
    seed = opt_int(tuning, "seed", 42)
    num_images = max(1, opt_int(tuning, "num_images_per_prompt", 1))

    def step_cb(_pipe: Any, step_idx: int, _timestep: Any, cb_kwargs: dict[str, Any]) -> dict[str, Any]:
        if is_cancelled():
            raise CancelledError("cancelled during Qwen-Image denoising")
        on_progress(step_idx + 1, steps, f"Qwen-Image step {step_idx + 1}/{steps}")
        return cb_kwargs

    gen = torch.Generator("cpu").manual_seed(seed)
    call_kwargs: dict[str, Any] = {
        "prompt": prompt,
        "width": width,
        "height": height,
        "num_inference_steps": steps,
        "num_images_per_prompt": num_images,
        "generator": gen,
        "callback_on_step_end": step_cb,
        "callback_on_step_end_tensor_inputs": ["latents"],
    }

    if is_21:
        if ref_paths:
            refs = [load_reference_image(p, max_dim=max_dim, align=16) for p in ref_paths]
            call_kwargs["image"] = refs[0] if len(refs) == 1 else refs
    else:
        call_kwargs["negative_prompt"] = neg
        call_kwargs["true_cfg_scale"] = opt_float(tuning, "true_cfg_scale", 4.0)

    with torch.inference_mode():
        result = pipe(**call_kwargs)

    out_path = project_root / str(item["output_path"])
    saved = save_generated_images(list(result.images), out_path, tuning)
    return saved if len(saved) > 1 else saved[0]
