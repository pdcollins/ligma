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
    maybe_resize_output,
    pick_device,
    pick_dtype,
    resolve_prompt_text,
)


def _is_qwen21(model_id: str) -> bool:
    lower = model_id.lower()
    return "2.1" in lower or "2_1" in lower


def load_pipeline(model_id: str, system: dict[str, Any], tuning: dict[str, Any]) -> Any:
    import torch
    from diffusers import DiffusionPipeline

    device = pick_device(torch, system)
    dtype = pick_dtype(torch, system, device)
    configure_torch_runtime(torch, system, device)

    if _is_qwen21(model_id):
        try:
            from diffusers import QwenImage21Pipeline

            pipe = QwenImage21Pipeline.from_pretrained(model_id, torch_dtype=dtype)
        except Exception:
            pipe = DiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)
    else:
        gguf_file = tuning.get("gguf_file")
        if gguf_file:
            from diffusers import (
                GGUFQuantizationConfig,
                QwenImagePipeline,
                QwenImageTransformer2DModel,
            )

            transformer = QwenImageTransformer2DModel.from_single_file(
                str(gguf_file),
                quantization_config=GGUFQuantizationConfig(compute_dtype=dtype),
                torch_dtype=dtype,
                config=model_id,
                subfolder="transformer",
            )
            pipe = QwenImagePipeline.from_pretrained(
                model_id, transformer=transformer, torch_dtype=dtype
            )
        else:
            try:
                from diffusers import QwenImagePipeline

                pipe = QwenImagePipeline.from_pretrained(model_id, torch_dtype=dtype)
            except Exception:
                pipe = DiffusionPipeline.from_pretrained(model_id, torch_dtype=dtype)

    apply_offload(pipe, torch, system, device)
    apply_vae_memory_opts(pipe, system)
    maybe_load_lora(pipe, tuning)
    return pipe


def run_item(
    pipe: Any,
    project_root: Path,
    item: dict[str, Any],
    resolved_inputs: list[dict[str, Any]],
    system: dict[str, Any],
    is_cancelled: Callable[[], bool],
    on_progress: Callable[[int, int, str], None],
) -> Path:
    import torch

    tuning = item.get("tuning", {})
    model_id = str(item.get("model_id", ""))
    is_21 = _is_qwen21(model_id)

    prompt = resolve_prompt_text(project_root, item)
    neg = str(item.get("negative_prompt", "")).strip() or " "
    max_dim = int(tuning.get("max_reference_dim") or system.get("max_reference_dim", 1024))
    ref_paths = inputs_by_role(project_root, resolved_inputs, "reference")

    steps = int(tuning.get("steps", 40))
    width = int(tuning.get("width", 1024))
    height = int(tuning.get("height", 1024))
    seed = int(tuning.get("seed", 42))
    num_images = int(tuning.get("num_images_per_prompt", 1))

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
        if tuning.get("guidance_scale") is not None:
            call_kwargs["guidance_scale"] = float(tuning["guidance_scale"])
    else:
        call_kwargs["negative_prompt"] = neg
        call_kwargs["true_cfg_scale"] = float(tuning.get("true_cfg_scale") or 4.0)

    with torch.inference_mode():
        result = pipe(**call_kwargs)

    img = maybe_resize_output(result.images[0].convert("RGB"), tuning)
    out_path = project_root / str(item["output_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path
