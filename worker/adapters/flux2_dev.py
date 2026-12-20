"""Adapter for black-forest-labs/FLUX.2-dev (Flux2Pipeline, 32B + Mistral 3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from ..common import (
    CancelledError,
    apply_offload,
    apply_vae_memory_opts,
    configure_torch_runtime,
    maybe_load_lora,
    maybe_resize_output,
    pick_device,
    pick_dtype,
    resolve_prompt_text,
)


def load_pipeline(model_id: str, system: dict[str, Any], tuning: dict[str, Any]) -> Any:
    import torch
    from diffusers import Flux2Pipeline

    device = pick_device(torch, system)
    dtype = pick_dtype(torch, system, device)
    configure_torch_runtime(torch, system, device)

    lower = model_id.lower()
    pre_4bit = "4bit" in lower or "bnb" in lower
    quant = str(system.get("quantization", "none")).lower()
    load_kwargs: dict[str, Any] = {"torch_dtype": dtype}

    if quant == "bnb_nf4" and not pre_4bit:
        from diffusers import BitsAndBytesConfig as DiffusersBnBConfig
        from transformers import BitsAndBytesConfig as TransformersBnBConfig

        load_kwargs["quantization_config"] = {
            "transformer": DiffusersBnBConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
            ),
            "text_encoder": TransformersBnBConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
            ),
        }

    pipe = Flux2Pipeline.from_pretrained(model_id, **load_kwargs)
    if (quant == "bnb_nf4" or pre_4bit) and device == "cuda":
        pipe.enable_model_cpu_offload()
    else:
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
    prompt = resolve_prompt_text(project_root, item)

    steps = int(tuning.get("steps", 28))
    guidance = float(4.0 if tuning.get("guidance_scale") is None else tuning["guidance_scale"])
    width = int(tuning.get("width", 1024))
    height = int(tuning.get("height", 1024))
    seed = int(tuning.get("seed", 42))
    num_images = int(tuning.get("num_images_per_prompt", 1))

    def step_cb(_pipe: Any, step_idx: int, _timestep: Any, cb_kwargs: dict[str, Any]) -> dict[str, Any]:
        if is_cancelled():
            raise CancelledError("cancelled during FLUX.2-dev denoising")
        on_progress(step_idx + 1, steps, f"FLUX.2-dev step {step_idx + 1}/{steps}")
        return cb_kwargs

    gen = torch.Generator("cpu").manual_seed(seed)
    with torch.inference_mode():
        result = pipe(
            prompt=prompt,
            height=height,
            width=width,
            num_inference_steps=steps,
            guidance_scale=guidance,
            num_images_per_prompt=num_images,
            generator=gen,
            callback_on_step_end=step_cb,
            callback_on_step_end_tensor_inputs=["latents"],
        )

    img = maybe_resize_output(result.images[0].convert("RGB"), tuning)
    out_path = project_root / str(item["output_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path
