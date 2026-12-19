"""Adapter for ideogram-ai/Ideogram-4.6-dev (Ideogram46Pipeline)."""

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
    pick_device,
    pick_dtype,
    resolve_prompt_text,
)


def load_pipeline(model_id: str, system: dict[str, Any], tuning: dict[str, Any]) -> Any:
    import torch
    from diffusers import Ideogram46Pipeline

    device = pick_device(torch, system)
    dtype = pick_dtype(torch, system, device)
    configure_torch_runtime(torch, system, device)

    quant = str(system.get("quantization", "none")).lower()
    load_kwargs: dict[str, Any] = {"torch_dtype": dtype}
    if quant == "bnb_nf4":
        from diffusers import BitsAndBytesConfig as DiffusersBnBConfig
        from transformers import BitsAndBytesConfig as TransformersBnBConfig

        skip_modules = list(system.get("bnb_skip_modules", ["adaln_modulation"]))
        load_kwargs["quantization_config"] = {
            "transformer": DiffusersBnBConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
                llm_int8_skip_modules=skip_modules,
            ),
            "text_encoder": TransformersBnBConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
            ),
        }

    pipe = Ideogram46Pipeline.from_pretrained(model_id, **load_kwargs)
    if quant == "bnb_nf4" and device == "cuda":
        pipe.enable_model_cpu_offload()
    else:
        apply_offload(pipe, torch, system, device)
    apply_vae_memory_opts(pipe, system)

    lora_weights = tuning.get("lora_weights")
    if lora_weights:
        pipe.load_lora_weights(str(lora_weights))
        pipe.fuse_lora(components=["transformer"])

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
    max_dim = int(tuning.get("max_reference_dim") or system.get("max_reference_dim", 1024))
    ref_paths = inputs_by_role(project_root, resolved_inputs, "reference")
    references = [load_reference_image(p, max_dim=max_dim, align=32) for p in ref_paths]

    seed = int(tuning.get("seed", 42))
    steps = int(tuning.get("steps", 12))
    call_kwargs: dict[str, Any] = {
        "prompt": prompt,
        "generator": torch.Generator("cpu").manual_seed(seed),
    }

    if references:
        call_kwargs["reference_images"] = [references]
    else:
        call_kwargs["height"] = int(tuning.get("height", 1024))
        call_kwargs["width"] = int(tuning.get("width", 1024))

    if tuning.get("lora_weights"):
        call_kwargs["num_inference_steps"] = steps
        call_kwargs["guidance_scale"] = float(tuning.get("guidance_scale", 1.0))

    if is_cancelled():
        raise CancelledError("cancelled before Ideogram 4.6 run")

    on_progress(1, steps, f"Running Ideogram 4.6 ({steps} steps)...")
    with torch.inference_mode():
        img = pipe(**call_kwargs).images[0].convert("RGB")
    on_progress(steps, steps, "Ideogram 4.6 complete")

    out_path = project_root / str(item["output_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path
