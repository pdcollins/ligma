"""Adapter for black-forest-labs/FLUX.2-dev (Flux2Pipeline, 32B + Mistral 3)."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable

from ..common import (
    CancelledError,
    apply_offload,
    apply_vae_memory_opts,
    attach_stage_status_hooks,
    cleanup_gpu,
    configure_torch_runtime,
    emit_active_status,
    inputs_by_role,
    is_cuda_device,
    load_reference_image,
    maybe_load_lora,
    opt_float,
    opt_int,
    pick_device,
    pick_dtype,
    release_pipeline_hooks,
    resolve_bnb_nf4,
    resolve_prompt_text,
    save_generated_images,
    staged_from_pretrained,
)

_MAX_CACHED_PROMPTS = 16


class _Flux2DevStagedHandle:
    """Staged text-encoder + transformer loader for `FLUX.2-dev` (`precompute_and_unload_text_encoder`).

    `FLUX.2-dev` pairs a 24B Mistral-3 text encoder (~48 GB BF16) with a 32B DiT (~64 GB BF16)
    — ~112 GB total, which exceeds macOS's ~98 GiB Metal ceiling on 128 GB Macs and creates
    heavy RAM pressure if loaded simultaneously. Staging encodes the prompt with Mistral-3 first,
    caches the tiny (~15 MB) CPU `prompt_embeds` tensor, frees Mistral-3 completely, and then
    loads `Flux2Pipeline(..., text_encoder=None, tokenizer=None)` (~64.3 GB), keeping peak
    unified RAM and Metal memory around ~70 GB instead of ~116 GB.
    """

    def __init__(
        self,
        model_id: str,
        device: str,
        dtype: Any,
        system: dict[str, Any],
        tuning: dict[str, Any],
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.dtype = dtype
        self.system = dict(system)
        self.tuning = dict(tuning)
        self.pipe: Any = None
        self._embed_cache: OrderedDict[str, Any] = OrderedDict()

    def encode_prompt_staged(
        self,
        prompt: str,
        on_progress: Callable[[int, int, str], None],
        steps: int,
    ) -> Any:
        cached = self._embed_cache.get(prompt)
        if cached is not None:
            self._embed_cache.move_to_end(prompt)
            return cached

        # Free the 64 GB DiT before loading the 48 GB Mistral-3 encoder so peak RAM never
        # spikes to ~112 GB on unified-memory / 64-128 GB systems.
        if self.pipe is not None:
            self.unload_diffusion()

        import torch
        from diffusers import Flux2Pipeline
        from transformers import AutoProcessor, Mistral3ForConditionalGeneration

        tokenizer = None
        text_encoder = None
        embeds = None
        try:
            emit_active_status("Loading FLUX.2-dev Mistral-3 text encoder...")
            tokenizer = AutoProcessor.from_pretrained(self.model_id, subfolder="tokenizer")
            text_encoder = Mistral3ForConditionalGeneration.from_pretrained(
                self.model_id,
                subfolder="text_encoder",
                torch_dtype=self.dtype,
            )
            offload_mode = str(self.system.get("offload_mode", "sequential_cpu")).lower()
            free_vram_gb = None
            if is_cuda_device(self.device) and hasattr(torch, "cuda") and torch.cuda.is_available():
                try:
                    free_bytes, _total = torch.cuda.mem_get_info(self.device)
                    free_vram_gb = free_bytes / float(1024**3)
                except Exception:
                    free_vram_gb = None
            should_offload_te = (
                is_cuda_device(self.device)
                and offload_mode != "none"
                and (free_vram_gb is None or free_vram_gb < 52.0)
            )
            if should_offload_te:
                emit_active_status("Configuring staged CPU offload for Mistral-3 text encoder...")
                offloaded = False
                try:
                    from diffusers.hooks import apply_group_offloading

                    apply_group_offloading(
                        text_encoder,
                        onload_device=torch.device(self.device),
                        offload_device=torch.device("cpu"),
                        offload_type="leaf_level",
                        low_cpu_mem_usage=True,
                    )
                    offloaded = True
                except Exception:
                    try:
                        from accelerate import cpu_offload

                        cpu_offload(text_encoder, execution_device=torch.device(self.device))
                        offloaded = True
                    except Exception:
                        offloaded = False
                if not offloaded:
                    text_encoder.to(self.device)
            else:
                emit_active_status("Moving Mistral-3 text encoder to device...")
                text_encoder.to(self.device)
            emit_active_status("Encoding prompt with Mistral-3 (staged)...")
            with torch.inference_mode():
                embeds = Flux2Pipeline._get_mistral_3_small_prompt_embeds(
                    text_encoder=text_encoder,
                    tokenizer=tokenizer,
                    prompt=prompt,
                    dtype=self.dtype,
                    device=torch.device(self.device),
                    max_sequence_length=512,
                )
                embeds_cpu = embeds.detach().to("cpu")
        finally:
            embeds = None
            text_encoder = None
            tokenizer = None
            cleanup_gpu()

        self._embed_cache[prompt] = embeds_cpu
        while len(self._embed_cache) > _MAX_CACHED_PROMPTS:
            self._embed_cache.popitem(last=False)
        return embeds_cpu

    def acquire_diffusion_pipe(
        self,
        on_progress: Callable[[int, int, str], None],
        steps: int,
    ) -> Any:
        if self.pipe is not None:
            return self.pipe

        import torch
        from diffusers import Flux2Pipeline

        emit_active_status("Loading FLUX.2-dev 32B transformer & VAE...")
        pipe = staged_from_pretrained(
            Flux2Pipeline,
            self.model_id,
            device=self.device,
            dtype=self.dtype,
            system=self.system,
            text_encoder=None,
            tokenizer=None,
            torch_dtype=self.dtype,
        )
        maybe_load_lora(pipe, self.tuning, self.system)
        apply_offload(pipe, torch, self.system, self.device)
        apply_vae_memory_opts(pipe, self.system)
        self.pipe = pipe
        return pipe

    def unload_diffusion(self) -> None:
        if self.pipe is not None:
            release_pipeline_hooks(self.pipe)
            self.pipe = None
            cleanup_gpu()

    def unload(self) -> None:
        self.unload_diffusion()
        self._embed_cache.clear()


def load_pipeline(model_id: str, system: dict[str, Any], tuning: dict[str, Any]) -> Any:
    import torch
    from diffusers import Flux2Pipeline

    device = pick_device(torch, system)
    dtype = pick_dtype(torch, system, device)
    configure_torch_runtime(torch, system, device)

    lower = model_id.lower()
    pre_4bit = "4bit" in lower or "bnb" in lower
    use_bnb_nf4 = resolve_bnb_nf4(system, device, model_id, pre_4bit=pre_4bit)

    if (
        not use_bnb_nf4
        and not pre_4bit
        and bool(system.get("precompute_and_unload_text_encoder", True))
    ):
        return _Flux2DevStagedHandle(model_id, device, dtype, system, tuning)

    load_kwargs: dict[str, Any] = {"torch_dtype": dtype}

    if use_bnb_nf4 and not pre_4bit:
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

    pipe = staged_from_pretrained(
        Flux2Pipeline,
        model_id,
        device=device,
        dtype=dtype,
        system=system,
        **load_kwargs,
    )
    maybe_load_lora(pipe, tuning, system)
    if (use_bnb_nf4 or pre_4bit) and is_cuda_device(device):
        emit_active_status("Configuring 4-bit model CPU offload...")
        pipe.enable_model_cpu_offload()
    else:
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
    import torch

    tuning = item.get("tuning", {})
    prompt = resolve_prompt_text(project_root, item)
    max_dim = int(tuning.get("max_reference_dim") or system.get("max_reference_dim", 1024))
    ref_paths = inputs_by_role(project_root, resolved_inputs, "reference")
    references = [load_reference_image(p, max_dim=max_dim, align=16) for p in ref_paths]

    steps = opt_int(tuning, "steps", 28)
    guidance = opt_float(tuning, "guidance_scale", 4.0)
    width = opt_int(tuning, "width", 1024)
    height = opt_int(tuning, "height", 1024)
    seed = opt_int(tuning, "seed", 42)
    num_images = max(1, opt_int(tuning, "num_images_per_prompt", 1))

    def step_cb(_pipe: Any, step_idx: int, _timestep: Any, cb_kwargs: dict[str, Any]) -> dict[str, Any]:
        if is_cancelled():
            raise CancelledError("cancelled during FLUX.2-dev denoising")
        on_progress(step_idx + 1, steps, f"FLUX.2-dev step {step_idx + 1}/{steps}")
        return cb_kwargs

    gen = torch.Generator("cpu").manual_seed(seed)
    call_kwargs: dict[str, Any] = {
        "height": height,
        "width": width,
        "num_inference_steps": steps,
        "guidance_scale": guidance,
        "num_images_per_prompt": num_images,
        "generator": gen,
        "callback_on_step_end": step_cb,
        "callback_on_step_end_tensor_inputs": ["latents"],
    }
    if references:
        call_kwargs["image"] = references[0] if len(references) == 1 else references

    local_stage_handles: list[Any] = []
    if isinstance(pipe, _Flux2DevStagedHandle):
        if is_cancelled():
            raise CancelledError("cancelled before FLUX.2-dev text encoding")
        embeds_cpu = pipe.encode_prompt_staged(prompt, on_progress, steps)
        if is_cancelled():
            raise CancelledError("cancelled before FLUX.2-dev transformer load")
        active_pipe = pipe.acquire_diffusion_pipe(on_progress, steps)
        exec_device = getattr(active_pipe, "_execution_device", None) or torch.device(pipe.device)
        call_kwargs["prompt"] = None
        call_kwargs["prompt_embeds"] = embeds_cpu.to(device=exec_device, dtype=pipe.dtype)
        local_stage_handles = attach_stage_status_hooks(
            active_pipe,
            lambda kind, msg: on_progress(steps if kind == "progress" else 0, steps, msg)
            if kind == "progress"
            else emit_active_status(msg),
        )
    else:
        active_pipe = pipe
        call_kwargs["prompt"] = prompt

    try:
        with torch.inference_mode():
            result = active_pipe(**call_kwargs)
    finally:
        for sh in local_stage_handles:
            try:
                sh.remove()
            except Exception:
                pass

    out_path = project_root / str(item["output_path"])
    saved = save_generated_images(list(result.images), out_path, tuning)
    return saved if len(saved) > 1 else saved[0]
