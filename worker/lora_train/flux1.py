"""FLUX.1 LoRA training engine (`FluxTransformer2DModel` + `AutoencoderKL` + CLIP-L / T5-XXL).

Supports `black-forest-labs/FLUX.1-dev`, `FLUX.1-schnell`, and `FLUX.1-Kontext-dev` via the
same memory-efficient 3-phase lifecycle (VAE cache -> Text Encoder cache -> PEFT Transformer
rectified flow-matching training -> atomic Diffusers `.safetensors` save).
"""

from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Callable

from ..common import (
    CancelledError,
    cleanup_gpu,
    configure_torch_runtime,
    is_cuda_device,
    pick_device,
    pick_dtype,
)
from .dataset import (
    collect_training_samples,
    crop_and_resize_for_bucket,
    effective_trigger_phrase,
)
from .flux2_klein import (
    _build_optimizer,
    _pil_to_normalized_tensor,
    compute_lr_scale,
    sample_flow_sigmas,
)

FLUX1_ATTN_ONLY_REGEX = (
    r".*(transformer_blocks\.\d+\.attn\.(to_q|to_k|to_v|to_out\.0|add_q_proj|add_k_proj|add_v_proj|to_add_out)"
    r"|single_transformer_blocks\.\d+\.attn\.(to_q|to_k|to_v))$"
)
FLUX1_ATTN_MLP_REGEX = (
    r".*(transformer_blocks\.\d+\.(attn\.(to_q|to_k|to_v|to_out\.0|add_q_proj|add_k_proj|add_v_proj|to_add_out)"
    r"|(ff|ff_context)\.net\.(0\.proj|2))"
    r"|single_transformer_blocks\.\d+\.(attn\.(to_q|to_k|to_v)|proj_mlp|proj_out))$"
)


def flux1_target_modules_regex(target_preset: str) -> str:
    if str(target_preset or "").lower() == "attention_only":
        return FLUX1_ATTN_ONLY_REGEX
    return FLUX1_ATTN_MLP_REGEX


def build_flux1_lora_metadata(
    *,
    model_id: str,
    lora_cfg: dict[str, Any],
    steps_completed: int,
    final_loss: float,
) -> dict[str, str]:
    rank = int(lora_cfg.get("rank") or 16)
    alpha = int(lora_cfg.get("alpha") or rank)
    phrase = effective_trigger_phrase(lora_cfg)
    meta: dict[str, str] = {
        "format": "pt",
        "lora_adapter_metadata": json.dumps(
            {"transformer.lora_alpha": alpha, "transformer.r": rank},
            indent=2,
            sort_keys=True,
        ),
        "base_model": model_id,
        "ss_base_model_version": model_id,
        "modelspec.architecture": "flux1-dev",
        "ss_network_dim": str(rank),
        "ss_network_alpha": str(alpha),
        "ligma.preset": str(lora_cfg.get("preset") or "character"),
        "ligma.steps": str(steps_completed),
        "ligma.final_loss": f"{final_loss:.5f}",
    }
    if phrase:
        meta["trigger_word"] = phrase
        meta["modelspec.trigger_phrase"] = phrase
        meta["ss_trigger_word"] = phrase
    return meta


def _save_prefixed_lora_atomic(
    module: Any, prefix: str, out_path: Path, metadata: dict[str, str]
) -> Path:
    from peft.utils import get_peft_model_state_dict
    from safetensors.torch import save_file

    peft_sd = get_peft_model_state_dict(module)
    prefixed_sd = {
        f"{prefix}.{k}": v.detach().to(device="cpu").contiguous()
        for k, v in peft_sd.items()
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    try:
        save_file(prefixed_sd, str(tmp_path), metadata=metadata)
        os.replace(str(tmp_path), str(out_path))
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return out_path


def train_lora(
    *,
    project_root: Path,
    item: dict[str, Any],
    resolved_inputs: list[dict[str, Any]],
    system: dict[str, Any],
    is_cancelled: Callable[[], bool],
    on_progress: Callable[[int, int, str], None],
) -> Path:
    import torch
    import torch.nn.functional as F
    from diffusers import AutoencoderKL, FluxPipeline, FluxTransformer2DModel
    from peft import LoraConfig
    from PIL import Image, ImageOps

    model_id = str(item["model_id"])
    tuning = dict(item.get("tuning") or {})
    lora_cfg = dict(tuning.get("lora_train") or {})
    seed = int(tuning.get("seed") if tuning.get("seed") is not None else 42)
    out_path = project_root / str(item["output_path"])

    device = pick_device(torch, system)
    dtype = pick_dtype(torch, system, device)
    configure_torch_runtime(torch, system, device)

    rng = random.Random(seed)
    torch_gen = torch.Generator("cpu").manual_seed(seed)

    samples = collect_training_samples(project_root, item, resolved_inputs, lora_cfg, align=16)

    # Phase 1: Cache VAE latents on CPU.
    on_progress(0, 1, "Phase 1/3: Loading FLUX.1 VAE to cache dataset latents...")
    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", torch_dtype=dtype)
    vae.requires_grad_(False)
    vae.eval()
    if system.get("vae_tiling", True) and hasattr(vae, "enable_tiling"):
        vae.enable_tiling()
    if system.get("vae_slicing", True) and hasattr(vae, "enable_slicing"):
        vae.enable_slicing()
    vae.to(device)

    shift_factor = float(getattr(vae.config, "shift_factor", 0.1159) or 0.0)
    scaling_factor = float(getattr(vae.config, "scaling_factor", 0.3611) or 1.0)
    face_aware = bool(lora_cfg.get("face_aware_crop", False))
    random_flip = bool(lora_cfg.get("random_flip", False))

    cached: list[dict[str, Any]] = []
    try:
        with torch.inference_mode():
            for idx, spec in enumerate(samples):
                if is_cancelled():
                    raise CancelledError("cancelled during FLUX.1 VAE latent caching")
                on_progress(
                    idx + 1,
                    len(samples),
                    f"Phase 1/3: Caching FLUX.1 VAE latents ({idx + 1}/{len(samples)})...",
                )
                with Image.open(spec.path) as raw_im:
                    img = crop_and_resize_for_bucket(
                        raw_im, spec.width, spec.height, face_aware=face_aware
                    )
                variants = [img, ImageOps.mirror(img)] if random_flip else [img]
                for var_img in variants:
                    pv = _pil_to_normalized_tensor(torch, var_img).to(device=device, dtype=dtype)
                    lat = vae.encode(pv).latent_dist.sample(generator=torch_gen.manual_seed(seed + idx))
                    lat = (lat - shift_factor) * scaling_factor
                    b, c, lh, lw = lat.shape
                    packed = FluxPipeline._pack_latents(lat, b, c, lh, lw)
                    img_ids = FluxPipeline._prepare_latent_image_ids(b, lh // 2, lw // 2, "cpu", dtype)
                    cached.append(
                        {
                            "latents": packed.squeeze(0).to(device="cpu", dtype=dtype).contiguous(),
                            "img_ids": img_ids.to(device="cpu", dtype=dtype).contiguous(),
                            "caption": spec.caption,
                            "bucket": (spec.width, spec.height),
                        }
                    )
    finally:
        del vae
        cleanup_gpu()

    # Phase 2: Cache CLIP-L + T5-XXL prompt embeddings via FluxPipeline (without transformer/vae).
    unique_captions = list(dict.fromkeys([s.caption for s in samples] + [""]))
    on_progress(0, len(unique_captions), "Phase 2/3: Loading FLUX.1 text encoders (CLIP + T5)...")
    te_pipe = FluxPipeline.from_pretrained(
        model_id,
        transformer=None,
        vae=None,
        torch_dtype=dtype,
    )
    te_pipe.to(device)
    embed_cache: dict[str, tuple[Any, Any, Any]] = {}
    try:
        with torch.inference_mode():
            for idx, cap in enumerate(unique_captions):
                if is_cancelled():
                    raise CancelledError("cancelled during FLUX.1 text encoding")
                on_progress(
                    idx + 1,
                    len(unique_captions),
                    f"Phase 2/3: Caching FLUX.1 caption embeddings ({idx + 1}/{len(unique_captions)})...",
                )
                pe, ppe, tids = te_pipe.encode_prompt(
                    prompt=cap,
                    prompt_2=cap,
                    device=device,
                    max_sequence_length=256 if "schnell" in model_id.lower() else 512,
                )
                embed_cache[cap] = (
                    pe.squeeze(0).to(device="cpu", dtype=dtype).contiguous(),
                    ppe.squeeze(0).to(device="cpu", dtype=dtype).contiguous(),
                    tids.to(device="cpu", dtype=dtype).contiguous(),
                )
    finally:
        del te_pipe
        cleanup_gpu()

    buckets: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for entry in cached:
        buckets.setdefault(entry["bucket"], []).append(entry)
    bucket_keys = list(buckets.keys())

    # Phase 3: Load FluxTransformer2DModel + PEFT LoRA.
    total_steps = max(10, int(lora_cfg.get("steps") or 1000))
    on_progress(0, total_steps, f"Phase 3/3: Loading {model_id} transformer for LoRA training...")
    quant_mode = str(system.get("quantization") or "none").lower()
    tr_kwargs: dict[str, Any] = {"torch_dtype": dtype}
    loaded_qlora = False
    if quant_mode == "bnb_nf4" and is_cuda_device(device):
        try:
            from diffusers import BitsAndBytesConfig as DiffusersBnBConfig

            tr_kwargs["quantization_config"] = DiffusersBnBConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
            )
            tr_kwargs["device_map"] = {"": device}
            loaded_qlora = True
        except Exception as exc:
            sys.stderr.write(f"[ligma-lora] FLUX.1 QLoRA NF4 fallback to {dtype}: {exc}\n")

    transformer = FluxTransformer2DModel.from_pretrained(model_id, subfolder="transformer", **tr_kwargs)
    transformer.requires_grad_(False)
    if not loaded_qlora:
        transformer.to(device)
    if bool(lora_cfg.get("gradient_checkpointing", True)) and hasattr(
        transformer, "enable_gradient_checkpointing"
    ):
        transformer.enable_gradient_checkpointing()

    rank = max(4, min(128, int(lora_cfg.get("rank") or 16)))
    alpha = max(1, min(256, int(lora_cfg.get("alpha") or rank)))
    peft_cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        init_lora_weights="gaussian",
        target_modules=flux1_target_modules_regex(str(lora_cfg.get("target_preset") or "attention_and_mlp")),
    )
    transformer.add_adapter(peft_cfg)

    trainable_params = []
    for p in transformer.parameters():
        if p.requires_grad:
            p.data = p.data.to(dtype=torch.float32)
            trainable_params.append(p)
    if not trainable_params:
        raise RuntimeError("No trainable LoRA parameters were injected into FluxTransformer2DModel.")

    base_lr = float(lora_cfg.get("learning_rate") or 1e-4)
    warmup_steps = min(total_steps // 2, max(0, int(lora_cfg.get("warmup_steps") or 50)))
    lr_sched_mode = str(lora_cfg.get("lr_scheduler") or "cosine")
    batch_size = max(1, min(8, int(lora_cfg.get("batch_size") or 1)))
    grad_accum = max(1, min(16, int(lora_cfg.get("gradient_accumulation_steps") or 1)))
    caption_dropout = max(0.0, min(0.5, float(lora_cfg.get("caption_dropout") or 0.05)))
    max_grad_norm = max(0.0, float(lora_cfg.get("max_grad_norm") or 1.0))
    timestep_mode = str(lora_cfg.get("timestep_sampling") or "logit_normal")
    save_every = max(0, int(lora_cfg.get("save_every_steps") or 0))
    uses_guidance = bool(getattr(transformer.config, "guidance_embeds", False))

    optimizer = _build_optimizer(torch, trainable_params, lora_cfg, device)
    transformer.train()
    ema_loss = 0.0

    try:
        for step in range(1, total_steps + 1):
            if is_cancelled():
                raise CancelledError(f"cancelled at FLUX.1 LoRA step {step}/{total_steps}")
            cur_lr = base_lr * compute_lr_scale(step - 1, total_steps, warmup_steps, lr_sched_mode)
            for group in optimizer.param_groups:
                group["lr"] = cur_lr
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0

            for _ in range(grad_accum):
                pool = buckets[rng.choice(bucket_keys)]
                chosen = [rng.choice(pool) for _ in range(batch_size)]
                x0 = torch.stack([c["latents"] for c in chosen], dim=0).to(device=device, dtype=dtype)
                img_ids = chosen[0]["img_ids"].to(device=device, dtype=dtype)

                pe_list, ppe_list = [], []
                txt_ids = None
                for c in chosen:
                    cap = "" if (caption_dropout > 0.0 and rng.random() < caption_dropout) else c["caption"]
                    pe, ppe, tids = embed_cache[cap]
                    pe_list.append(pe)
                    ppe_list.append(ppe)
                    txt_ids = tids
                prompt_embeds = torch.stack(pe_list, dim=0).to(device=device, dtype=dtype)
                pooled = torch.stack(ppe_list, dim=0).to(device=device, dtype=dtype)
                txt_ids = txt_ids.to(device=device, dtype=dtype)

                noise = torch.randn(x0.shape, generator=torch_gen, dtype=torch.float32).to(
                    device=device, dtype=dtype
                )
                sigmas = sample_flow_sigmas(torch, batch_size, int(x0.shape[1]), timestep_mode, torch_gen).to(
                    device=device
                )
                sigma_bc = sigmas.view(batch_size, 1, 1).to(dtype)
                noisy = (1.0 - sigma_bc) * x0 + sigma_bc * noise
                target = (noise - x0).float()

                guidance_vec = (
                    torch.full((batch_size,), 3.5, device=device, dtype=dtype)
                    if uses_guidance
                    else None
                )
                pred = transformer(
                    hidden_states=noisy.to(dtype),
                    timestep=sigmas.to(dtype),
                    guidance=guidance_vec,
                    pooled_projections=pooled,
                    encoder_hidden_states=prompt_embeds,
                    txt_ids=txt_ids,
                    img_ids=img_ids,
                    return_dict=False,
                )[0]
                loss = F.mse_loss(pred.float(), target, reduction="mean") / float(grad_accum)
                loss.backward()
                step_loss += float(loss.detach().item())

            if max_grad_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
            optimizer.step()
            ema_loss = step_loss if step == 1 else (0.95 * ema_loss + 0.05 * step_loss)
            on_progress(
                step,
                total_steps,
                f"FLUX.1 LoRA step {step}/{total_steps} · loss {ema_loss:.4f} · lr {cur_lr:.2e}",
            )

            if save_every > 0 and step < total_steps and step % save_every == 0:
                ckpt_path = out_path.with_name(f"{out_path.stem}_step_{step}.safetensors")
                meta = build_flux1_lora_metadata(
                    model_id=model_id, lora_cfg=lora_cfg, steps_completed=step, final_loss=ema_loss
                )
                _save_prefixed_lora_atomic(transformer, "transformer", ckpt_path, meta)

        final_meta = build_flux1_lora_metadata(
            model_id=model_id, lora_cfg=lora_cfg, steps_completed=total_steps, final_loss=ema_loss
        )
        _save_prefixed_lora_atomic(transformer, "transformer", out_path, final_meta)
    finally:
        del optimizer, transformer, cached, embed_cache
        cleanup_gpu()

    return out_path
