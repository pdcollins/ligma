"""SDXL LoRA training engine (`UNet2DConditionModel` + `AutoencoderKL` + dual CLIP).

Supports `stabilityai/stable-diffusion-xl-base-1.0` and SDXL fine-tunes with a memory-efficient
3-phase lifecycle (VAE cache -> Dual-CLIP cache -> PEFT UNet DDPM training -> atomic Diffusers
`.safetensors` with `unet.` prefix).
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Callable

from ..common import (
    CancelledError,
    cleanup_gpu,
    configure_torch_runtime,
    pick_device,
    pick_dtype,
)
from .common import (
    build_prefixed_lora_metadata,
    collect_fp32_trainable_params,
    make_grad_scaler,
    ensure_safetensors_path,
    parse_training_hyperparams,
    save_prefixed_lora_atomic,
)
from .dataset import (
    collect_training_samples,
    crop_and_resize_for_bucket,
)
from .flux2_klein import (
    _build_optimizer,
    _pil_to_normalized_tensor,
    compute_lr_scale,
)

SDXL_ATTN_ONLY_MODULES = ["to_q", "to_k", "to_v", "to_out.0"]
SDXL_ATTN_MLP_MODULES = ["to_q", "to_k", "to_v", "to_out.0", "ff.net.0.proj", "ff.net.2"]


def sdxl_target_modules(target_preset: str) -> list[str]:
    if str(target_preset or "").lower() == "attention_only":
        return list(SDXL_ATTN_ONLY_MODULES)
    return list(SDXL_ATTN_MLP_MODULES)


def build_sdxl_lora_metadata(
    *,
    model_id: str,
    lora_cfg: dict[str, Any],
    steps_completed: int,
    final_loss: float,
    target_modules: Any = None,
) -> dict[str, str]:
    tm = (
        target_modules
        if target_modules is not None
        else sdxl_target_modules(str(lora_cfg.get("target_preset") or "attention_and_mlp"))
    )
    return build_prefixed_lora_metadata(
        prefix="unet",
        arch_tag="sdxl",
        model_id=model_id,
        lora_cfg=lora_cfg,
        steps_completed=steps_completed,
        final_loss=final_loss,
        target_modules=tm,
    )


def _save_unet_lora_atomic(unet: Any, out_path: Path, metadata: dict[str, str]) -> Path:
    return save_prefixed_lora_atomic(unet, "unet", out_path, metadata)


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
    from diffusers import (
        AutoencoderKL,
        DDPMScheduler,
        StableDiffusionXLPipeline,
        UNet2DConditionModel,
    )
    from peft import LoraConfig
    from PIL import Image, ImageOps

    model_id = str(item["model_id"])
    tuning = dict(item.get("tuning") or {})
    lora_cfg = dict(tuning.get("lora_train") or {})
    seed = int(tuning.get("seed") if tuning.get("seed") is not None else 42)
    out_path = ensure_safetensors_path(project_root / str(item["output_path"]))

    device = pick_device(torch, system)
    dtype = pick_dtype(torch, system, device)
    configure_torch_runtime(torch, system, device)

    rng = random.Random(seed)
    torch_gen = torch.Generator("cpu").manual_seed(seed)

    samples = collect_training_samples(project_root, item, resolved_inputs, lora_cfg, align=64)

    # Phase 1: Cache SDXL VAE latents (FP32 avoids SDXL FP16 NaN overflow cleanly).
    on_progress(0, 1, "Phase 1/3: Loading SDXL VAE to cache dataset latents...")
    vae_dtype = torch.float32 if dtype == torch.float16 else dtype
    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", torch_dtype=vae_dtype)
    vae.requires_grad_(False)
    vae.eval()
    if system.get("vae_tiling", True) and hasattr(vae, "enable_tiling"):
        vae.enable_tiling()
    vae.to(device)
    scale = float(getattr(vae.config, "scaling_factor", 0.13025) or 0.13025)
    face_aware = bool(lora_cfg.get("face_aware_crop", False))
    random_flip = bool(lora_cfg.get("random_flip", False))

    cached: list[dict[str, Any]] = []
    try:
        with torch.inference_mode():
            for idx, spec in enumerate(samples):
                if is_cancelled():
                    raise CancelledError("cancelled during SDXL VAE latent caching")
                on_progress(
                    idx + 1,
                    len(samples),
                    f"Phase 1/3: Caching SDXL VAE latents ({idx + 1}/{len(samples)})...",
                )
                with Image.open(spec.path) as raw_im:
                    img = crop_and_resize_for_bucket(
                        raw_im, spec.width, spec.height, face_aware=face_aware
                    )
                variants = [img, ImageOps.mirror(img)] if random_flip else [img]
                for var_img in variants:
                    pv = _pil_to_normalized_tensor(torch, var_img).to(device=device, dtype=vae_dtype)
                    lat = vae.encode(pv).latent_dist.mode()
                    lat = (lat * scale).squeeze(0).to(device="cpu", dtype=dtype).contiguous()
                    time_ids = torch.tensor(
                        [spec.height, spec.width, 0, 0, spec.height, spec.width],
                        dtype=dtype,
                    )
                    cached.append(
                        {
                            "latents": lat,
                            "time_ids": time_ids,
                            "caption": spec.caption,
                            "bucket": (spec.width, spec.height),
                        }
                    )
    finally:
        del vae
        cleanup_gpu()

    # Phase 2: Cache SDXL dual-CLIP caption embeddings.
    unique_captions = list(dict.fromkeys([s.caption for s in samples] + [""]))
    on_progress(0, len(unique_captions), "Phase 2/3: Loading SDXL dual-CLIP text encoders...")
    te_pipe = StableDiffusionXLPipeline.from_pretrained(
        model_id, unet=None, vae=None, torch_dtype=dtype
    )
    te_pipe.to(device)
    embed_cache: dict[str, tuple[Any, Any]] = {}
    try:
        with torch.inference_mode():
            for idx, cap in enumerate(unique_captions):
                if is_cancelled():
                    raise CancelledError("cancelled during SDXL caption encoding")
                on_progress(
                    idx + 1,
                    len(unique_captions),
                    f"Phase 2/3: Caching SDXL caption embeddings ({idx + 1}/{len(unique_captions)})...",
                )
                pe, _, pooled, _ = te_pipe.encode_prompt(
                    prompt=cap,
                    prompt_2=cap,
                    device=device,
                    num_images_per_prompt=1,
                    do_classifier_free_guidance=False,
                )
                embed_cache[cap] = (
                    pe.squeeze(0).to(device="cpu", dtype=dtype).contiguous(),
                    pooled.squeeze(0).to(device="cpu", dtype=dtype).contiguous(),
                )
    finally:
        del te_pipe
        cleanup_gpu()

    buckets: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for entry in cached:
        buckets.setdefault(entry["bucket"], []).append(entry)
    bucket_keys = list(buckets.keys())

    # Phase 3: Load UNet2DConditionModel + PEFT LoRA.
    hp = parse_training_hyperparams(lora_cfg)
    total_steps = hp["total_steps"]
    on_progress(0, total_steps, f"Phase 3/3: Loading {model_id} SDXL UNet for LoRA training...")
    noise_scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")
    unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", torch_dtype=dtype)
    unet.requires_grad_(False)
    unet.to(device)
    if bool(lora_cfg.get("gradient_checkpointing", True)) and hasattr(
        unet, "enable_gradient_checkpointing"
    ):
        unet.enable_gradient_checkpointing()

    rank = hp["rank"]
    alpha = hp["alpha"]
    peft_cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        init_lora_weights="gaussian",
        target_modules=sdxl_target_modules(hp["target_preset"]),
    )
    unet.add_adapter(peft_cfg)

    trainable_params = collect_fp32_trainable_params(torch, unet, "SDXL UNet")
    scaler = make_grad_scaler(torch, device, dtype)

    base_lr = hp["base_lr"]
    warmup_steps = hp["warmup_steps"]
    lr_sched_mode = hp["lr_sched_mode"]
    batch_size = hp["batch_size"]
    grad_accum = hp["grad_accum"]
    caption_dropout = hp["caption_dropout"]
    max_grad_norm = hp["max_grad_norm"]
    save_every = hp["save_every"]
    pred_type = str(getattr(noise_scheduler.config, "prediction_type", "epsilon") or "epsilon")
    num_train_ts = int(noise_scheduler.config.num_train_timesteps)

    optimizer = _build_optimizer(torch, trainable_params, lora_cfg, device)
    unet.train()
    ema_loss = 0.0

    try:
        for step in range(1, total_steps + 1):
            if is_cancelled():
                raise CancelledError(f"cancelled at SDXL LoRA step {step}/{total_steps}")
            cur_lr = base_lr * compute_lr_scale(step - 1, total_steps, warmup_steps, lr_sched_mode)
            for group in optimizer.param_groups:
                group["lr"] = cur_lr
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0

            for _ in range(grad_accum):
                if is_cancelled():
                    raise CancelledError(f"cancelled during SDXL grad accum at step {step}")
                pool = buckets[rng.choice(bucket_keys)]
                chosen = [rng.choice(pool) for _ in range(batch_size)]
                latents = torch.stack([c["latents"] for c in chosen], dim=0).to(
                    device=device, dtype=dtype
                )
                time_ids = torch.stack([c["time_ids"] for c in chosen], dim=0).to(
                    device=device, dtype=dtype
                )
                pe_list, pooled_list = [], []
                for c in chosen:
                    cap = "" if (caption_dropout > 0.0 and rng.random() < caption_dropout) else c["caption"]
                    pe, pooled = embed_cache[cap]
                    pe_list.append(pe)
                    pooled_list.append(pooled)
                prompt_embeds = torch.stack(pe_list, dim=0).to(device=device, dtype=dtype)
                pooled_embeds = torch.stack(pooled_list, dim=0).to(device=device, dtype=dtype)

                noise = torch.randn(latents.shape, generator=torch_gen, dtype=torch.float32).to(
                    device=device, dtype=dtype
                )
                timesteps = torch.randint(0, num_train_ts, (batch_size,), generator=torch_gen).to(
                    device=device, dtype=torch.long
                )
                noisy = noise_scheduler.add_noise(latents, noise, timesteps)
                if pred_type == "v_prediction":
                    target = noise_scheduler.get_velocity(latents, noise, timesteps).float()
                else:
                    target = noise.float()

                pred = unet(
                    noisy.to(dtype),
                    timesteps,
                    encoder_hidden_states=prompt_embeds,
                    added_cond_kwargs={"text_embeds": pooled_embeds, "time_ids": time_ids},
                    return_dict=False,
                )[0]
                loss = F.mse_loss(pred.float(), target, reduction="mean") / float(grad_accum)
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                step_loss += float(loss.detach().item())

            if scaler is not None and scaler.is_enabled():
                scaler.unscale_(optimizer)
            if max_grad_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
            if scaler is not None and scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            ema_loss = step_loss if step == 1 else (0.95 * ema_loss + 0.05 * step_loss)
            on_progress(
                step,
                total_steps,
                f"SDXL LoRA step {step}/{total_steps} · loss {ema_loss:.4f} · lr {cur_lr:.2e}",
            )

            if save_every > 0 and step < total_steps and step % save_every == 0:
                ckpt_path = out_path.with_name(f"{out_path.stem}_step_{step}.safetensors")
                meta = build_sdxl_lora_metadata(
                    model_id=model_id, lora_cfg=lora_cfg, steps_completed=step, final_loss=ema_loss
                )
                _save_unet_lora_atomic(unet, ckpt_path, meta)

        final_meta = build_sdxl_lora_metadata(
            model_id=model_id, lora_cfg=lora_cfg, steps_completed=total_steps, final_loss=ema_loss
        )
        _save_unet_lora_atomic(unet, out_path, final_meta)
    finally:
        del optimizer, unet, cached, embed_cache
        cleanup_gpu()

    return out_path
