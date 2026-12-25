"""SDXL LoRA training engine (`UNet2DConditionModel` + `AutoencoderKL` + dual CLIP).

Supports `stabilityai/stable-diffusion-xl-base-1.0` and SDXL fine-tunes with a memory-efficient
3-phase lifecycle (VAE cache -> Dual-CLIP cache -> PEFT UNet DDPM training -> atomic Diffusers
`.safetensors` with `unet.` prefix).
"""

from __future__ import annotations

import json
import os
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
from .dataset import (
    collect_training_samples,
    crop_and_resize_for_bucket,
    effective_trigger_phrase,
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
) -> dict[str, str]:
    rank = int(lora_cfg.get("rank") or 16)
    alpha = int(lora_cfg.get("alpha") or rank)
    phrase = effective_trigger_phrase(lora_cfg)
    meta: dict[str, str] = {
        "format": "pt",
        "lora_adapter_metadata": json.dumps(
            {"unet.lora_alpha": alpha, "unet.r": rank},
            indent=2,
            sort_keys=True,
        ),
        "base_model": model_id,
        "ss_base_model_version": model_id,
        "modelspec.architecture": "sdxl",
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


def _save_unet_lora_atomic(unet: Any, out_path: Path, metadata: dict[str, str]) -> Path:
    from peft.utils import get_peft_model_state_dict
    from safetensors.torch import save_file

    peft_sd = get_peft_model_state_dict(unet)
    prefixed_sd = {
        f"unet.{k}": v.detach().to(device="cpu").contiguous() for k, v in peft_sd.items()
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
    out_path = project_root / str(item["output_path"])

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
                    lat = vae.encode(pv).latent_dist.sample(generator=torch_gen.manual_seed(seed + idx))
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
    total_steps = max(10, int(lora_cfg.get("steps") or 1000))
    on_progress(0, total_steps, f"Phase 3/3: Loading {model_id} SDXL UNet for LoRA training...")
    noise_scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")
    unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", torch_dtype=dtype)
    unet.requires_grad_(False)
    unet.to(device)
    if bool(lora_cfg.get("gradient_checkpointing", True)) and hasattr(
        unet, "enable_gradient_checkpointing"
    ):
        unet.enable_gradient_checkpointing()

    rank = max(4, min(128, int(lora_cfg.get("rank") or 16)))
    alpha = max(1, min(256, int(lora_cfg.get("alpha") or rank)))
    peft_cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        init_lora_weights="gaussian",
        target_modules=sdxl_target_modules(str(lora_cfg.get("target_preset") or "attention_and_mlp")),
    )
    unet.add_adapter(peft_cfg)

    trainable_params = []
    for p in unet.parameters():
        if p.requires_grad:
            p.data = p.data.to(dtype=torch.float32)
            trainable_params.append(p)
    if not trainable_params:
        raise RuntimeError("No trainable LoRA parameters were injected into SDXL UNet.")

    base_lr = float(lora_cfg.get("learning_rate") or 1e-4)
    warmup_steps = min(total_steps // 2, max(0, int(lora_cfg.get("warmup_steps") or 50)))
    lr_sched_mode = str(lora_cfg.get("lr_scheduler") or "cosine")
    batch_size = max(1, min(8, int(lora_cfg.get("batch_size") or 1)))
    grad_accum = max(1, min(16, int(lora_cfg.get("gradient_accumulation_steps") or 1)))
    caption_dropout = max(0.0, min(0.5, float(lora_cfg.get("caption_dropout") or 0.05)))
    max_grad_norm = max(0.0, float(lora_cfg.get("max_grad_norm") or 1.0))
    save_every = max(0, int(lora_cfg.get("save_every_steps") or 0))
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
                loss.backward()
                step_loss += float(loss.detach().item())

            if max_grad_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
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
