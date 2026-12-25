"""Z-Image & Qwen-Image DiT flow-matching LoRA training engines (`ZImageTransformer2DModel` & `QwenImageTransformer2DModel`).

Follows ligma's 3-phase VRAM-friendly lifecycle (VAE latent cache -> Text Encoder cache ->
PEFT DiT rectified flow-matching training -> atomic Diffusers `.safetensors` export).
"""

from __future__ import annotations

import json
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
from .flux1 import _save_prefixed_lora_atomic
from .flux2_klein import (
    _build_optimizer,
    _pil_to_normalized_tensor,
    compute_lr_scale,
    sample_flow_sigmas,
)

DIT_ATTN_ONLY_MODULES = ["to_q", "to_k", "to_v", "to_out.0", "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out"]
DIT_ATTN_MLP_MODULES = DIT_ATTN_ONLY_MODULES + ["w1", "w2", "w3", "ff.net.0.proj", "ff.net.2", "img_mlp.net.0.proj", "img_mlp.net.2"]


def dit_target_modules(target_preset: str) -> list[str]:
    if str(target_preset or "").lower() == "attention_only":
        return list(DIT_ATTN_ONLY_MODULES)
    return list(DIT_ATTN_MLP_MODULES)


def _build_dit_metadata(
    *,
    arch_tag: str,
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
        "modelspec.architecture": arch_tag,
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


def _filter_existing_targets(module: Any, candidates: list[str]) -> list[str]:
    """Keeps only Linear leaf suffixes present in `module` so PEFT never errors across diffusers revisions."""
    import torch.nn as nn

    found_suffixes: set[str] = set()
    for name, mod in module.named_modules():
        if isinstance(mod, nn.Linear):
            for cand in candidates:
                if name == cand or name.endswith(f".{cand}"):
                    found_suffixes.add(cand)
    return sorted(found_suffixes) or ["to_q", "to_k", "to_v"]


def train_z_image_lora(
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
    from diffusers import AutoencoderKL, ZImagePipeline, ZImageTransformer2DModel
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

    # Phase 1: Cache VAE latents.
    on_progress(0, 1, "Phase 1/3: Loading Z-Image VAE to cache dataset latents...")
    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", torch_dtype=dtype)
    vae.requires_grad_(False)
    vae.eval()
    vae.to(device)
    shift = float(getattr(vae.config, "shift_factor", 0.0) or 0.0)
    scale = float(getattr(vae.config, "scaling_factor", 1.0) or 1.0)
    face_aware = bool(lora_cfg.get("face_aware_crop", False))
    random_flip = bool(lora_cfg.get("random_flip", False))

    cached: list[dict[str, Any]] = []
    try:
        with torch.inference_mode():
            for idx, spec in enumerate(samples):
                if is_cancelled():
                    raise CancelledError("cancelled during Z-Image VAE caching")
                on_progress(idx + 1, len(samples), f"Phase 1/3: Caching Z-Image VAE latents ({idx + 1}/{len(samples)})...")
                with Image.open(spec.path) as raw_im:
                    img = crop_and_resize_for_bucket(raw_im, spec.width, spec.height, face_aware=face_aware)
                for var_img in ([img, ImageOps.mirror(img)] if random_flip else [img]):
                    pv = _pil_to_normalized_tensor(torch, var_img).to(device=device, dtype=dtype)
                    lat = (vae.encode(pv).latent_dist.mode() - shift) * scale
                    cached.append(
                        {
                            "latents": lat.squeeze(0).to(device="cpu", dtype=dtype).contiguous(),
                            "caption": spec.caption,
                            "bucket": (spec.width, spec.height),
                        }
                    )
    finally:
        del vae
        cleanup_gpu()

    # Phase 2: Cache Z-Image Qwen3 text embeddings.
    unique_captions = list(dict.fromkeys([s.caption for s in samples] + [""]))
    on_progress(0, len(unique_captions), "Phase 2/3: Loading Z-Image text encoder...")
    te_pipe = ZImagePipeline.from_pretrained(model_id, transformer=None, vae=None, torch_dtype=dtype)
    te_pipe.to(device)
    embed_cache: dict[str, Any] = {}
    try:
        with torch.inference_mode():
            for idx, cap in enumerate(unique_captions):
                if is_cancelled():
                    raise CancelledError("cancelled during Z-Image text encoding")
                on_progress(idx + 1, len(unique_captions), f"Phase 2/3: Caching Z-Image captions ({idx + 1}/{len(unique_captions)})...")
                encoded = te_pipe.encode_prompt(prompt=cap, device=device, do_classifier_free_guidance=False)
                pe = encoded[0] if isinstance(encoded, tuple) else encoded
                if isinstance(pe, list):
                    pe = pe[0]
                embed_cache[cap] = pe.to(device="cpu", dtype=dtype).contiguous()
    finally:
        del te_pipe
        cleanup_gpu()

    buckets: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for entry in cached:
        buckets.setdefault(entry["bucket"], []).append(entry)
    bucket_keys = list(buckets.keys())

    # Phase 3: Train ZImageTransformer2DModel PEFT LoRA.
    total_steps = max(10, int(lora_cfg.get("steps") or 1000))
    on_progress(0, total_steps, f"Phase 3/3: Loading {model_id} Z-Image transformer...")
    quant_mode = str(system.get("quantization") or "none").lower()
    tr_kwargs: dict[str, Any] = {"torch_dtype": dtype}
    loaded_qlora = False
    if quant_mode == "bnb_nf4" and is_cuda_device(device):
        try:
            from diffusers import BitsAndBytesConfig as DiffusersBnBConfig

            tr_kwargs["quantization_config"] = DiffusersBnBConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype
            )
            tr_kwargs["device_map"] = {"": device}
            loaded_qlora = True
        except Exception as exc:
            sys.stderr.write(f"[ligma-lora] Z-Image QLoRA fallback: {exc}\n")

    transformer = ZImageTransformer2DModel.from_pretrained(model_id, subfolder="transformer", **tr_kwargs)
    transformer.requires_grad_(False)
    if not loaded_qlora:
        transformer.to(device)
    if bool(lora_cfg.get("gradient_checkpointing", True)) and hasattr(transformer, "enable_gradient_checkpointing"):
        transformer.enable_gradient_checkpointing()

    rank = max(4, min(128, int(lora_cfg.get("rank") or 16)))
    alpha = max(1, min(256, int(lora_cfg.get("alpha") or rank)))
    targets = _filter_existing_targets(
        transformer, dit_target_modules(str(lora_cfg.get("target_preset") or "attention_and_mlp"))
    )
    transformer.add_adapter(LoraConfig(r=rank, lora_alpha=alpha, init_lora_weights="gaussian", target_modules=targets))

    trainable_params = []
    for p in transformer.parameters():
        if p.requires_grad:
            p.data = p.data.to(dtype=torch.float32)
            trainable_params.append(p)
    if not trainable_params:
        raise RuntimeError("No trainable LoRA parameters were injected into ZImageTransformer2DModel.")

    base_lr = float(lora_cfg.get("learning_rate") or 1e-4)
    warmup_steps = min(total_steps // 2, max(0, int(lora_cfg.get("warmup_steps") or 50)))
    lr_sched_mode = str(lora_cfg.get("lr_scheduler") or "cosine")
    grad_accum = max(1, min(16, int(lora_cfg.get("gradient_accumulation_steps") or 1)))
    caption_dropout = max(0.0, min(0.5, float(lora_cfg.get("caption_dropout") or 0.05)))
    max_grad_norm = max(0.0, float(lora_cfg.get("max_grad_norm") or 1.0))
    timestep_mode = str(lora_cfg.get("timestep_sampling") or "logit_normal")
    save_every = max(0, int(lora_cfg.get("save_every_steps") or 0))

    optimizer = _build_optimizer(torch, trainable_params, lora_cfg, device)
    transformer.train()
    ema_loss = 0.0

    try:
        for step in range(1, total_steps + 1):
            if is_cancelled():
                raise CancelledError(f"cancelled at Z-Image LoRA step {step}/{total_steps}")
            cur_lr = base_lr * compute_lr_scale(step - 1, total_steps, warmup_steps, lr_sched_mode)
            for group in optimizer.param_groups:
                group["lr"] = cur_lr
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0

            for _ in range(grad_accum):
                chosen = rng.choice(buckets[rng.choice(bucket_keys)])
                x0 = chosen["latents"].unsqueeze(0).to(device=device, dtype=dtype)
                cap = "" if (caption_dropout > 0.0 and rng.random() < caption_dropout) else chosen["caption"]
                cap_feat = embed_cache[cap].to(device=device, dtype=dtype)
                noise = torch.randn(x0.shape, generator=torch_gen, dtype=torch.float32).to(device=device, dtype=dtype)
                sigmas = sample_flow_sigmas(torch, 1, int(x0.shape[-1] * x0.shape[-2]), timestep_mode, torch_gen).to(
                    device=device
                )
                sigma_bc = sigmas.view(1, 1, 1, 1).to(dtype)
                noisy = (1.0 - sigma_bc) * x0 + sigma_bc * noise
                target = (noise - x0).float()

                # Z-Image expects list of `(C, 1, H, W)` latent tensors and list of caption tensors.
                pred_out = transformer(
                    [noisy.squeeze(0).unsqueeze(1)],
                    (1.0 - sigmas).to(dtype),
                    [cap_feat],
                    return_dict=False,
                )[0]
                pred = pred_out[0].squeeze(1).unsqueeze(0) if isinstance(pred_out, list) else pred_out
                loss = F.mse_loss((-pred).float(), target, reduction="mean") / float(grad_accum)
                loss.backward()
                step_loss += float(loss.detach().item())

            if max_grad_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
            optimizer.step()
            ema_loss = step_loss if step == 1 else (0.95 * ema_loss + 0.05 * step_loss)
            on_progress(step, total_steps, f"Z-Image LoRA step {step}/{total_steps} · loss {ema_loss:.4f} · lr {cur_lr:.2e}")

            if save_every > 0 and step < total_steps and step % save_every == 0:
                ckpt_path = out_path.with_name(f"{out_path.stem}_step_{step}.safetensors")
                meta = _build_dit_metadata(
                    arch_tag="z-image", model_id=model_id, lora_cfg=lora_cfg, steps_completed=step, final_loss=ema_loss
                )
                _save_prefixed_lora_atomic(transformer, "transformer", ckpt_path, meta)

        final_meta = _build_dit_metadata(
            arch_tag="z-image", model_id=model_id, lora_cfg=lora_cfg, steps_completed=total_steps, final_loss=ema_loss
        )
        _save_prefixed_lora_atomic(transformer, "transformer", out_path, final_meta)
    finally:
        del optimizer, transformer, cached, embed_cache
        cleanup_gpu()

    return out_path


def train_qwen_image_lora(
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
    from diffusers import AutoencoderKLQwenImage, QwenImagePipeline, QwenImageTransformer2DModel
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

    # Phase 1: Cache AutoencoderKLQwenImage 5D latents.
    on_progress(0, 1, "Phase 1/3: Loading Qwen-Image VAE to cache dataset latents...")
    vae = AutoencoderKLQwenImage.from_pretrained(model_id, subfolder="vae", torch_dtype=dtype)
    vae.requires_grad_(False)
    vae.eval()
    vae.to(device)
    lat_mean = torch.tensor(vae.config.latents_mean, device=device, dtype=dtype).view(1, -1, 1, 1, 1)
    lat_std = torch.tensor(vae.config.latents_std, device=device, dtype=dtype).view(1, -1, 1, 1, 1)
    face_aware = bool(lora_cfg.get("face_aware_crop", False))
    random_flip = bool(lora_cfg.get("random_flip", False))

    cached: list[dict[str, Any]] = []
    try:
        with torch.inference_mode():
            for idx, spec in enumerate(samples):
                if is_cancelled():
                    raise CancelledError("cancelled during Qwen-Image VAE caching")
                on_progress(idx + 1, len(samples), f"Phase 1/3: Caching Qwen-Image VAE latents ({idx + 1}/{len(samples)})...")
                with Image.open(spec.path) as raw_im:
                    img = crop_and_resize_for_bucket(raw_im, spec.width, spec.height, face_aware=face_aware)
                for var_img in ([img, ImageOps.mirror(img)] if random_flip else [img]):
                    pv = _pil_to_normalized_tensor(torch, var_img).unsqueeze(2).to(device=device, dtype=dtype)
                    lat = (vae.encode(pv).latent_dist.mode() - lat_mean) / lat_std
                    lat_4d = lat.squeeze(2)
                    b, c, lh, lw = lat_4d.shape
                    packed = QwenImagePipeline._pack_latents(lat_4d, b, c, lh, lw)
                    cached.append(
                        {
                            "latents": packed.squeeze(0).to(device="cpu", dtype=dtype).contiguous(),
                            "img_shape": (1, lh // 2, lw // 2),
                            "caption": spec.caption,
                            "bucket": (spec.width, spec.height),
                        }
                    )
    finally:
        del vae, lat_mean, lat_std
        cleanup_gpu()

    # Phase 2: Cache Qwen2.5-VL text embeddings.
    unique_captions = list(dict.fromkeys([s.caption for s in samples] + [""]))
    on_progress(0, len(unique_captions), "Phase 2/3: Loading Qwen-Image text encoder...")
    te_pipe = QwenImagePipeline.from_pretrained(model_id, transformer=None, vae=None, torch_dtype=dtype)
    te_pipe.to(device)
    embed_cache: dict[str, tuple[Any, Any]] = {}
    try:
        with torch.inference_mode():
            for idx, cap in enumerate(unique_captions):
                if is_cancelled():
                    raise CancelledError("cancelled during Qwen-Image text encoding")
                on_progress(idx + 1, len(unique_captions), f"Phase 2/3: Caching Qwen-Image captions ({idx + 1}/{len(unique_captions)})...")
                pe, pm = te_pipe.encode_prompt(prompt=cap, device=device)
                embed_cache[cap] = (
                    pe.squeeze(0).to(device="cpu", dtype=dtype).contiguous(),
                    pm.squeeze(0).to(device="cpu").contiguous(),
                )
    finally:
        del te_pipe
        cleanup_gpu()

    buckets: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for entry in cached:
        buckets.setdefault(entry["bucket"], []).append(entry)
    bucket_keys = list(buckets.keys())

    # Phase 3: Train QwenImageTransformer2DModel PEFT LoRA.
    total_steps = max(10, int(lora_cfg.get("steps") or 1000))
    on_progress(0, total_steps, f"Phase 3/3: Loading {model_id} Qwen-Image transformer...")
    quant_mode = str(system.get("quantization") or "none").lower()
    tr_kwargs: dict[str, Any] = {"torch_dtype": dtype}
    loaded_qlora = False
    if quant_mode == "bnb_nf4" and is_cuda_device(device):
        try:
            from diffusers import BitsAndBytesConfig as DiffusersBnBConfig

            tr_kwargs["quantization_config"] = DiffusersBnBConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype
            )
            tr_kwargs["device_map"] = {"": device}
            loaded_qlora = True
        except Exception as exc:
            sys.stderr.write(f"[ligma-lora] Qwen-Image QLoRA fallback: {exc}\n")

    transformer = QwenImageTransformer2DModel.from_pretrained(model_id, subfolder="transformer", **tr_kwargs)
    transformer.requires_grad_(False)
    if not loaded_qlora:
        transformer.to(device)
    if bool(lora_cfg.get("gradient_checkpointing", True)) and hasattr(transformer, "enable_gradient_checkpointing"):
        transformer.enable_gradient_checkpointing()

    rank = max(4, min(128, int(lora_cfg.get("rank") or 16)))
    alpha = max(1, min(256, int(lora_cfg.get("alpha") or rank)))
    targets = _filter_existing_targets(
        transformer, dit_target_modules(str(lora_cfg.get("target_preset") or "attention_and_mlp"))
    )
    transformer.add_adapter(LoraConfig(r=rank, lora_alpha=alpha, init_lora_weights="gaussian", target_modules=targets))

    trainable_params = []
    for p in transformer.parameters():
        if p.requires_grad:
            p.data = p.data.to(dtype=torch.float32)
            trainable_params.append(p)
    if not trainable_params:
        raise RuntimeError("No trainable LoRA parameters were injected into QwenImageTransformer2DModel.")

    base_lr = float(lora_cfg.get("learning_rate") or 1e-4)
    warmup_steps = min(total_steps // 2, max(0, int(lora_cfg.get("warmup_steps") or 50)))
    lr_sched_mode = str(lora_cfg.get("lr_scheduler") or "cosine")
    grad_accum = max(1, min(16, int(lora_cfg.get("gradient_accumulation_steps") or 1)))
    caption_dropout = max(0.0, min(0.5, float(lora_cfg.get("caption_dropout") or 0.05)))
    max_grad_norm = max(0.0, float(lora_cfg.get("max_grad_norm") or 1.0))
    timestep_mode = str(lora_cfg.get("timestep_sampling") or "logit_normal")
    save_every = max(0, int(lora_cfg.get("save_every_steps") or 0))

    optimizer = _build_optimizer(torch, trainable_params, lora_cfg, device)
    transformer.train()
    ema_loss = 0.0

    try:
        for step in range(1, total_steps + 1):
            if is_cancelled():
                raise CancelledError(f"cancelled at Qwen-Image LoRA step {step}/{total_steps}")
            cur_lr = base_lr * compute_lr_scale(step - 1, total_steps, warmup_steps, lr_sched_mode)
            for group in optimizer.param_groups:
                group["lr"] = cur_lr
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0

            for _ in range(grad_accum):
                chosen = rng.choice(buckets[rng.choice(bucket_keys)])
                x0 = chosen["latents"].unsqueeze(0).to(device=device, dtype=dtype)
                cap = "" if (caption_dropout > 0.0 and rng.random() < caption_dropout) else chosen["caption"]
                pe, pm = embed_cache[cap]
                prompt_embeds = pe.unsqueeze(0).to(device=device, dtype=dtype)
                prompt_mask = pm.unsqueeze(0).to(device=device)
                txt_lens = [int(prompt_mask.sum().item())]

                noise = torch.randn(x0.shape, generator=torch_gen, dtype=torch.float32).to(device=device, dtype=dtype)
                sigmas = sample_flow_sigmas(torch, 1, int(x0.shape[1]), timestep_mode, torch_gen).to(device=device)
                sigma_bc = sigmas.view(1, 1, 1).to(dtype)
                noisy = (1.0 - sigma_bc) * x0 + sigma_bc * noise
                target = (noise - x0).float()

                pred = transformer(
                    hidden_states=noisy.to(dtype),
                    timestep=sigmas.to(dtype),
                    encoder_hidden_states=prompt_embeds,
                    encoder_hidden_states_mask=prompt_mask,
                    img_shapes=[[chosen["img_shape"]]],
                    txt_seq_lens=txt_lens,
                    return_dict=False,
                )[0]
                loss = F.mse_loss(pred.float(), target, reduction="mean") / float(grad_accum)
                loss.backward()
                step_loss += float(loss.detach().item())

            if max_grad_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
            optimizer.step()
            ema_loss = step_loss if step == 1 else (0.95 * ema_loss + 0.05 * step_loss)
            on_progress(step, total_steps, f"Qwen-Image LoRA step {step}/{total_steps} · loss {ema_loss:.4f} · lr {cur_lr:.2e}")

            if save_every > 0 and step < total_steps and step % save_every == 0:
                ckpt_path = out_path.with_name(f"{out_path.stem}_step_{step}.safetensors")
                meta = _build_dit_metadata(
                    arch_tag="qwen-image", model_id=model_id, lora_cfg=lora_cfg, steps_completed=step, final_loss=ema_loss
                )
                _save_prefixed_lora_atomic(transformer, "transformer", ckpt_path, meta)

        final_meta = _build_dit_metadata(
            arch_tag="qwen-image", model_id=model_id, lora_cfg=lora_cfg, steps_completed=total_steps, final_loss=ema_loss
        )
        _save_prefixed_lora_atomic(transformer, "transformer", out_path, final_meta)
    finally:
        del optimizer, transformer, cached, embed_cache
        cleanup_gpu()

    return out_path
