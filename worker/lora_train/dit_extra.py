"""Z-Image & Qwen-Image DiT flow-matching LoRA training engines (`ZImageTransformer2DModel` & `QwenImageTransformer2DModel`).

Follows ligma's 3-phase VRAM-friendly lifecycle (VAE latent cache -> Text Encoder cache ->
PEFT DiT rectified flow-matching training -> atomic Diffusers `.safetensors` export).
"""

from __future__ import annotations

import inspect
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
from .common import (
    build_prefixed_lora_metadata,
    build_qlora_load_kwargs,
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
    sample_flow_sigmas,
)

DIT_ATTN_ONLY_MODULES = ["to_q", "to_k", "to_v", "to_out.0", "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out"]
DIT_ATTN_MLP_MODULES = DIT_ATTN_ONLY_MODULES + [
    "w1",
    "w2",
    "w3",
    "ff.net.0.proj",
    "ff.net.2",
    "img_mlp.net.0.proj",
    "img_mlp.net.2",
    "txt_mlp.net.0.proj",
    "txt_mlp.net.2",
]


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
    target_modules: Any = None,
) -> dict[str, str]:
    tm = (
        target_modules
        if target_modules is not None
        else dit_target_modules(str(lora_cfg.get("target_preset") or "attention_and_mlp"))
    )
    return build_prefixed_lora_metadata(
        prefix="transformer",
        arch_tag=arch_tag,
        model_id=model_id,
        lora_cfg=lora_cfg,
        steps_completed=steps_completed,
        final_loss=final_loss,
        target_modules=tm,
    )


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
    out_path = ensure_safetensors_path(project_root / str(item["output_path"]))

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
    if system.get("vae_tiling", True) and hasattr(vae, "enable_tiling"):
        vae.enable_tiling()
    if system.get("vae_slicing", True) and hasattr(vae, "enable_slicing"):
        vae.enable_slicing()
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
    hp = parse_training_hyperparams(lora_cfg)
    total_steps = hp["total_steps"]
    on_progress(0, total_steps, f"Phase 3/3: Loading {model_id} Z-Image transformer...")
    tr_kwargs, loaded_qlora = build_qlora_load_kwargs(system, device, dtype, "Z-Image")

    transformer = ZImageTransformer2DModel.from_pretrained(model_id, subfolder="transformer", **tr_kwargs)
    transformer.requires_grad_(False)
    if not loaded_qlora:
        transformer.to(device)
    if bool(lora_cfg.get("gradient_checkpointing", True)) and hasattr(transformer, "enable_gradient_checkpointing"):
        transformer.enable_gradient_checkpointing()

    rank = hp["rank"]
    alpha = hp["alpha"]
    targets = _filter_existing_targets(transformer, dit_target_modules(hp["target_preset"]))
    transformer.add_adapter(LoraConfig(r=rank, lora_alpha=alpha, init_lora_weights="gaussian", target_modules=targets))

    trainable_params = collect_fp32_trainable_params(torch, transformer, "ZImageTransformer2DModel")
    scaler = make_grad_scaler(torch, device, dtype)

    base_lr = hp["base_lr"]
    warmup_steps = hp["warmup_steps"]
    lr_sched_mode = hp["lr_sched_mode"]
    batch_size = hp["batch_size"]
    grad_accum = hp["grad_accum"]
    caption_dropout = hp["caption_dropout"]
    max_grad_norm = hp["max_grad_norm"]
    timestep_mode = hp["timestep_mode"]
    save_every = hp["save_every"]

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
                if is_cancelled():
                    raise CancelledError(f"cancelled during Z-Image grad accum at step {step}")
                pool = buckets[rng.choice(bucket_keys)]
                chosen = [rng.choice(pool) for _ in range(batch_size)]
                x0 = torch.stack([c["latents"] for c in chosen], dim=0).to(device=device, dtype=dtype)
                cap_feats = [
                    embed_cache["" if (caption_dropout > 0.0 and rng.random() < caption_dropout) else c["caption"]].to(
                        device=device, dtype=dtype
                    )
                    for c in chosen
                ]
                noise = torch.randn(x0.shape, generator=torch_gen, dtype=torch.float32).to(device=device, dtype=dtype)
                # Z-Image uses patch_size=2, so token sequence length is (H // 2) * (W // 2).
                patch_seq_len = max(1, (int(x0.shape[-2]) // 2) * (int(x0.shape[-1]) // 2))
                sigmas = sample_flow_sigmas(torch, batch_size, patch_seq_len, timestep_mode, torch_gen).to(
                    device=device
                )
                sigma_bc = sigmas.view(batch_size, 1, 1, 1).to(dtype)
                noisy = (1.0 - sigma_bc) * x0 + sigma_bc * noise
                target = (noise - x0).float()

                # Z-Image expects list of `(C, 1, H, W)` latent tensors and list of caption tensors.
                pred_out = transformer(
                    [noisy[i].unsqueeze(1) for i in range(batch_size)],
                    (1.0 - sigmas).to(dtype),
                    cap_feats,
                    return_dict=False,
                )[0]
                if isinstance(pred_out, list):
                    pred = torch.stack([p.squeeze(1) for p in pred_out], dim=0)
                else:
                    pred = pred_out
                loss = F.mse_loss((-pred).float(), target, reduction="mean") / float(grad_accum)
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
            on_progress(step, total_steps, f"Z-Image LoRA step {step}/{total_steps} · loss {ema_loss:.4f} · lr {cur_lr:.2e}")

            if save_every > 0 and step < total_steps and step % save_every == 0:
                ckpt_path = out_path.with_name(f"{out_path.stem}_step_{step}.safetensors")
                meta = _build_dit_metadata(
                    arch_tag="z-image",
                    model_id=model_id,
                    lora_cfg=lora_cfg,
                    steps_completed=step,
                    final_loss=ema_loss,
                    target_modules=targets,
                )
                save_prefixed_lora_atomic(transformer, "transformer", ckpt_path, meta)

        final_meta = _build_dit_metadata(
            arch_tag="z-image",
            model_id=model_id,
            lora_cfg=lora_cfg,
            steps_completed=total_steps,
            final_loss=ema_loss,
            target_modules=targets,
        )
        save_prefixed_lora_atomic(transformer, "transformer", out_path, final_meta)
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
    out_path = ensure_safetensors_path(project_root / str(item["output_path"]))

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
    if system.get("vae_tiling", True) and hasattr(vae, "enable_tiling"):
        vae.enable_tiling()
    if system.get("vae_slicing", True) and hasattr(vae, "enable_slicing"):
        vae.enable_slicing()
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
    te_kwargs: dict[str, Any] = {"transformer": None, "vae": None, "torch_dtype": dtype}
    quant_mode = str(system.get("quantization") or "none").lower()
    te_quantized = False
    if quant_mode == "bnb_nf4" and is_cuda_device(device):
        try:
            from transformers import BitsAndBytesConfig as TfBnBConfig
            from transformers import Qwen2_5_VLForConditionalGeneration

            te_kwargs["text_encoder"] = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_id,
                subfolder="text_encoder",
                quantization_config=TfBnBConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=dtype,
                ),
                device_map={"": device},
                torch_dtype=dtype,
            )
            te_quantized = True
        except Exception as exc:
            sys.stderr.write(f"[ligma-lora] Qwen2.5-VL NF4 fallback to {dtype}: {exc}\n")
    te_pipe = QwenImagePipeline.from_pretrained(model_id, **te_kwargs)
    if not te_quantized:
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
    hp = parse_training_hyperparams(lora_cfg)
    total_steps = hp["total_steps"]
    on_progress(0, total_steps, f"Phase 3/3: Loading {model_id} Qwen-Image transformer...")
    tr_kwargs, loaded_qlora = build_qlora_load_kwargs(system, device, dtype, "Qwen-Image")

    transformer = QwenImageTransformer2DModel.from_pretrained(model_id, subfolder="transformer", **tr_kwargs)
    transformer.requires_grad_(False)
    if not loaded_qlora:
        transformer.to(device)
    if bool(lora_cfg.get("gradient_checkpointing", True)) and hasattr(transformer, "enable_gradient_checkpointing"):
        transformer.enable_gradient_checkpointing()

    rank = hp["rank"]
    alpha = hp["alpha"]
    targets = _filter_existing_targets(transformer, dit_target_modules(hp["target_preset"]))
    transformer.add_adapter(LoraConfig(r=rank, lora_alpha=alpha, init_lora_weights="gaussian", target_modules=targets))

    trainable_params = collect_fp32_trainable_params(torch, transformer, "QwenImageTransformer2DModel")
    scaler = make_grad_scaler(torch, device, dtype)

    base_lr = hp["base_lr"]
    warmup_steps = hp["warmup_steps"]
    lr_sched_mode = hp["lr_sched_mode"]
    batch_size = hp["batch_size"]
    grad_accum = hp["grad_accum"]
    caption_dropout = hp["caption_dropout"]
    max_grad_norm = hp["max_grad_norm"]
    timestep_mode = hp["timestep_mode"]
    save_every = hp["save_every"]
    # Diffusers 0.44+ removed `txt_seq_lens` from `QwenImageTransformer2DModel.forward()`.
    accepts_txt_seq_lens = "txt_seq_lens" in inspect.signature(transformer.forward).parameters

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
                if is_cancelled():
                    raise CancelledError(f"cancelled during Qwen-Image grad accum at step {step}")
                pool = buckets[rng.choice(bucket_keys)]
                chosen = [rng.choice(pool) for _ in range(batch_size)]
                x0 = torch.stack([c["latents"] for c in chosen], dim=0).to(device=device, dtype=dtype)
                pe_items = []
                pm_items = []
                for c in chosen:
                    cap = "" if (caption_dropout > 0.0 and rng.random() < caption_dropout) else c["caption"]
                    pe, pm = embed_cache[cap]
                    pe_items.append(pe)
                    pm_items.append(pm)
                max_seq = max(int(p.shape[0]) for p in pe_items)
                if batch_size == 1:
                    prompt_embeds = pe_items[0].unsqueeze(0).to(device=device, dtype=dtype)
                    prompt_mask = pm_items[0].unsqueeze(0).to(device=device)
                else:
                    hidden_dim = int(pe_items[0].shape[-1])
                    prompt_embeds = torch.zeros((batch_size, max_seq, hidden_dim), device=device, dtype=dtype)
                    prompt_mask = torch.zeros((batch_size, max_seq), device=device, dtype=pm_items[0].dtype)
                    for bi, (pe, pm) in enumerate(zip(pe_items, pm_items)):
                        slen = int(pe.shape[0])
                        prompt_embeds[bi, :slen] = pe.to(device=device, dtype=dtype)
                        prompt_mask[bi, :slen] = pm.to(device=device)

                noise = torch.randn(x0.shape, generator=torch_gen, dtype=torch.float32).to(device=device, dtype=dtype)
                sigmas = sample_flow_sigmas(torch, batch_size, int(x0.shape[1]), timestep_mode, torch_gen).to(
                    device=device
                )
                sigma_bc = sigmas.view(batch_size, 1, 1).to(dtype)
                noisy = (1.0 - sigma_bc) * x0 + sigma_bc * noise
                target = (noise - x0).float()

                fwd_kwargs: dict[str, Any] = {
                    "hidden_states": noisy.to(dtype),
                    "timestep": sigmas.to(dtype),
                    "encoder_hidden_states": prompt_embeds,
                    "encoder_hidden_states_mask": prompt_mask,
                    "img_shapes": [[c["img_shape"]] for c in chosen],
                    "return_dict": False,
                }
                if accepts_txt_seq_lens:
                    fwd_kwargs["txt_seq_lens"] = [int(prompt_mask[bi].sum().item()) for bi in range(batch_size)]

                pred = transformer(**fwd_kwargs)[0]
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
            on_progress(step, total_steps, f"Qwen-Image LoRA step {step}/{total_steps} · loss {ema_loss:.4f} · lr {cur_lr:.2e}")

            if save_every > 0 and step < total_steps and step % save_every == 0:
                ckpt_path = out_path.with_name(f"{out_path.stem}_step_{step}.safetensors")
                meta = _build_dit_metadata(
                    arch_tag="qwen-image",
                    model_id=model_id,
                    lora_cfg=lora_cfg,
                    steps_completed=step,
                    final_loss=ema_loss,
                    target_modules=targets,
                )
                save_prefixed_lora_atomic(transformer, "transformer", ckpt_path, meta)

        final_meta = _build_dit_metadata(
            arch_tag="qwen-image",
            model_id=model_id,
            lora_cfg=lora_cfg,
            steps_completed=total_steps,
            final_loss=ema_loss,
            target_modules=targets,
        )
        save_prefixed_lora_atomic(transformer, "transformer", out_path, final_meta)
    finally:
        del optimizer, transformer, cached, embed_cache
        cleanup_gpu()

    return out_path
