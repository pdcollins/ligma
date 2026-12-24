"""FLUX.2-klein LoRA training engine (`Flux2Transformer2DModel` + `AutoencoderKLFlux2` + `Qwen3`).

Training pipeline (memory-efficient 3-phase lifecycle for 12-24 GB CUDA & Apple Silicon MPS):
  1. Phase 1: Load VAE -> encode dataset images with exact Flux2 patchify + batch-norm stats -> unload VAE.
  2. Phase 2: Load Qwen3 text encoder -> cache deduplicated caption + empty + sample embeds -> unload Qwen3.
  3. Phase 3: Load Flux2Transformer2DModel (BF16/FP16 or 4-bit NF4 QLoRA on CUDA) -> inject PEFT LoRA
     -> train rectified flow-matching velocity prediction (`vel = noise - x_0`, `timestep = sigma`)
     -> emit validation preview PNGs & optional intermediate checkpoints -> atomic final `.safetensors` save.
"""

from __future__ import annotations

import json
import math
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
    TrainingSampleSpec,
    collect_training_samples,
    crop_and_resize_for_bucket,
    effective_sample_prompt,
    effective_trigger_phrase,
)

# Exact Linear projection regexes verified against `Flux2Transformer2DModel.named_modules()`
# (avoids matching `ModuleList` `transformer_blocks.*.attn.to_out`).
FLUX2_ATTN_ONLY_REGEX = (
    r".*(transformer_blocks\.\d+\.attn\.(to_q|to_k|to_v|to_out\.0|add_q_proj|add_k_proj|add_v_proj|to_add_out)"
    r"|single_transformer_blocks\.\d+\.attn\.(to_qkv_mlp_proj|to_out))$"
)
FLUX2_ATTN_MLP_REGEX = (
    r".*(transformer_blocks\.\d+\.(attn\.(to_q|to_k|to_v|to_out\.0|add_q_proj|add_k_proj|add_v_proj|to_add_out)"
    r"|(ff|ff_context)\.(linear_in|linear_out))"
    r"|single_transformer_blocks\.\d+\.attn\.(to_qkv_mlp_proj|to_out))$"
)


def flux2_target_modules_regex(target_preset: str) -> str:
    if str(target_preset or "").lower() == "attention_only":
        return FLUX2_ATTN_ONLY_REGEX
    return FLUX2_ATTN_MLP_REGEX


def detect_flux2_arch_tag(model_id: str) -> str:
    lower = (model_id or "").lower()
    if "4b" in lower:
        return "flux2-klein-4b"
    return "flux2-klein-9b"


def build_lora_metadata(
    *,
    model_id: str,
    lora_cfg: dict[str, Any],
    steps_completed: int,
    final_loss: float,
    preview_rel: str | None = None,
) -> dict[str, str]:
    rank = int(lora_cfg.get("rank") or 16)
    alpha = int(lora_cfg.get("alpha") or rank)
    phrase = effective_trigger_phrase(lora_cfg)
    arch_tag = detect_flux2_arch_tag(model_id)
    meta: dict[str, str] = {
        "format": "pt",
        # Exact Diffusers `Flux2LoraLoaderMixin` metadata preserving `alpha != r` on reload:
        "lora_adapter_metadata": json.dumps(
            {"transformer.lora_alpha": alpha, "transformer.r": rank},
            indent=2,
            sort_keys=True,
        ),
        # Standard ecosystem & ligma HF/Project scanner metadata:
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
    if preview_rel:
        meta["ligma.preview_image"] = preview_rel
    return meta


def save_flux2_lora_atomic(
    transformer: Any,
    out_path: Path,
    metadata: dict[str, str],
) -> Path:
    """Extracts PEFT LoRA tensors with `transformer.` prefix and writes `.safetensors` atomically."""
    from peft.utils import get_peft_model_state_dict
    from safetensors.torch import save_file

    peft_sd = get_peft_model_state_dict(transformer)
    prefixed_sd = {
        f"transformer.{k}": v.detach().to(device="cpu").contiguous()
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


def sample_flow_sigmas(
    torch: Any,
    batch_size: int,
    image_seq_len: int,
    mode: str,
    generator: Any,
) -> Any:
    """Samples rectified flow-matching `sigma in (0.001, 0.999)` on CPU."""
    from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu

    low_mode = str(mode or "logit_normal").lower()
    if low_mode == "uniform":
        u = torch.rand((batch_size,), generator=generator, dtype=torch.float32)
    else:
        # Logit-normal (SD3 / FLUX standard): concentrates mass at mid-range noise levels.
        u = torch.sigmoid(torch.randn((batch_size,), generator=generator, dtype=torch.float32))
        if low_mode == "flux_shift":
            mu = compute_empirical_mu(image_seq_len=image_seq_len, num_steps=50)
            exp_mu = math.exp(mu)
            u = exp_mu / (exp_mu + (1.0 / u.clamp(1e-4, 1.0 - 1e-4) - 1.0))
    return u.clamp(1e-3, 1.0 - 1e-3)


def compute_lr_scale(step_idx: int, total_steps: int, warmup_steps: int, mode: str) -> float:
    """Returns scalar LR multiplier in `[0.0, 1.0]` for 0-based `step_idx`."""
    low_mode = str(mode or "cosine").lower()
    if low_mode == "constant":
        return 1.0
    if warmup_steps > 0 and step_idx < warmup_steps:
        return float(step_idx + 1) / float(max(1, warmup_steps))
    if low_mode == "constant_with_warmup":
        return 1.0
    # Cosine decay to 5% floor after warmup.
    progress = float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = max(0.0, min(1.0, progress))
    return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))


def _pil_to_normalized_tensor(torch: Any, img: Any) -> Any:
    import numpy as np

    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return tensor * 2.0 - 1.0


def _encode_dataset_latents(
    torch: Any,
    model_id: str,
    samples: list[TrainingSampleSpec],
    lora_cfg: dict[str, Any],
    device: str,
    dtype: Any,
    system: dict[str, Any],
    is_cancelled: Callable[[], bool],
    on_progress: Callable[[int, int, str], None],
) -> list[dict[str, Any]]:
    """Phase 1: Loads `AutoencoderKLFlux2`, encodes every sample (and optional horizontal flip)
    into packed, batch-norm-normalized Flux2 latents on CPU, then frees the VAE completely."""
    from PIL import Image, ImageOps
    from diffusers import AutoencoderKLFlux2, Flux2KleinPipeline

    on_progress(0, 1, "Phase 1/3: Loading FLUX.2 VAE to cache dataset latents...")
    vae = AutoencoderKLFlux2.from_pretrained(model_id, subfolder="vae", torch_dtype=dtype)
    vae.requires_grad_(False)
    vae.eval()
    if system.get("vae_tiling", True) and hasattr(vae, "enable_tiling"):
        vae.enable_tiling()
    if system.get("vae_slicing", True) and hasattr(vae, "enable_slicing"):
        vae.enable_slicing()
    vae.to(device)

    face_aware = bool(lora_cfg.get("face_aware_crop", False))
    random_flip = bool(lora_cfg.get("random_flip", False))

    bn_mean = vae.bn.running_mean.view(1, -1, 1, 1).to(device=device, dtype=dtype)
    bn_std = torch.sqrt(
        vae.bn.running_var.view(1, -1, 1, 1) + float(vae.config.batch_norm_eps)
    ).to(device=device, dtype=dtype)

    cached: list[dict[str, Any]] = []
    total = len(samples)
    try:
        with torch.inference_mode():
            for idx, spec in enumerate(samples):
                if is_cancelled():
                    raise CancelledError("cancelled during VAE latent caching")
                on_progress(
                    idx + 1,
                    total,
                    f"Phase 1/3: Caching VAE latents ({idx + 1}/{total})...",
                )
                with Image.open(spec.path) as raw_im:
                    img = crop_and_resize_for_bucket(
                        raw_im, spec.width, spec.height, face_aware=face_aware
                    )
                variants = [img]
                if random_flip:
                    variants.append(ImageOps.mirror(img))
                for var_img in variants:
                    pixel_values = _pil_to_normalized_tensor(torch, var_img).to(
                        device=device, dtype=dtype
                    )
                    latents = vae.encode(pixel_values).latent_dist.mode()
                    latents = Flux2KleinPipeline._patchify_latents(latents)
                    latents = (latents - bn_mean) / bn_std
                    latent_ids = Flux2KleinPipeline._prepare_latent_ids(latents)
                    packed = Flux2KleinPipeline._pack_latents(latents)
                    cached.append(
                        {
                            "latents": packed.squeeze(0).to(device="cpu", dtype=dtype).contiguous(),
                            "latent_ids": latent_ids.squeeze(0).to(device="cpu").contiguous(),
                            "caption": spec.caption,
                            "width": spec.width,
                            "height": spec.height,
                            "bucket": (spec.width, spec.height),
                        }
                    )
    finally:
        del vae, bn_mean, bn_std
        cleanup_gpu()

    return cached


def _encode_text_embeddings(
    torch: Any,
    model_id: str,
    unique_captions: list[str],
    device: str,
    dtype: Any,
    system: dict[str, Any],
    is_cancelled: Callable[[], bool],
    on_progress: Callable[[int, int, str], None],
) -> dict[str, tuple[Any, Any]]:
    """Phase 2: Loads Qwen3 text encoder + tokenizer, caches `(prompt_embeds, text_ids)` on CPU
    for every unique caption (plus `""` and validation prompt), then frees Qwen3 completely."""
    from diffusers import Flux2KleinPipeline
    from transformers import Qwen2TokenizerFast, Qwen3ForCausalLM

    on_progress(0, 1, "Phase 2/3: Loading Qwen3 text encoder to cache caption embeddings...")
    tokenizer = Qwen2TokenizerFast.from_pretrained(model_id, subfolder="tokenizer")

    quant_mode = str(system.get("quantization") or "none").lower()
    te_kwargs: dict[str, Any] = {"torch_dtype": dtype}
    loaded_4bit = False
    if quant_mode == "bnb_nf4" and is_cuda_device(device):
        try:
            from transformers import BitsAndBytesConfig as TransformersBnBConfig

            te_kwargs["quantization_config"] = TransformersBnBConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
            )
            te_kwargs["device_map"] = {"": device}
            loaded_4bit = True
        except Exception as exc:
            sys.stderr.write(f"[ligma-lora] 4-bit Qwen3 cache fallback to {dtype}: {exc}\n")

    text_encoder = Qwen3ForCausalLM.from_pretrained(
        model_id, subfolder="text_encoder", **te_kwargs
    )
    text_encoder.requires_grad_(False)
    text_encoder.eval()
    if not loaded_4bit:
        text_encoder.to(device)

    cache: dict[str, tuple[Any, Any]] = {}
    total = len(unique_captions)
    try:
        with torch.inference_mode():
            for idx, cap in enumerate(unique_captions):
                if is_cancelled():
                    raise CancelledError("cancelled during caption embedding caching")
                on_progress(
                    idx + 1,
                    total,
                    f"Phase 2/3: Caching caption embeddings ({idx + 1}/{total})...",
                )
                embeds = Flux2KleinPipeline._get_qwen3_prompt_embeds(
                    text_encoder=text_encoder,
                    tokenizer=tokenizer,
                    prompt=cap,
                    dtype=dtype,
                    device=device,
                    max_sequence_length=512,
                    hidden_states_layers=(9, 18, 27),
                )
                txt_ids = Flux2KleinPipeline._prepare_text_ids(embeds)
                cache[cap] = (
                    embeds.squeeze(0).to(device="cpu", dtype=dtype).contiguous(),
                    txt_ids.squeeze(0).to(device="cpu").contiguous(),
                )
    finally:
        del text_encoder, tokenizer
        cleanup_gpu()

    return cache


def _generate_validation_sample(
    torch: Any,
    model_id: str,
    transformer: Any,
    sample_embeds: tuple[Any, Any],
    empty_embeds: tuple[Any, Any],
    *,
    width: int,
    height: int,
    sample_steps: int,
    is_distilled: bool,
    seed: int,
    device: str,
    dtype: Any,
    system: dict[str, Any],
    out_png: Path,
) -> Path | None:
    """Runs a lightweight validation denoising sample using the in-memory LoRA-adapted transformer
    and cached prompt embeddings, then briefly loads the VAE to decode the single preview PNG."""
    import numpy as np
    from PIL import Image
    from diffusers import (
        AutoencoderKLFlux2,
        FlowMatchEulerDiscreteScheduler,
        Flux2KleinPipeline,
    )
    from diffusers.pipelines.flux2.pipeline_flux2_klein import (
        compute_empirical_mu,
        retrieve_timesteps,
    )

    was_training = transformer.training
    transformer.eval()
    try:
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            model_id, subfolder="scheduler"
        )
        num_channels = int(transformer.config.in_channels) // 4
        lat_h = 2 * (height // 16)
        lat_w = 2 * (width // 16)
        gen = torch.Generator("cpu").manual_seed(seed)
        raw_latents = torch.randn(
            (1, num_channels * 4, lat_h // 2, lat_w // 2),
            generator=gen,
            dtype=dtype,
        ).to(device)
        latent_ids = Flux2KleinPipeline._prepare_latent_ids(raw_latents).to(device)
        latents = Flux2KleinPipeline._pack_latents(raw_latents)

        pos_embeds = sample_embeds[0].unsqueeze(0).to(device=device, dtype=dtype)
        pos_ids = sample_embeds[1].unsqueeze(0).to(device=device)
        use_cfg = not is_distilled
        if use_cfg:
            neg_embeds = empty_embeds[0].unsqueeze(0).to(device=device, dtype=dtype)
            neg_ids = empty_embeds[1].unsqueeze(0).to(device=device)
            cfg_scale = 4.0

        sigmas = np.linspace(1.0, 1.0 / max(1, sample_steps), max(1, sample_steps))
        if hasattr(scheduler.config, "use_flow_sigmas") and scheduler.config.use_flow_sigmas:
            sigmas = None
        mu = compute_empirical_mu(image_seq_len=latents.shape[1], num_steps=max(1, sample_steps))
        timesteps, _ = retrieve_timesteps(
            scheduler, max(1, sample_steps), device, sigmas=sigmas, mu=mu
        )

        with torch.no_grad():
            for t in timesteps:
                timestep = t.expand(1).to(dtype) / 1000.0
                pred = transformer(
                    hidden_states=latents.to(dtype),
                    timestep=timestep,
                    guidance=None,
                    encoder_hidden_states=pos_embeds,
                    txt_ids=pos_ids,
                    img_ids=latent_ids,
                    return_dict=False,
                )[0]
                if use_cfg:
                    neg_pred = transformer(
                        hidden_states=latents.to(dtype),
                        timestep=timestep,
                        guidance=None,
                        encoder_hidden_states=neg_embeds,
                        txt_ids=neg_ids,
                        img_ids=latent_ids,
                        return_dict=False,
                    )[0]
                    pred = neg_pred + cfg_scale * (pred - neg_pred)
                latents = scheduler.step(pred, t, latents, return_dict=False)[0].to(dtype)

            unpacked = Flux2KleinPipeline._unpack_latents_with_ids(
                latents, latent_ids, lat_h // 2, lat_w // 2
            ).to(device="cpu", dtype=dtype)

        # Decode briefly with VAE (on CPU if VRAM is tight, or GPU if room) and release immediately.
        vae = AutoencoderKLFlux2.from_pretrained(model_id, subfolder="vae", torch_dtype=dtype)
        vae.requires_grad_(False)
        vae.eval()
        if system.get("vae_tiling", True) and hasattr(vae, "enable_tiling"):
            vae.enable_tiling()
        decode_dev = device if (not is_cuda_device(device) or torch.cuda.mem_get_info()[0] > 2 * 1024**3) else "cpu"
        vae.to(decode_dev)
        try:
            with torch.inference_mode():
                x = unpacked.to(device=decode_dev, dtype=dtype)
                bn_mean = vae.bn.running_mean.view(1, -1, 1, 1).to(decode_dev, dtype)
                bn_std = torch.sqrt(
                    vae.bn.running_var.view(1, -1, 1, 1) + float(vae.config.batch_norm_eps)
                ).to(decode_dev, dtype)
                x = x * bn_std + bn_mean
                x = Flux2KleinPipeline._unpatchify_latents(x)
                img_t = vae.decode(x, return_dict=False)[0]
                img_t = ((img_t.float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
                arr = img_t.squeeze(0).permute(1, 2, 0).cpu().numpy()
                pil_img = Image.fromarray(arr, mode="RGB")
        finally:
            del vae
            cleanup_gpu()

        out_png.parent.mkdir(parents=True, exist_ok=True)
        tmp_png = out_png.with_name(f".{out_png.name}.tmp.{os.getpid()}.png")
        pil_img.save(tmp_png, format="PNG")
        os.replace(str(tmp_png), str(out_png))
        return out_png
    except Exception as exc:
        sys.stderr.write(f"[ligma-lora] validation sample skipped due to error: {exc}\n")
        return None
    finally:
        if was_training:
            transformer.train()


def _build_optimizer(torch: Any, params: list[Any], lora_cfg: dict[str, Any], device: str) -> Any:
    opt_name = str(lora_cfg.get("optimizer") or "adamw").lower()
    lr = float(lora_cfg.get("learning_rate") or 1e-4)
    wd = float(lora_cfg.get("weight_decay") if lora_cfg.get("weight_decay") is not None else 0.01)

    if opt_name == "adamw8bit" and is_cuda_device(device):
        try:
            import bitsandbytes as bnb

            return bnb.optim.AdamW8bit(params, lr=lr, weight_decay=wd)
        except Exception as exc:
            sys.stderr.write(f"[ligma-lora] AdamW8bit unavailable ({exc}); falling back to AdamW\n")

    if opt_name == "adafactor":
        try:
            from transformers.optimization import Adafactor

            return Adafactor(
                params,
                lr=lr,
                weight_decay=wd,
                scale_parameter=False,
                relative_step=False,
                warmup_init=False,
            )
        except Exception as exc:
            sys.stderr.write(f"[ligma-lora] Adafactor unavailable ({exc}); falling back to AdamW\n")

    return torch.optim.AdamW(params, lr=lr, weight_decay=wd)


def train_lora(
    project_root: Path,
    item: dict[str, Any],
    resolved_inputs: list[dict[str, Any]],
    system: dict[str, Any],
    is_cancelled: Callable[[], bool],
    on_progress: Callable[[int, int, str], None],
) -> Path:
    """Runs complete 3-phase FLUX.2-klein LoRA training and saves `.safetensors` atomically."""
    import torch
    import torch.nn.functional as F
    from diffusers import Flux2Transformer2DModel
    from peft import LoraConfig

    model_id = str(item["model_id"])
    tuning = dict(item.get("tuning") or {})
    lora_cfg = dict(tuning.get("lora_train") or {})
    out_path = project_root / str(item["output_path"])
    if out_path.suffix.lower() != ".safetensors":
        out_path = out_path.with_suffix(".safetensors")

    device = pick_device(torch, system)
    dtype = pick_dtype(torch, system, device)
    configure_torch_runtime(torch, system, device)

    seed = int(tuning.get("seed") or 42)
    rng = random.Random(seed)
    torch_gen = torch.Generator("cpu").manual_seed(seed)

    # 0. Collect and validate training images + captions + buckets.
    samples = collect_training_samples(project_root, item, resolved_inputs, lora_cfg, align=16)

    # 1. Phase 1: Cache VAE latents on CPU & unload VAE.
    cached_latents = _encode_dataset_latents(
        torch, model_id, samples, lora_cfg, device, dtype, system, is_cancelled, on_progress
    )

    # 2. Phase 2: Cache deduplicated Qwen3 caption embeddings on CPU & unload Qwen3.
    sample_every = int(lora_cfg.get("sample_every_steps") or 0)
    sample_prompt = effective_sample_prompt(lora_cfg) if sample_every > 0 else ""
    unique_caps: list[str] = [""]
    for rec in cached_latents:
        if rec["caption"] not in unique_caps:
            unique_caps.append(rec["caption"])
    if sample_prompt and sample_prompt not in unique_caps:
        unique_caps.append(sample_prompt)

    embed_cache = _encode_text_embeddings(
        torch, model_id, unique_caps, device, dtype, system, is_cancelled, on_progress
    )

    # Group cached latents by `(width, height)` bucket so multi-sample batches stack cleanly.
    buckets: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for rec in cached_latents:
        buckets.setdefault(rec["bucket"], []).append(rec)
    bucket_keys = list(buckets.keys())

    # 3. Phase 3: Load Flux2Transformer2DModel + inject PEFT LoRA.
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
            sys.stderr.write(f"[ligma-lora] QLoRA NF4 load failed ({exc}); loading {dtype}\n")

    transformer = Flux2Transformer2DModel.from_pretrained(
        model_id, subfolder="transformer", **tr_kwargs
    )
    transformer.requires_grad_(False)
    if not loaded_qlora:
        transformer.to(device)

    if bool(lora_cfg.get("gradient_checkpointing", True)) and hasattr(
        transformer, "enable_gradient_checkpointing"
    ):
        transformer.enable_gradient_checkpointing()

    rank = max(4, min(128, int(lora_cfg.get("rank") or 16)))
    alpha = max(1, min(256, int(lora_cfg.get("alpha") or rank)))
    target_regex = flux2_target_modules_regex(str(lora_cfg.get("target_preset") or "attention_and_mlp"))
    peft_cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        init_lora_weights="gaussian",
        target_modules=target_regex,
    )
    transformer.add_adapter(peft_cfg)

    trainable_params: list[Any] = []
    for param in transformer.parameters():
        if param.requires_grad:
            param.data = param.data.to(dtype=torch.float32)
            trainable_params.append(param)
    if not trainable_params:
        raise RuntimeError("No trainable LoRA parameters were injected into Flux2Transformer2DModel.")

    base_lr = float(lora_cfg.get("learning_rate") or 1e-4)
    warmup_steps = min(total_steps // 2, max(0, int(lora_cfg.get("warmup_steps") or 50)))
    lr_sched_mode = str(lora_cfg.get("lr_scheduler") or "cosine")
    batch_size = max(1, min(8, int(lora_cfg.get("batch_size") or 1)))
    grad_accum = max(1, min(16, int(lora_cfg.get("gradient_accumulation_steps") or 1)))
    caption_dropout = max(0.0, min(0.5, float(lora_cfg.get("caption_dropout") or 0.05)))
    max_grad_norm = max(0.0, float(lora_cfg.get("max_grad_norm") or 1.0))
    timestep_mode = str(lora_cfg.get("timestep_sampling") or "logit_normal")
    save_every = max(0, int(lora_cfg.get("save_every_steps") or 0))
    sample_steps = max(1, int(lora_cfg.get("sample_steps") or 20))
    is_distilled = "base" not in model_id.lower()

    optimizer = _build_optimizer(torch, trainable_params, lora_cfg, device)
    transformer.train()

    ema_loss = 0.0
    latest_preview_rel: str | None = None
    preview_abs = out_path.with_name(f"{out_path.stem}_preview.png")
    sample_res = max(512, min(1024, (int(lora_cfg.get("resolution") or 768) // 16) * 16))

    try:
        for step in range(1, total_steps + 1):
            if is_cancelled():
                raise CancelledError(f"cancelled at LoRA training step {step}/{total_steps}")

            lr_mult = compute_lr_scale(step - 1, total_steps, warmup_steps, lr_sched_mode)
            cur_lr = base_lr * lr_mult
            for group in optimizer.param_groups:
                group["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            step_loss_val = 0.0

            for _ in range(grad_accum):
                if is_cancelled():
                    raise CancelledError(f"cancelled during gradient accumulation at step {step}")
                bkey = rng.choice(bucket_keys)
                pool = buckets[bkey]
                chosen = [rng.choice(pool) for _ in range(batch_size)]

                x0 = torch.stack([c["latents"] for c in chosen], dim=0).to(
                    device=device, dtype=dtype
                )
                img_ids = torch.stack([c["latent_ids"] for c in chosen], dim=0).to(device=device)

                pe_list = []
                tid_list = []
                for c in chosen:
                    cap = "" if (caption_dropout > 0.0 and rng.random() < caption_dropout) else c["caption"]
                    pe, tid = embed_cache[cap]
                    pe_list.append(pe)
                    tid_list.append(tid)
                prompt_embeds = torch.stack(pe_list, dim=0).to(device=device, dtype=dtype)
                txt_ids = torch.stack(tid_list, dim=0).to(device=device)

                noise = torch.randn(x0.shape, generator=torch_gen, dtype=torch.float32).to(
                    device=device, dtype=dtype
                )
                sigmas = sample_flow_sigmas(
                    torch, batch_size, int(x0.shape[1]), timestep_mode, torch_gen
                ).to(device=device)
                sigma_bc = sigmas.view(batch_size, 1, 1).to(dtype)

                # Rectified flow-matching interpolation & exact velocity target:
                #   x_t = (1 - sigma) * x_0 + sigma * noise,  target = noise - x_0
                noisy_latents = (1.0 - sigma_bc) * x0 + sigma_bc * noise
                target = (noise - x0).float()

                model_pred = transformer(
                    hidden_states=noisy_latents.to(dtype),
                    timestep=sigmas.to(dtype),
                    guidance=None,
                    encoder_hidden_states=prompt_embeds,
                    txt_ids=txt_ids,
                    img_ids=img_ids,
                    return_dict=False,
                )[0]

                loss = F.mse_loss(model_pred.float(), target, reduction="mean") / float(grad_accum)
                loss.backward()
                step_loss_val += float(loss.detach().item())

            if max_grad_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
            optimizer.step()

            ema_loss = step_loss_val if step == 1 else (0.95 * ema_loss + 0.05 * step_loss_val)
            on_progress(
                step,
                total_steps,
                f"LoRA step {step}/{total_steps} · loss {ema_loss:.4f} · lr {cur_lr:.2e}",
            )

            # Optional validation sample preview
            if sample_every > 0 and (step % sample_every == 0 or step == total_steps):
                on_progress(
                    step,
                    total_steps,
                    f"Generating validation preview at step {step}/{total_steps}...",
                )
                step_png = out_path.with_name(f"{out_path.stem}_step_{step}.png")
                rendered = _generate_validation_sample(
                    torch,
                    model_id,
                    transformer,
                    embed_cache[sample_prompt],
                    embed_cache[""],
                    width=sample_res,
                    height=sample_res,
                    sample_steps=sample_steps,
                    is_distilled=is_distilled,
                    seed=seed,
                    device=device,
                    dtype=dtype,
                    system=system,
                    out_png=step_png,
                )
                if rendered is not None:
                    # Keep `<stem>_preview.png` updated to the latest validation image.
                    import shutil

                    shutil.copy2(rendered, preview_abs)
                    try:
                        latest_preview_rel = str(preview_abs.relative_to(project_root)).replace("\\", "/")
                    except ValueError:
                        latest_preview_rel = preview_abs.name

            # Optional intermediate checkpoint save
            if save_every > 0 and step < total_steps and step % save_every == 0:
                ckpt_path = out_path.with_name(f"{out_path.stem}_step_{step}.safetensors")
                ckpt_meta = build_lora_metadata(
                    model_id=model_id,
                    lora_cfg=lora_cfg,
                    steps_completed=step,
                    final_loss=ema_loss,
                    preview_rel=latest_preview_rel,
                )
                save_flux2_lora_atomic(transformer, ckpt_path, ckpt_meta)

        final_meta = build_lora_metadata(
            model_id=model_id,
            lora_cfg=lora_cfg,
            steps_completed=total_steps,
            final_loss=ema_loss,
            preview_rel=latest_preview_rel,
        )
        save_flux2_lora_atomic(transformer, out_path, final_meta)
    finally:
        del optimizer, transformer, cached_latents, embed_cache
        cleanup_gpu()

    return out_path
