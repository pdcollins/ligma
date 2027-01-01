"""Shared helpers for all ligma LoRA training engines (`flux2_klein`, `flux1`, `z_image`, `qwen_image`, `sdxl`)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from ..common import is_cuda_device, opt_float, opt_int
from .dataset import effective_trigger_phrase


def _json_safe_target_modules(target_modules: Any) -> Any:
    if isinstance(target_modules, set):
        return sorted(target_modules)
    if isinstance(target_modules, tuple):
        return list(target_modules)
    return target_modules


def build_prefixed_lora_metadata(
    *,
    prefix: str,
    arch_tag: str,
    model_id: str,
    lora_cfg: dict[str, Any],
    steps_completed: int,
    final_loss: float,
    target_modules: Any = None,
    preview_rel: str | None = None,
) -> dict[str, str]:
    """Builds Diffusers-compatible LoRA safetensors metadata with `target_modules` preserved."""
    rank = opt_int(lora_cfg, "rank", 16)
    alpha = opt_int(lora_cfg, "alpha", rank)
    phrase = effective_trigger_phrase(lora_cfg)
    adapter_meta: dict[str, Any] = {
        f"{prefix}.lora_alpha": alpha,
        f"{prefix}.r": rank,
    }
    if target_modules is not None:
        adapter_meta[f"{prefix}.target_modules"] = _json_safe_target_modules(target_modules)
    meta: dict[str, str] = {
        "format": "pt",
        "lora_adapter_metadata": json.dumps(adapter_meta, indent=2, sort_keys=True),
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
    raw_sec = lora_cfg.get("secondary_triggers")
    if isinstance(raw_sec, list):
        sec_clean: list[str] = []
        seen_sec: set[str] = set()
        for entry in raw_sec:
            s = str(entry or "").strip()
            if s and s.lower() not in seen_sec:
                seen_sec.add(s.lower())
                sec_clean.append(s)
        if sec_clean:
            meta["ligma.secondary_triggers"] = json.dumps(sec_clean, ensure_ascii=False)
    if preview_rel:
        meta["ligma.preview_image"] = preview_rel
    return meta


def sample_bucket_batch(
    rng: Any,
    buckets: dict[Any, list[dict[str, Any]]],
    bucket_keys: list[Any],
    batch_size: int,
) -> list[dict[str, Any]]:
    """Samples one aspect-ratio bucket weighted proportionally to its sample count so
    single-image buckets never over-sample relative to multi-image buckets."""
    weights = [max(1, len(buckets[k])) for k in bucket_keys]
    bkey = rng.choices(bucket_keys, weights=weights, k=1)[0]
    pool = buckets[bkey]
    if batch_size <= len(pool):
        return list(rng.sample(pool, batch_size))
    return [rng.choice(pool) for _ in range(batch_size)]


def ensure_safetensors_path(out_path: Path) -> Path:
    if out_path.suffix.lower() != ".safetensors":
        return out_path.with_suffix(".safetensors")
    return out_path


def save_prefixed_lora_atomic(
    module: Any,
    prefix: str,
    out_path: Path,
    metadata: dict[str, str],
) -> Path:
    """Extracts PEFT LoRA tensors with `{prefix}.` keys and writes `.safetensors` atomically."""
    from peft.utils import get_peft_model_state_dict
    from safetensors.torch import save_file

    out_path = ensure_safetensors_path(out_path)

    # Ensure Diffusers `lora_adapter_metadata` includes `{prefix}.target_modules` so
    # `pipe.load_lora_weights(...)` / `load_lora_into_transformer` never fails with KeyError('model_type').
    final_meta = dict(metadata)
    if "lora_adapter_metadata" in final_meta:
        try:
            parsed = json.loads(final_meta["lora_adapter_metadata"])
            tm_key = f"{prefix}.target_modules"
            if isinstance(parsed, dict) and tm_key not in parsed:
                peft_configs = getattr(module, "peft_config", None) or {}
                cfg = peft_configs.get("default") or (next(iter(peft_configs.values()), None) if peft_configs else None)
                tm = getattr(cfg, "target_modules", None)
                if tm is not None:
                    parsed[tm_key] = _json_safe_target_modules(tm)
                    final_meta["lora_adapter_metadata"] = json.dumps(parsed, indent=2, sort_keys=True)
        except Exception:
            pass

    peft_sd = get_peft_model_state_dict(module)
    prefixed_sd = {
        f"{prefix}.{k}": v.detach().to(device="cpu").contiguous()
        for k, v in peft_sd.items()
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    try:
        save_file(prefixed_sd, str(tmp_path), metadata=final_meta)
        os.replace(str(tmp_path), str(out_path))
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return out_path


def build_qlora_load_kwargs(
    system: dict[str, Any],
    device: str,
    dtype: Any,
    label: str,
) -> tuple[dict[str, Any], bool]:
    """Returns `(from_pretrained_kwargs, loaded_qlora)` honoring CUDA-only `bnb_nf4`."""
    quant_mode = str(system.get("quantization") or "none").lower()
    kwargs: dict[str, Any] = {"torch_dtype": dtype}
    if quant_mode == "bnb_nf4" and is_cuda_device(device):
        try:
            from diffusers import BitsAndBytesConfig as DiffusersBnBConfig

            kwargs["quantization_config"] = DiffusersBnBConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
            )
            kwargs["device_map"] = {"": device}
            return kwargs, True
        except Exception as exc:
            sys.stderr.write(f"[ligma-lora] {label} QLoRA NF4 fallback to {dtype}: {exc}\n")
    return kwargs, False


def parse_training_hyperparams(lora_cfg: dict[str, Any]) -> dict[str, Any]:
    """Parses common LoRA training hyperparameters preserving explicit `0` / `0.0` values."""
    total_steps = max(10, opt_int(lora_cfg, "steps", 1000))
    rank = max(4, min(128, opt_int(lora_cfg, "rank", 16)))
    alpha = max(1, min(256, opt_int(lora_cfg, "alpha", rank)))
    return {
        "total_steps": total_steps,
        "rank": rank,
        "alpha": alpha,
        "base_lr": opt_float(lora_cfg, "learning_rate", 1e-4),
        "warmup_steps": min(total_steps // 2, max(0, opt_int(lora_cfg, "warmup_steps", 50))),
        "lr_sched_mode": str(lora_cfg.get("lr_scheduler") or "cosine"),
        "batch_size": max(1, min(8, opt_int(lora_cfg, "batch_size", 1))),
        "grad_accum": max(1, min(16, opt_int(lora_cfg, "gradient_accumulation_steps", 1))),
        "caption_dropout": max(0.0, min(0.5, opt_float(lora_cfg, "caption_dropout", 0.05))),
        "max_grad_norm": max(0.0, opt_float(lora_cfg, "max_grad_norm", 1.0)),
        "timestep_mode": str(lora_cfg.get("timestep_sampling") or "logit_normal"),
        "save_every": max(0, opt_int(lora_cfg, "save_every_steps", 0)),
        "target_preset": str(lora_cfg.get("target_preset") or "attention_and_mlp"),
    }


def collect_fp32_trainable_params(torch: Any, module: Any, model_name: str) -> list[Any]:
    trainable_params: list[Any] = []
    for p in module.parameters():
        if p.requires_grad:
            p.data = p.data.to(dtype=torch.float32)
            trainable_params.append(p)
    if not trainable_params:
        raise RuntimeError(f"No trainable LoRA parameters were injected into {model_name}.")
    return trainable_params


def make_grad_scaler(torch: Any, device: str, dtype: Any) -> Any:
    """Returns a CUDA FP16 `GradScaler` when training on FP16 CUDA backbones (no-op otherwise)."""
    enabled = dtype == torch.float16 and is_cuda_device(device)
    amp = getattr(torch, "amp", None)
    scaler_cls = getattr(amp, "GradScaler", None) if amp is not None else None
    if scaler_cls is None:
        return None
    try:
        return scaler_cls("cuda", enabled=enabled)
    except TypeError:
        return scaler_cls(enabled=enabled)


def backward_scaled_loss(loss: Any, scaler: Any) -> None:
    """Runs `loss.backward()` directly or scaled through a CUDA FP16 `GradScaler`."""
    if scaler is not None and scaler.is_enabled():
        scaler.scale(loss).backward()
    else:
        loss.backward()


def clip_and_step_optimizer(
    torch: Any,
    optimizer: Any,
    trainable_params: list[Any],
    max_grad_norm: float,
    scaler: Any,
) -> None:
    """Unscales (when FP16 GradScaler is active), optionally clips grads, and steps optimizer."""
    if scaler is not None and scaler.is_enabled():
        scaler.unscale_(optimizer)
    if max_grad_norm > 0.0:
        torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
    if scaler is not None and scaler.is_enabled():
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
