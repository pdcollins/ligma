"""Adapter for AudioLDM 2, AudioLDM, and MusicLDM via Hugging Face diffusers."""

from __future__ import annotations

import inspect
import types
from pathlib import Path
from typing import Any, Callable

from ..common import (
    CancelledError,
    apply_offload,
    configure_torch_runtime,
    opt_int,
    pick_device,
    pick_dtype,
    resolve_audio_negative_prompt,
    resolve_audio_prompt_text,
    resolve_standalone_audio_context,
    save_wav,
    staged_from_pretrained,
    target_audio_duration,
)


def _patch_language_model_compat(pipe: Any) -> None:
    """Restores `_update_model_kwargs_for_generation` on `pipe.language_model` (GPT2Model)
    under `transformers` 5.x where base `PreTrainedModel` no longer inherits `GenerationMixin`."""
    lm = getattr(pipe, "language_model", None)
    if lm is None or hasattr(lm, "_update_model_kwargs_for_generation"):
        return

    def _compat_update_model_kwargs(
        _self: Any,
        outputs: Any,
        model_kwargs: dict[str, Any],
        is_encoder_decoder: bool = False,
        num_new_tokens: int = 1,
    ) -> dict[str, Any]:
        # `transformers` 5.x returns `outputs["cache"]` / `outputs.cache` (or `past_key_values`).
        pkv = getattr(outputs, "past_key_values", None)
        if pkv is None and isinstance(outputs, dict):
            pkv = outputs.get("past_key_values") or outputs.get("cache")
        if pkv is None:
            pkv = getattr(outputs, "cache", None)
        if pkv is not None:
            model_kwargs["past_key_values"] = pkv

        token_type_ids = model_kwargs.get("token_type_ids")
        if token_type_ids is not None:
            import torch

            model_kwargs["token_type_ids"] = torch.cat(
                [token_type_ids, token_type_ids[:, -num_new_tokens:]], dim=-1
            )

        pos_key = "decoder_position_ids" if is_encoder_decoder else "position_ids"
        position_ids = model_kwargs.get(pos_key)
        if position_ids is not None:
            import torch

            req_dim = [1] * (position_ids.dim() - 1) + [-1]
            next_pos = (
                torch.arange(
                    num_new_tokens, dtype=position_ids.dtype, device=position_ids.device
                ).view(*req_dim)
                + position_ids[..., -1:]
                + 1
            )
            model_kwargs[pos_key] = torch.cat([position_ids, next_pos], dim=-1)

        mask_key = "decoder_attention_mask" if is_encoder_decoder else "attention_mask"
        attention_mask = model_kwargs.get(mask_key)
        if attention_mask is not None:
            import torch

            model_kwargs[mask_key] = torch.cat(
                [
                    attention_mask,
                    attention_mask.new_ones((attention_mask.shape[0], num_new_tokens)),
                ],
                dim=-1,
            )

        cache_pos = model_kwargs.get("cache_position")
        if cache_pos is not None:
            model_kwargs["cache_position"] = cache_pos[-1:] + num_new_tokens

        return model_kwargs

    lm._update_model_kwargs_for_generation = types.MethodType(_compat_update_model_kwargs, lm)


def _select_pipeline_class(model_id: str) -> Any:
    lower = model_id.lower()
    if "musicldm" in lower:
        from diffusers import MusicLDMPipeline

        return MusicLDMPipeline
    if "audioldm2" in lower:
        from diffusers import AudioLDM2Pipeline

        return AudioLDM2Pipeline
    from diffusers import AudioLDMPipeline

    return AudioLDMPipeline


def load_pipeline(model_id: str, system: dict[str, Any], tuning: dict[str, Any]) -> Any:
    import torch

    device = pick_device(torch, system)
    dtype = pick_dtype(torch, system, device)
    # AudioLDM2/AudioLDM HiFi-GAN & GPT-2 components are most stable in float16 on GPU / float32 on CPU.
    if device != "cpu" and dtype == torch.bfloat16:
        dtype = torch.float16
    configure_torch_runtime(torch, system, device)

    cls = _select_pipeline_class(model_id)
    pipe = staged_from_pretrained(
        cls,
        model_id,
        device=device,
        dtype=dtype,
        system=system,
        torch_dtype=dtype,
    )
    _patch_language_model_compat(pipe)
    apply_offload(pipe, torch, system, device)
    return pipe


def run_audio(
    pipe: Any,
    project_root: Path,
    item: dict[str, Any],
    audio_cfg: dict[str, Any],
    video_path: Path | None,
    video_meta: dict[str, Any],
    audio_resolved_inputs: list[dict[str, Any]],
    system: dict[str, Any],
    is_cancelled: Callable[[], bool],
    on_progress: Callable[[int, int, str], None],
    out_wav_path: Path,
) -> Path:
    import torch

    _patch_language_model_compat(pipe)

    tuning = audio_cfg.get("tuning") or {}
    model_id = str(audio_cfg.get("model_id", ""))
    is_musicldm = "musicldm" in model_id.lower()

    prompt = resolve_audio_prompt_text(item, audio_cfg, project_root=project_root)
    neg = resolve_audio_negative_prompt(audio_cfg)
    duration_s = min(30.0, target_audio_duration(audio_cfg, video_meta))
    steps = max(1, int(tuning.get("steps") or 100))
    default_guidance = 2.0 if is_musicldm else 3.5
    guidance = float(default_guidance if tuning.get("guidance_scale") is None else tuning["guidance_scale"])
    seed = opt_int(tuning, "seed", 42)

    def step_cb(_pipe: Any, step_idx: int, _timestep: Any, cb_kwargs: dict[str, Any]) -> dict[str, Any]:
        if is_cancelled():
            raise CancelledError("cancelled during AudioLDM denoising")
        on_progress(step_idx + 1, steps, f"Audio (AudioLDM) step {step_idx + 1}/{steps}")
        return cb_kwargs

    def legacy_cb(step_idx: int, _timestep: Any, _latents: Any) -> None:
        if is_cancelled():
            raise CancelledError("cancelled during AudioLDM denoising")
        on_progress(step_idx + 1, steps, f"Audio (AudioLDM) step {step_idx + 1}/{steps}")

    gen = torch.Generator("cpu").manual_seed(seed)
    call_kwargs: dict[str, Any] = {
        "prompt": prompt,
        "num_inference_steps": steps,
        "guidance_scale": guidance,
        "audio_length_in_s": float(duration_s),
        "generator": gen,
    }
    if neg:
        call_kwargs["negative_prompt"] = neg

    try:
        sig_params = inspect.signature(pipe.__call__).parameters
    except (TypeError, ValueError):
        sig_params = {}
    if "callback_on_step_end" in sig_params:
        call_kwargs["callback_on_step_end"] = step_cb
    elif "callback" in sig_params:
        call_kwargs["callback"] = legacy_cb
        if "callback_steps" in sig_params:
            call_kwargs["callback_steps"] = 1

    with torch.inference_mode():
        result = pipe(**call_kwargs)

    audio_out = result.audios[0]
    sample_rate = int(
        getattr(getattr(pipe, "vocoder", None), "config", None)
        and getattr(pipe.vocoder.config, "sampling_rate", 16000)
        or 16000
    )
    return save_wav(out_wav_path, audio_out, sample_rate)


def run_item(
    pipe: Any,
    project_root: Path,
    item: dict[str, Any],
    resolved_inputs: list[dict[str, Any]],
    system: dict[str, Any],
    is_cancelled: Callable[[], bool],
    on_progress: Callable[[int, int, str], None],
) -> Path:
    out_path = project_root / str(item["output_path"])
    audio_cfg, video_path, video_meta = resolve_standalone_audio_context(
        project_root, item, resolved_inputs
    )
    return run_audio(
        pipe=pipe,
        project_root=project_root,
        item=item,
        audio_cfg=audio_cfg,
        video_path=video_path,
        video_meta=video_meta,
        audio_resolved_inputs=resolved_inputs,
        system=system,
        is_cancelled=is_cancelled,
        on_progress=on_progress,
        out_wav_path=out_path,
    )
