"""Adapter for Tencent HunyuanVideo-Foley (`tencent/HunyuanVideo-Foley`) 48 kHz V2A Foley."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable

from ..common import (
    CancelledError,
    configure_torch_runtime,
    pick_device,
    pick_dtype,
    resolve_audio_negative_prompt,
    resolve_audio_prompt_text,
    resolve_standalone_audio_context,
    save_wav,
    target_audio_duration,
)

# Fallback XXL architecture config from upstream `Tencent-Hunyuan/HunyuanVideo-Foley/configs/hunyuanvideo-foley-xxl.yaml`
# used when neither the HF checkpoint directory nor the installed package ships a YAML file.
_DEFAULT_XXL_CONFIG_YAML = """model_config:
  model_name: HunyuanVideo-Foley-XXL
  model_type: 1d
  model_precision: bf16
  model_kwargs:
    depth_triple_blocks: 18
    depth_single_blocks: 36
    hidden_size: 1536
    num_heads: 12
    mlp_ratio: 4
    mlp_act_type: "gelu_tanh"
    qkv_bias: True
    qk_norm: True
    qk_norm_type: "rms"
    attn_mode: "torch"
    embedder_type: "default"
    interleaved_audio_visual_rope: True
    enable_learnable_empty_visual_feat: True
    sync_modulation: False
    add_sync_feat_to_audio: True
    cross_attention: True
    use_attention_mask: False
    condition_projection: "linear"
    sync_feat_dim: 768
    condition_dim: 768
    clip_dim: 768
    audio_vae_latent_dim: 128
    audio_frame_rate: 50
    patch_size: 1
    rope_dim_list: null
    rope_theta: 10000
    text_length: 77
    clip_length: 64
    sync_length: 192
    depth_triple_ssl_encoder: null
    depth_single_ssl_encoder: 8
    use_repa_with_audiossl: True

diffusion_config:
  denoise_type: "flow"
  flow_path_type: "linear"
  flow_predict_type: "velocity"
  flow_reverse: True
  flow_solver: "euler"
  sample_flow_shift: 1.0
  sample_use_flux_shift: False
  flux_base_shift: 0.5
  flux_max_shift: 1.15
"""


def _resolve_config_path(local_dir: str, pkg_file: str | None = None) -> str:
    """Locates HunyuanVideo-Foley's YAML config inside the snapshot, installed package, or HF cache."""
    base = Path(local_dir)
    for rel in (
        "hunyuanvideo-foley-xxl.yaml",
        "configs/hunyuanvideo-foley-xxl.yaml",
        "hunyuanvideo-foley-xl.yaml",
        "configs/hunyuanvideo-foley-xl.yaml",
    ):
        cand = base / rel
        if cand.is_file():
            return str(cand)
    for cand in sorted(base.glob("*.yaml")) + sorted(base.glob("configs/*.yaml")):
        if cand.is_file():
            return str(cand)

    if pkg_file:
        pkg_root = Path(pkg_file).resolve().parent
        for rel in (
            "configs/hunyuanvideo-foley-xxl.yaml",
            "../configs/hunyuanvideo-foley-xxl.yaml",
        ):
            cand = (pkg_root / rel).resolve()
            if cand.is_file():
                return str(cand)

    hf_home = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface"))
    cache_dir = hf_home / "hunyuanvideo_foley"
    cache_dir.mkdir(parents=True, exist_ok=True)
    fallback = cache_dir / "hunyuanvideo-foley-xxl.yaml"
    if not fallback.is_file():
        fallback.write_text(_DEFAULT_XXL_CONFIG_YAML, encoding="utf-8")
    return str(fallback)


def _ensure_hunyuan_foley_compat() -> None:
    """Restores legacy PyTorch / Transformers symbols expected by `hunyuanvideo_foley`
    on modern PyTorch 2.16+ (where `torch.jit.script` was removed) and `transformers` 5.x
    (where BERT head-pruning helpers were removed from `transformers.pytorch_utils`)."""
    import torch

    if hasattr(torch, "jit") and not hasattr(torch.jit, "script"):
        torch.jit.script = lambda fn, *args, **kwargs: fn

    try:
        import transformers.pytorch_utils as _tpu
    except ImportError:
        return

    if not hasattr(_tpu, "find_pruneable_heads_and_indices"):
        def _find_pruneable_heads_and_indices(
            heads: Any, n_heads: int, head_size: int, already_pruned_heads: set[int]
        ) -> tuple[set[int], Any]:
            mask = torch.ones(n_heads, head_size)
            heads = set(heads) - already_pruned_heads
            for head in heads:
                head = head - sum(1 if h < head else 0 for h in already_pruned_heads)
                mask[head] = 0
            index = torch.arange(len(mask.view(-1)))[mask.view(-1).contiguous().eq(1)].long()
            return heads, index

        _tpu.find_pruneable_heads_and_indices = _find_pruneable_heads_and_indices

    if not hasattr(_tpu, "prune_linear_layer"):
        def _prune_linear_layer(layer: Any, index: Any, dim: int = 0) -> Any:
            return layer

        _tpu.prune_linear_layer = _prune_linear_layer


def load_pipeline(model_id: str, system: dict[str, Any], tuning: dict[str, Any]) -> Any:
    import inspect
    import torch

    _ensure_hunyuan_foley_compat()
    try:
        import hunyuanvideo_foley
        from hunyuanvideo_foley.utils.model_utils import load_model
    except ImportError as exc:
        if exc.name == "hunyuanvideo_foley":
            raise RuntimeError(
                "HunyuanVideo-Foley requires the `hunyuanvideo_foley` Python package. "
                "Open Settings -> Runtime Dependencies and click Install / Update Dependencies."
            ) from exc
        raise RuntimeError(
            f"HunyuanVideo-Foley is missing a runtime dependency ({exc}). "
            "Open Settings -> Runtime Dependencies and click Install / Update Dependencies to install it."
        ) from exc

    device_str = pick_device(torch, system)
    device = torch.device(device_str)
    dtype = pick_dtype(torch, system, device_str)
    configure_torch_runtime(torch, system, device_str)

    from huggingface_hub import snapshot_download

    local_dir = snapshot_download(model_id)
    config_path = _resolve_config_path(local_dir, getattr(hunyuanvideo_foley, "__file__", None))
    offload_mode = str(system.get("offload_mode", "sequential_cpu")).lower()
    enable_offload = device_str == "cuda" and offload_mode != "none"

    sig_params = inspect.signature(load_model).parameters
    if "config_path" in sig_params:
        load_kwargs: dict[str, Any] = {}
        if "enable_offload" in sig_params:
            load_kwargs["enable_offload"] = enable_offload
        model_dict, cfg = load_model(local_dir, config_path, device, **load_kwargs)
    else:
        model_dict, cfg = load_model(local_dir, device=device)
    return {"model_dict": model_dict, "cfg": cfg, "device": device, "dtype": dtype}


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
    import inspect
    import torch

    _ensure_hunyuan_foley_compat()
    from hunyuanvideo_foley.utils.feature_utils import feature_process
    from hunyuanvideo_foley.utils.model_utils import denoise_process

    if is_cancelled():
        raise CancelledError("cancelled before HunyuanVideo-Foley generation")
    if video_path is None or not video_path.is_file():
        raise ValueError("HunyuanVideo-Foley requires a rendered video file as visual conditioning")

    tuning = audio_cfg.get("tuning") or {}
    model_dict = pipe["model_dict"]
    cfg = pipe["cfg"]

    prompt = resolve_audio_prompt_text(item, audio_cfg)
    neg = resolve_audio_negative_prompt(audio_cfg)
    steps = max(1, int(tuning.get("steps") or 30))
    guidance = float(4.5 if tuning.get("guidance_scale") is None else tuning["guidance_scale"])
    seed = int(tuning.get("seed", 42))
    _ = target_audio_duration(audio_cfg, video_meta)

    torch.manual_seed(seed)
    on_progress(1, 3, "Audio (HunyuanVideo-Foley) extracting SigLIP-2 & text features...")
    feat_kwargs: dict[str, Any] = {}
    if neg and "neg_prompt" in inspect.signature(feature_process).parameters:
        feat_kwargs["neg_prompt"] = neg
    visual_feats, text_feats, audio_len_in_s = feature_process(
        str(video_path), prompt, model_dict, cfg, **feat_kwargs
    )

    if is_cancelled():
        raise CancelledError("cancelled during HunyuanVideo-Foley feature extraction")

    on_progress(2, 3, f"Audio (HunyuanVideo-Foley) denoising ({steps} steps)...")
    denoise_kwargs: dict[str, Any] = {
        "guidance_scale": guidance,
        "num_inference_steps": steps,
    }
    if neg and "negative_prompt" in inspect.signature(denoise_process).parameters:
        denoise_kwargs["negative_prompt"] = neg
    with torch.inference_mode():
        audio_out, sample_rate = denoise_process(
            visual_feats,
            text_feats,
            audio_len_in_s,
            model_dict,
            cfg,
            **denoise_kwargs,
        )

    if is_cancelled():
        raise CancelledError("cancelled after HunyuanVideo-Foley generation")

    on_progress(3, 3, "Audio (HunyuanVideo-Foley) encoding 48 kHz WAV...")
    return save_wav(out_wav_path, audio_out, int(sample_rate or 48000))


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
