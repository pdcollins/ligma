"""Adapter for Sony Research MMAudio (`hkchengrex/MMAudio`) Video-to-Audio Foley synthesis."""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from typing import Any, Callable

from ..common import (
    CancelledError,
    configure_torch_runtime,
    opt_int,
    pick_device,
    pick_dtype,
    resolve_audio_negative_prompt,
    resolve_audio_prompt_text,
    resolve_standalone_audio_context,
    save_wav,
    target_audio_duration,
)


def _variant_from_model_id(model_id: str) -> str:
    lower = model_id.lower()
    if "small_16k" in lower or "small-16k" in lower:
        return "small_16k"
    if "small" in lower:
        return "small_44k"
    if "medium" in lower:
        return "medium_44k"
    if "large_44k_v2" in lower or "v2" in lower:
        return "large_44k_v2"
    return "large_44k_v2"


def load_pipeline(model_id: str, system: dict[str, Any], tuning: dict[str, Any]) -> Any:
    import torch

    try:
        from mmaudio.eval_utils import all_model_cfg
        from mmaudio.model.networks import get_my_mmaudio
        from mmaudio.model.utils.features_utils import FeaturesUtils
    except ImportError as exc:
        if exc.name == "mmaudio":
            raise RuntimeError(
                "MMAudio requires the `mmaudio` Python package. Open Settings -> Runtime Dependencies "
                "and click Install / Update Dependencies."
            ) from exc
        raise RuntimeError(
            f"MMAudio is missing a runtime dependency ({exc}). Open Settings -> Runtime Dependencies "
            "and click Install / Update Dependencies to install it."
        ) from exc

    device = pick_device(torch, system)
    dtype = torch.float32 if device == "mps" else pick_dtype(torch, system, device)
    configure_torch_runtime(torch, system, device)

    variant = _variant_from_model_id(model_id)
    base_cfg = all_model_cfg[variant]

    # Store MMAudio weights inside HF cache rather than relative `./weights` in the app CWD,
    # and reuse any weights already cached under `hkchengrex/MMAudio` if available.
    hf_home = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface"))
    cache_root = hf_home / "mmaudio"
    weights_dir = cache_root / "weights"
    ext_dir = cache_root / "ext_weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    ext_dir.mkdir(parents=True, exist_ok=True)

    def _resolve_weight(orig: Path | None, target_dir: Path, hf_subpath: str | None = None) -> Path | None:
        if orig is None:
            return None
        dest = target_dir / orig.name
        if dest.is_file():
            return dest
        if hf_subpath:
            try:
                from huggingface_hub import hf_hub_download

                cached = hf_hub_download(repo_id=model_id, filename=hf_subpath, local_files_only=True)
                if Path(cached).is_file():
                    return Path(cached)
            except Exception:
                pass
        return dest

    model_cfg = dataclasses.replace(
        base_cfg,
        model_path=_resolve_weight(base_cfg.model_path, weights_dir, f"weights/{base_cfg.model_path.name}"),
        vae_path=_resolve_weight(base_cfg.vae_path, ext_dir, f"ext_weights/{base_cfg.vae_path.name}"),
        bigvgan_16k_path=_resolve_weight(
            base_cfg.bigvgan_16k_path,
            ext_dir,
            f"ext_weights/{base_cfg.bigvgan_16k_path.name}" if base_cfg.bigvgan_16k_path else None,
        ),
        synchformer_ckpt=_resolve_weight(
            base_cfg.synchformer_ckpt,
            ext_dir,
            f"ext_weights/{base_cfg.synchformer_ckpt.name}",
        ),
    )
    model_cfg.download_if_needed()

    net = get_my_mmaudio(model_cfg.model_name).to(device, dtype).eval()
    net.load_weights(torch.load(model_cfg.model_path, map_location=device, weights_only=True))

    feature_utils = FeaturesUtils(
        tod_vae_ckpt=model_cfg.vae_path,
        synchformer_ckpt=model_cfg.synchformer_ckpt,
        enable_conditions=True,
        mode=model_cfg.mode,
        bigvgan_vocoder_ckpt=model_cfg.bigvgan_16k_path,
        need_vae_encoder=False,
    ).to(device, dtype).eval()

    return {
        "net": net,
        "feature_utils": feature_utils,
        "model_cfg": model_cfg,
        "device": device,
        "dtype": dtype,
    }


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
    from mmaudio.eval_utils import generate, load_video
    from mmaudio.model.flow_matching import FlowMatching

    if is_cancelled():
        raise CancelledError("cancelled before MMAudio generation")

    tuning = audio_cfg.get("tuning") or {}
    net = pipe["net"]
    feature_utils = pipe["feature_utils"]
    model_cfg = pipe["model_cfg"]
    device = pipe["device"]
    dtype = pipe["dtype"]

    prompt = resolve_audio_prompt_text(item, audio_cfg, project_root=project_root)
    neg = resolve_audio_negative_prompt(audio_cfg)
    duration_s = target_audio_duration(audio_cfg, video_meta)
    steps = max(1, int(tuning.get("steps") or 25))
    cfg_strength = float(4.5 if tuning.get("guidance_scale") is None else tuning["guidance_scale"])
    seed = opt_int(tuning, "seed", 42)

    clip_frames = None
    sync_frames = None
    if video_path is not None and video_path.is_file():
        on_progress(1, 3, "Audio (MMAudio) extracting video frames & sync features...")
        video_info = load_video(video_path, duration_s, load_all_frames=False)
        clip_frames = video_info.clip_frames.unsqueeze(0)
        sync_frames = video_info.sync_frames.unsqueeze(0)
        duration_s = float(video_info.duration_sec)

    if is_cancelled():
        raise CancelledError("cancelled during MMAudio feature extraction")

    seq_cfg = model_cfg.seq_cfg
    seq_cfg.duration = duration_s
    net.update_seq_lengths(seq_cfg.latent_seq_len, seq_cfg.clip_seq_len, seq_cfg.sync_seq_len)

    on_progress(2, 3, f"Audio (MMAudio) running {steps}-step flow matching...")
    fm = FlowMatching(min_sigma=0, inference_mode="euler", num_steps=steps)
    rng = torch.Generator(device=device).manual_seed(seed)

    with torch.inference_mode():
        audios = generate(
            clip_frames,
            sync_frames,
            [prompt],
            negative_text=[neg] if neg else None,
            feature_utils=feature_utils,
            net=net,
            fm=fm,
            rng=rng,
            cfg_strength=cfg_strength,
        )

    if is_cancelled():
        raise CancelledError("cancelled after MMAudio generation")

    on_progress(3, 3, "Audio (MMAudio) encoding WAV...")
    audio_out = audios.float().cpu()[0]
    return save_wav(out_wav_path, audio_out, int(seq_cfg.sampling_rate))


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
