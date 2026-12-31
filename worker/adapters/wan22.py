"""Adapter for Wan 2.2 TI2V-5B / I2V-A14B / T2V-A14B (Diffusers & GGUF: T2V, I2V, and FLF2V bridges)."""

from __future__ import annotations

import gc
import os
import re
import sys
from pathlib import Path
from typing import Any, Callable

from ..common import (
    CancelledError,
    apply_vae_memory_opts,
    configure_torch_runtime,
    emit_active_status,
    enable_mps_staged_offload,
    export_to_video_atomic,
    inputs_by_role,
    is_cuda_device,
    load_image_or_video_frame,
    maybe_load_lora,
    opt_float,
    opt_int,
    pick_device,
    pick_dtype,
    resolve_prompt_text,
    should_use_disk_staged_unload,
    staged_from_pretrained,
    switch_pipeline_class,
    to_uint8_pil,
)
from ..mlx_runtime import (
    MlxPipelineHandle,
    load_mlx_video_pipeline,
    run_mlx_video,
    should_use_mlx,
)

_HIGH_EXPERT_RE = re.compile(r"(?:^|[/\\._-])(high[\s_-]*noise|high)(?:[/\\._-]|$)")
_LOW_EXPERT_RE = re.compile(r"(?:^|[/\\._-])(low[\s_-]*noise|low)(?:[/\\._-]|$)")
_QUANT_RE = re.compile(
    r"(?:^|[_.-])((?:ud[_-])?(?:iq[1-4](?:_[a-z0-9]+)?|q[2-8](?:_[01k](?:_[sml])?)?|f(?:p)?16|bf16|f32))(?:[_.-]|$)"
)
_QUANT_PREF = ("q4_k_m", "q5_k_m", "q6_k", "q8_0", "q4_0", "q5_0", "q3_k_m")


def _is_i2v_only_repo(model_id: str) -> bool:
    lower = model_id.lower()
    return ("i2v" in lower or "flf2v" in lower) and "ti2v" not in lower


def _is_dual_moe_wan(model_id: str) -> bool:
    lower = model_id.lower()
    return "a14b" in lower or (("wan2.2" in lower or "wan2_2" in lower) and "14b" in lower)


def _default_wan_base_repo(model_id: str) -> str:
    lower = model_id.lower()
    if "ti2v" in lower or "5b" in lower:
        return "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    is_wan21 = "2.1" in lower or "2_1" in lower
    if is_wan21:
        if "1.3b" in lower or "1_3b" in lower:
            return "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
        if "flf2v" in lower:
            return "Wan-AI/Wan2.1-FLF2V-14B-720P-Diffusers"
        if "i2v" in lower:
            return (
                "Wan-AI/Wan2.1-I2V-14B-720P-Diffusers"
                if "720" in lower
                else "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers"
            )
        return "Wan-AI/Wan2.1-T2V-14B-Diffusers"
    if "t2v" in lower and "ti2v" not in lower:
        return "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
    if _is_i2v_only_repo(model_id) or _is_dual_moe_wan(model_id):
        return "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
    return "Wan-AI/Wan2.2-TI2V-5B-Diffusers"


def _classify_wan_expert(path_str: str) -> str | None:
    norm = path_str.replace("\\", "/").lower()
    if _HIGH_EXPERT_RE.search(norm):
        return "high"
    if _LOW_EXPERT_RE.search(norm):
        return "low"
    return None


def _extract_quant_token(path_str: str) -> str | None:
    stem = Path(path_str).stem.lower()
    m = _QUANT_RE.search(stem)
    if not m:
        return None
    return m.group(1).replace("-", "_")


def _quant_rank(path_str: str) -> tuple[int, str]:
    q = _extract_quant_token(path_str) or ""
    base_q = q[3:] if q.startswith("ud_") else q
    try:
        idx = _QUANT_PREF.index(base_q)
    except ValueError:
        idx = len(_QUANT_PREF)
    return (idx, path_str.lower())


def _is_wan_transformer_gguf(path: Path) -> bool:
    name = path.name.lower()
    if not name.endswith(".gguf"):
        return False
    return not any(tok in name for tok in ("mmproj", "umt5", "t5_xxl", "t5-xxl", "vae", "clip"))


def _collect_wan_gguf_candidates(model_id: str, gguf_file: str | None) -> list[Path]:
    seen: set[Path] = set()
    candidates: list[Path] = []

    def add_path(p: Path) -> None:
        if p.is_file() and _is_wan_transformer_gguf(p):
            resolved = p.resolve()
            if resolved not in seen:
                seen.add(resolved)
                candidates.append(p)

    if gguf_file:
        direct = Path(str(gguf_file))
        if direct.is_file():
            add_path(direct)
            # Also scan sibling files / sibling expert directory (`HighNoise` <-> `LowNoise`)
            # so selecting a single local GGUF file automatically pairs with its partner expert.
            parent = direct.parent
            search_root = parent.parent if _classify_wan_expert(parent.name) is not None else parent
            if search_root.is_dir():
                for p in sorted(search_root.rglob("*.gguf")):
                    add_path(p)

    hf_home = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface"))
    snap_root = hf_home / "hub" / f"models--{model_id.replace('/', '--')}" / "snapshots"
    if snap_root.is_dir():
        for snap in sorted(snap_root.iterdir()):
            if not snap.is_dir():
                continue
            for p in sorted(snap.rglob("*.gguf")):
                add_path(p)

    return candidates


def _match_selected_candidate(candidates: list[Path], gguf_file: str) -> Path | None:
    wanted_norm = str(gguf_file).replace("\\", "/").lstrip("./")
    wanted_lower = wanted_norm.lower()
    wanted_name = Path(wanted_norm).name.lower()

    direct = Path(str(gguf_file))
    if direct.is_file():
        direct_res = direct.resolve()
        for c in candidates:
            if c.resolve() == direct_res:
                return c
        return direct

    for c in candidates:
        c_norm = str(c).replace("\\", "/").lower()
        if c_norm.endswith("/" + wanted_lower) or c_norm == wanted_lower:
            return c
    for c in candidates:
        if c.name.lower() == wanted_name:
            return c
    return None


def resolve_wan_gguf_sources(
    model_id: str,
    gguf_file: str | None,
) -> tuple[str | None, str | None, str]:
    """Resolves `(transformer_gguf, transformer_2_gguf, base_diffusers_repo)` for Wan 2.2 / 2.1.

    For dual-expert MoE checkpoints (`Wan2.2-I2V-A14B-GGUF`, `Wan2.2-T2V-A14B-GGUF`), resolves
    and pairs both the High-Noise (`transformer`) and Low-Noise (`transformer_2`) `.gguf` files.
    For single-transformer checkpoints (`Wan2.2-TI2V-5B-GGUF`, `Wan2.1-*-GGUF`), returns
    `(transformer_gguf, None, base_repo)`.
    """
    lower = model_id.lower()
    is_gguf_repo = "gguf" in lower
    base_repo = _default_wan_base_repo(model_id) if is_gguf_repo else model_id

    if not gguf_file and not is_gguf_repo:
        return None, None, base_repo

    candidates = _collect_wan_gguf_candidates(model_id, gguf_file)
    high_files = [p for p in candidates if _classify_wan_expert(str(p)) == "high"]
    low_files = [p for p in candidates if _classify_wan_expert(str(p)) == "low"]
    is_dual = _is_dual_moe_wan(model_id) or (bool(high_files) and bool(low_files))

    if is_dual:
        high_pick: Path | None = None
        low_pick: Path | None = None

        if gguf_file:
            selected = _match_selected_candidate(candidates, str(gguf_file))
            if selected is not None:
                role = _classify_wan_expert(str(selected))
                sel_quant = _extract_quant_token(str(selected))
                if role == "low":
                    low_pick = selected
                    same_q = [p for p in high_files if sel_quant and _extract_quant_token(str(p)) == sel_quant]
                    pool = same_q or high_files
                    if pool:
                        high_pick = sorted(pool, key=lambda p: _quant_rank(str(p)))[0]
                else:
                    high_pick = selected
                    same_q = [p for p in low_files if sel_quant and _extract_quant_token(str(p)) == sel_quant]
                    pool = same_q or low_files
                    if pool:
                        low_pick = sorted(pool, key=lambda p: _quant_rank(str(p)))[0]

        if high_pick is None and low_pick is None:
            # Prefer a matching quantization pair (Q4_K_M -> Q5_K_M -> Q6_K -> Q8_0 -> ...).
            by_quant_high: dict[str, list[Path]] = {}
            for p in high_files:
                q = _extract_quant_token(str(p)) or ""
                by_quant_high.setdefault(q, []).append(p)
            by_quant_low: dict[str, list[Path]] = {}
            for p in low_files:
                q = _extract_quant_token(str(p)) or ""
                by_quant_low.setdefault(q, []).append(p)

            paired_quants = sorted(
                (q for q in by_quant_high if q in by_quant_low and q),
                key=lambda q: _quant_rank(f"model-{q}.gguf"),
            )
            if paired_quants:
                best_q = paired_quants[0]
                high_pick = sorted(by_quant_high[best_q], key=lambda p: str(p).lower())[0]
                low_pick = sorted(by_quant_low[best_q], key=lambda p: str(p).lower())[0]
            else:
                if high_files:
                    high_pick = sorted(high_files, key=lambda p: _quant_rank(str(p)))[0]
                if low_files:
                    low_pick = sorted(low_files, key=lambda p: _quant_rank(str(p)))[0]

        if high_pick is None or low_pick is None:
            missing = (
                "High-Noise and Low-Noise"
                if (high_pick is None and low_pick is None)
                else ("High-Noise" if high_pick is None else "Low-Noise")
            )
            raise RuntimeError(
                f"Wan 2.2 A14B MoE GGUF requires BOTH High-Noise and Low-Noise expert `.gguf` files, "
                f"but the {missing} expert was not found in `{model_id}`. "
                f"Download a paired High + Low Noise quant in the Hugging Face drawer."
            )

        return str(high_pick), str(low_pick), base_repo

    # Single-transformer Wan GGUF (e.g. Wan2.2-TI2V-5B-GGUF or Wan2.1-*-GGUF)
    if gguf_file:
        selected = _match_selected_candidate(candidates, str(gguf_file))
        if selected is not None:
            return str(selected), None, base_repo
        try:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(repo_id=model_id, filename=str(gguf_file))
            return str(downloaded), None, base_repo
        except Exception:
            return str(gguf_file), None, base_repo

    if candidates:
        best = sorted(candidates, key=lambda p: _quant_rank(str(p)))[0]
        return str(best), None, base_repo

    raise RuntimeError(
        f"No transformer `.gguf` file was found in cached Hugging Face repo `{model_id}`. "
        f"Download a GGUF quant in the Hugging Face drawer or select a Diffusers checkpoint."
    )


def load_pipeline(model_id: str, system: dict[str, Any], tuning: dict[str, Any]) -> Any:
    if should_use_mlx(model_id, system, tuning=tuning, require_mlx_repo=True):
        return load_mlx_video_pipeline("wan22", model_id, system, tuning)
    try:
        import ftfy as _ftfy  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Wan 2.2 requires the 'ftfy' Python package for prompt preprocessing, "
            "but it is not installed in the active Python environment. "
            "Install it via Settings -> Runtime Dependencies -> Install Required Dependencies "
            "(or run `.venv/bin/pip install ftfy`)."
        ) from exc

    import torch
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanPipeline
    from diffusers.hooks import apply_group_offloading
    from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
    from transformers import UMT5EncoderModel

    device = pick_device(torch, system)
    dtype = pick_dtype(torch, system, device)
    configure_torch_runtime(torch, system, device)

    high_gguf, low_gguf, base_repo = resolve_wan_gguf_sources(model_id, tuning.get("gguf_file"))

    pipe_extra: dict[str, Any] = {}
    if high_gguf:
        try:
            import gguf as _gguf  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "Loading Wan 2.2 GGUF checkpoints requires the 'gguf' Python package. "
                "Install it via Settings -> Runtime Dependencies (or run `.venv/bin/pip install gguf`)."
            ) from exc

        from diffusers import GGUFQuantizationConfig, WanTransformer3DModel

        quant_cfg = GGUFQuantizationConfig(compute_dtype=dtype)
        pipe_extra["transformer"] = WanTransformer3DModel.from_single_file(
            high_gguf,
            quantization_config=quant_cfg,
            torch_dtype=dtype,
            config=base_repo,
            subfolder="transformer",
        )
        gc.collect()
        if low_gguf:
            pipe_extra["transformer_2"] = WanTransformer3DModel.from_single_file(
                low_gguf,
                quantization_config=quant_cfg,
                torch_dtype=dtype,
                config=base_repo,
                subfolder="transformer_2",
            )
            gc.collect()

    pipe_cls = WanImageToVideoPipeline if _is_i2v_only_repo(model_id) else WanPipeline
    if should_use_disk_staged_unload(system, device, model_id=base_repo):
        pipe = staged_from_pretrained(
            pipe_cls,
            base_repo,
            device=device,
            dtype=dtype,
            system=system,
            component_dtypes={"vae": torch.float32},
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            **pipe_extra,
        )
    else:
        text_encoder = UMT5EncoderModel.from_pretrained(
            base_repo, subfolder="text_encoder", torch_dtype=dtype, low_cpu_mem_usage=True
        )
        gc.collect()
        vae = AutoencoderKLWan.from_pretrained(
            base_repo, subfolder="vae", torch_dtype=torch.float32, low_cpu_mem_usage=True
        )
        pipe = pipe_cls.from_pretrained(
            base_repo,
            text_encoder=text_encoder,
            vae=vae,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            **pipe_extra,
        )

    scheduler_name = str(tuning.get("scheduler") or "unipc").lower()
    if scheduler_name == "unipc":
        flow_shift = opt_float(tuning, "flow_shift", 3.5)
        pipe.scheduler = UniPCMultistepScheduler.from_config(
            pipe.scheduler.config, flow_shift=flow_shift
        )
    elif scheduler_name == "euler":
        from diffusers import FlowMatchEulerDiscreteScheduler

        flow_shift = opt_float(tuning, "flow_shift", 3.5)
        pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(
            pipe.scheduler.config, shift=flow_shift
        )
    elif scheduler_name == "euler_a":
        from diffusers import EulerAncestralDiscreteScheduler

        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    elif scheduler_name == "dpmpp_2m":
        from diffusers import DPMSolverMultistepScheduler

        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

    maybe_load_lora(pipe, tuning, system)

    offload_mode = str(system.get("offload_mode", "group_leaf")).lower()
    emit_active_status(
        "Configuring Wan 2.2 offload & device staging..."
        if offload_mode != "none"
        else f"Moving Wan 2.2 pipeline to {device}..."
    )
    if is_cuda_device(device) and offload_mode in ("group_leaf", "sequential_cpu"):
        # Always set `low_cpu_mem_usage=True` so Diffusers keeps zero-copy CPU tensor
        # references (`keep_cpu_copies=True`) instead of copying weights back GPU->CPU
        # into fresh malloc'd buffers on every leaf forward (which causes massive glibc
        # heap fragmentation / 2x RSS OOM across reused batch items) or pre-pinning all
        # 30-40 GB of weights upfront when `use_stream=True`.
        offload_kwargs = dict(
            onload_device=torch.device(device),
            offload_device=torch.device("cpu"),
            offload_type="leaf_level",
            non_blocking=bool(system.get("group_offload_non_blocking", True)),
            use_stream=bool(system.get("group_offload_use_stream", False)),
            low_cpu_mem_usage=True,
        )
        try:
            pipe.transformer.enable_group_offload(**offload_kwargs)
            if getattr(pipe, "transformer_2", None) is not None:
                pipe.transformer_2.enable_group_offload(**offload_kwargs)
            apply_group_offloading(pipe.text_encoder, **offload_kwargs)
            if getattr(pipe, "image_encoder", None) is not None:
                apply_group_offloading(pipe.image_encoder, **offload_kwargs)
        except TypeError:
            offload_kwargs.pop("low_cpu_mem_usage", None)
            pipe.transformer.enable_group_offload(**offload_kwargs)
            if getattr(pipe, "transformer_2", None) is not None:
                pipe.transformer_2.enable_group_offload(**offload_kwargs)
            apply_group_offloading(pipe.text_encoder, **offload_kwargs)
            if getattr(pipe, "image_encoder", None) is not None:
                apply_group_offloading(pipe.image_encoder, **offload_kwargs)
        pipe.vae.to(device)
    elif is_cuda_device(device) and offload_mode == "staged_unload":
        enable_mps_staged_offload(pipe, torch, target_device=device, system=system)
    elif is_cuda_device(device) and offload_mode == "model_cpu":
        pipe.enable_model_cpu_offload()
    elif (device.lower() == "mps" and offload_mode != "none") or getattr(pipe, "_ligma_staged_specs", None):
        enable_mps_staged_offload(pipe, torch, target_device=device, system=system)
        if hasattr(pipe, "enable_attention_slicing"):
            try:
                pipe.enable_attention_slicing("auto")
            except Exception:
                pass
    else:
        pipe.to(device)

    apply_vae_memory_opts(pipe, system)
    return pipe


def run_item(
    pipe: Any,
    project_root: Path,
    item: dict[str, Any],
    resolved_inputs: list[dict[str, Any]],
    system: dict[str, Any],
    is_cancelled: Callable[[], bool],
    on_progress: Callable[[int, int, str], None],
) -> Path:
    if isinstance(pipe, MlxPipelineHandle):
        return run_mlx_video(pipe, project_root, item, resolved_inputs, system, is_cancelled, on_progress)
    import torch
    from diffusers import WanImageToVideoPipeline, WanPipeline

    tuning = item.get("tuning", {})
    prompt = resolve_prompt_text(project_root, item)
    negative_prompt = str(item.get("negative_prompt", "")).strip()

    width = opt_int(tuning, "width", 704)
    height = opt_int(tuning, "height", 1280)
    num_frames = opt_int(tuning, "num_frames", 121)
    steps = opt_int(tuning, "steps", 30)
    fps = opt_int(tuning, "fps", 24)
    seed = opt_int(tuning, "seed", 42)
    guidance = opt_float(tuning, "guidance_scale", 3.5)

    first_paths = inputs_by_role(project_root, resolved_inputs, "first_frame")
    if not first_paths:
        first_paths = inputs_by_role(project_root, resolved_inputs, "reference")
    last_paths = inputs_by_role(project_root, resolved_inputs, "last_frame")

    if last_paths and not first_paths:
        raise ValueError(
            "Wan 2.2 Last Frame conditioning requires a First Frame (or Reference) image as well."
        )

    call_kwargs: dict[str, Any] = {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "height": height,
        "width": width,
        "num_frames": num_frames,
        "guidance_scale": guidance,
        "num_inference_steps": steps,
        "generator": torch.Generator("cpu").manual_seed(seed),
    }

    if tuning.get("guidance_scale_2") is not None:
        call_kwargs["guidance_scale_2"] = float(tuning["guidance_scale_2"])

    active_pipe = pipe
    if first_paths or last_paths:
        if not isinstance(pipe, WanImageToVideoPipeline):
            active_pipe = switch_pipeline_class(WanImageToVideoPipeline, pipe)
        if first_paths:
            call_kwargs["image"] = load_image_or_video_frame(
                first_paths[0], size=(width, height), which="last"
            )
        if last_paths:
            if getattr(getattr(active_pipe, "config", None), "expand_timesteps", False):
                sys.stderr.write(
                    "[ligma-worker] warning: Wan 2.2 TI2V-5B uses expand_timesteps=True, where "
                    "diffusers currently ignores `last_image` (only First Frame is pinned). "
                    "Use Wan2.2-I2V-A14B (Diffusers or GGUF) for First+Last Frame bridging.\n"
                )
            call_kwargs["last_image"] = load_image_or_video_frame(
                last_paths[0], size=(width, height), which="first"
            )
    else:
        if isinstance(pipe, WanImageToVideoPipeline):
            if _is_i2v_only_repo(str(item.get("model_id", ""))):
                raise ValueError(
                    "This Wan I2V checkpoint requires a First Frame or Reference image input."
                )
            active_pipe = switch_pipeline_class(WanPipeline, pipe)

    def step_cb(_pipe: Any, step_idx: int, _timestep: Any, cb_kwargs: dict[str, Any]) -> dict[str, Any]:
        if is_cancelled():
            raise CancelledError("cancelled during Wan 2.2 denoising")
        on_progress(step_idx + 1, steps, f"Wan 2.2 step {step_idx + 1}/{steps}")
        return cb_kwargs

    call_kwargs["callback_on_step_end"] = step_cb
    call_kwargs["callback_on_step_end_tensor_inputs"] = ["latents"]

    with torch.inference_mode():
        raw_frames = active_pipe(**call_kwargs).frames[0]

    frames = [to_uint8_pil(f) for f in raw_frames]
    del raw_frames
    if tuning.get("drop_first_frame", False) and len(frames) > 1:
        frames = frames[1:]

    out_path = project_root / str(item["output_path"])
    on_progress(steps, steps, f"Encoding MP4 video ({len(frames)} frames @ {fps} fps)...")
    export_to_video_atomic(frames, out_path, fps=fps)
    del frames
    return out_path
