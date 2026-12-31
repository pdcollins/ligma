"""Adapter for MiniMaxAI/MiniMax-H3 (omni-modal synchronized Video + 32 kHz stereo Audio)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from ..common import (
    CancelledError,
    apply_vae_memory_opts,
    atomic_temp_path,
    attach_stage_status_hooks,
    attach_transformer_step_hooks,
    cleanup_gpu,
    configure_torch_runtime,
    detect_host_ram_bytes,
    emit_active_status,
    enable_mps_staged_offload,
    export_to_video_atomic,
    inputs_by_role,
    is_cuda_device,
    load_image_or_video_frame,
    maybe_load_lora,
    mux_video_and_audio,
    opt_int,
    pick_device,
    pick_dtype,
    release_pipeline_hooks,
    resolve_audio_prompt_text,
    resolve_prompt_text,
    run_modular_pipeline_staged,
    save_wav,
    should_use_disk_staged_unload,
    target_audio_duration,
    to_uint8_pil,
    trim_audio_leading_frame,
)

MINIMAX_H3_FPS = 24
MINIMAX_H3_MIN_FRAMES = 124  # 17*7 + 5 (~5.17s)
MINIMAX_H3_MAX_FRAMES = 362  # 17*21 + 5 (~15.08s)


def snap_minimax_frames(requested: int) -> int:
    """Snaps frame count to MiniMax-H3's `17*n + 5` grid within `[124, 362]`."""
    clamped = max(MINIMAX_H3_MIN_FRAMES, min(MINIMAX_H3_MAX_FRAMES, int(requested)))
    n = round((clamped - 5) / 17)
    snapped = n * 17 + 5
    return max(MINIMAX_H3_MIN_FRAMES, min(MINIMAX_H3_MAX_FRAMES, snapped))


def _snap_32(val: int, default: int) -> int:
    v = int(val) if val and val > 0 else default
    return max(32, ((v + 16) // 32) * 32)


def _select_workflow(
    has_first: bool,
    has_last: bool,
    has_refs: bool,
) -> str:
    if has_refs:
        return "ref2va"
    if has_first or has_last:
        return "fl2va"
    return "t2va"


class _MiniMaxH3Handle:
    """Lazy workflow-partitioned handle for MiniMax-H3 (62.1 GB Qwen3-VL + 61.7 GB DiT + 9.7 GB VAE).

    When staged load/unload is active (default on Apple Silicon MPS, `StagedUnload`, or any host
    with < 180 GiB RAM), `ModularPipeline` is initialized with zero heavy weights resident and
    executed stage-by-stage via `run_modular_pipeline_staged(...)` (`text_encoder` -> unload ->
    `vae_encoder` -> unload -> `transformer`/`transformer_ref` -> unload -> `decode`), keeping
    peak memory at ~70–77 GB instead of ~134 GB simultaneous.
    """

    def __init__(self, model_id: str, system: dict[str, Any], tuning: dict[str, Any]) -> None:
        self.model_id = model_id
        self.system = dict(system)
        self.tuning = dict(tuning)
        self.workflow: str | None = None
        self.pipe: Any = None
        self.staged: bool = False
        self.device: str = "cpu"
        self.dtype: Any = None

    def _should_stage(self, device: str) -> bool:
        if should_use_disk_staged_unload(self.system, device, model_id=self.model_id):
            return True
        if bool(self.system.get("precompute_and_unload_text_encoder", True)):
            ram_bytes = detect_host_ram_bytes()
            # Combined MiniMax-H3 weights are ~129-134 GB BF16; stage on any host < 180 GiB RAM.
            if ram_bytes == 0 or ram_bytes < 180 * 1024**3:
                return True
        return False

    def get_pipe(self, workflow: str) -> Any:
        if self.pipe is not None and self.workflow == workflow:
            return self.pipe
        if self.pipe is not None:
            self.unload()

        import torch
        from diffusers import ComponentsManager, ModularPipeline

        device = pick_device(torch, self.system)
        dtype = pick_dtype(torch, self.system, device)
        configure_torch_runtime(torch, self.system, device)
        self.device = device
        self.dtype = dtype

        use_staged = self._should_stage(device)
        mode = str(self.system.get("offload_mode", "sequential_cpu")).lower()
        load_kwargs: dict[str, Any] = {"workflow": workflow}
        use_auto_offload = (not use_staged) and is_cuda_device(device) and mode != "none"
        use_mps_offload = (not use_staged) and device == "mps" and mode != "none"
        if use_auto_offload:
            cm = ComponentsManager()
            cm.enable_auto_cpu_offload(device=device)
            load_kwargs["components_manager"] = cm

        emit_active_status(
            f"Preparing staged MiniMax-H3 ({workflow}) pipeline..."
            if use_staged
            else f"Loading MiniMax-H3 ({workflow}) components..."
        )
        pipe = ModularPipeline.from_pretrained(self.model_id, **load_kwargs)
        has_modular_blocks = hasattr(pipe, "_blocks") and hasattr(pipe._blocks, "sub_blocks")
        if use_staged and has_modular_blocks:
            self.pipe = pipe
            self.workflow = workflow
            self.staged = True
            return pipe

        pipe.load_components(dtype=dtype)
        maybe_load_lora(pipe, self.tuning, self.system)
        if use_mps_offload:
            emit_active_status(f"Configuring MPS staged offload for MiniMax-H3 ({workflow})...")
            enable_mps_staged_offload(pipe, torch, target_device=device, system=self.system)
        elif not use_auto_offload and hasattr(pipe, "to"):
            emit_active_status(f"Moving MiniMax-H3 ({workflow}) to {device}...")
            pipe.to(device)
        apply_vae_memory_opts(pipe, self.system)
        self.pipe = pipe
        self.workflow = workflow
        self.staged = False
        return pipe

    def unload(self) -> None:
        if self.pipe is not None:
            release_pipeline_hooks(self.pipe)
            del self.pipe
            self.pipe = None
            self.workflow = None
            self.staged = False
            cleanup_gpu()


def load_pipeline(model_id: str, system: dict[str, Any], tuning: dict[str, Any]) -> Any:
    return _MiniMaxH3Handle(model_id, system, tuning)


def _extract_audio_waveform(audio_obj: Any, sample_rate: int, trim_duration_s: float | None = None) -> Any:
    import numpy as np

    if hasattr(audio_obj, "detach"):
        arr = audio_obj.detach().float().cpu().numpy()
    else:
        arr = np.asarray(audio_obj, dtype=np.float32)

    # MiniMax-H3 audio decode returns shape (1, 2, num_samples) or (2, num_samples).
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim == 2 and arr.shape[0] <= 2 and arr.shape[1] > arr.shape[0]:
        # (channels, samples) -> (samples, channels) for soundfile
        arr = arr.T
    if trim_duration_s is not None and trim_duration_s > 0.0 and sample_rate > 0:
        max_samples = max(1, int(round(trim_duration_s * sample_rate)))
        if arr.shape[0] > max_samples:
            arr = arr[:max_samples]
    return arr


def _build_ref2va_references(
    project_root: Path,
    resolved_inputs: list[dict[str, Any]],
) -> list[Any]:
    from diffusers.modular_pipelines.minimax_h3 import (
        MiniMaxH3AudioReference,
        MiniMaxH3ImageReference,
        MiniMaxH3VideoReference,
    )

    refs: list[Any] = []
    img_count = 0
    vid_count = 0
    aud_count = 0

    for entry in resolved_inputs:
        role = str(entry.get("role", "reference")).lower()
        if role == "lora":
            continue
        path = project_root / str(entry["path"])
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if role == "audio_reference" or suffix in {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}:
            if aud_count < 3:
                refs.append(MiniMaxH3AudioReference.from_file(str(path)))
                aud_count += 1
        elif role == "video_clip" or suffix in {".mp4", ".mov", ".webm", ".mkv"}:
            if vid_count < 3:
                refs.append(MiniMaxH3VideoReference.from_file(str(path)))
                vid_count += 1
        else:
            if img_count < 9:
                refs.append(MiniMaxH3ImageReference.from_file(str(path)))
                img_count += 1
        if len(refs) >= 12:
            break
    return refs


def run_item(
    pipe: Any,
    project_root: Path,
    item: dict[str, Any],
    resolved_inputs: list[dict[str, Any]],
    system: dict[str, Any],
    is_cancelled: Callable[[], bool],
    on_progress: Callable[[int, int, str], None],
) -> Path:
    import torch
    from diffusers.utils import export_to_video

    if is_cancelled():
        raise CancelledError("cancelled before MiniMax-H3 generation")

    tuning = item.get("tuning", {})
    prompt = resolve_prompt_text(project_root, item)
    width = _snap_32(opt_int(tuning, "width", 1024), 1024)
    height = _snap_32(opt_int(tuning, "height", 576), 576)
    num_frames = snap_minimax_frames(opt_int(tuning, "num_frames", MINIMAX_H3_MIN_FRAMES))
    steps = opt_int(tuning, "steps", 50)
    seed = opt_int(tuning, "seed", 42)

    first_paths = inputs_by_role(project_root, resolved_inputs, "first_frame")
    last_paths = inputs_by_role(project_root, resolved_inputs, "last_frame")
    other_refs = [
        e
        for e in resolved_inputs
        if str(e.get("role", "reference")).lower() not in {"first_frame", "last_frame", "lora"}
    ]

    workflow = _select_workflow(
        has_first=bool(first_paths),
        has_last=bool(last_paths),
        has_refs=bool(other_refs),
    )
    on_progress(0, steps, f"MiniMax-H3 ({workflow}) preparing...")
    active_pipe = pipe.get_pipe(workflow) if isinstance(pipe, _MiniMaxH3Handle) else pipe
    on_progress(0, steps, f"MiniMax-H3 ({workflow}) running ({steps} steps)...")

    gen = torch.Generator("cpu").manual_seed(seed)
    call_kwargs: dict[str, Any] = {
        "prompt": prompt,
        "height": height,
        "width": width,
        "num_frames": num_frames,
        "num_inference_steps": steps,
        "generator": gen,
        "output": ["videos", "audio", "sampling_rate"],
    }

    if workflow == "ref2va":
        refs = _build_ref2va_references(project_root, other_refs)
        if refs:
            call_kwargs["references"] = refs
    elif workflow == "fl2va":
        if first_paths:
            call_kwargs["image"] = load_image_or_video_frame(first_paths[0], which="last")
        if last_paths:
            call_kwargs["last_image"] = load_image_or_video_frame(last_paths[0], which="first")

    is_staged = isinstance(pipe, _MiniMaxH3Handle) and pipe.staged
    if is_staged:
        staged_kwargs = dict(call_kwargs)
        out_keys = staged_kwargs.pop("output", ["videos", "audio", "sampling_rate"])
        out = run_modular_pipeline_staged(
            active_pipe,
            staged_kwargs,
            device=pipe.device,
            dtype=pipe.dtype,
            system=system,
            tuning=tuning,
            output=out_keys,
            on_before_denoise=lambda p: attach_transformer_step_hooks(
                p,
                steps,
                f"MiniMax-H3 ({workflow})",
                on_progress,
                is_cancelled,
                torch,
            ),
            is_cancelled=is_cancelled,
        )
    else:
        stage_handles = attach_stage_status_hooks(
            active_pipe,
            lambda kind, msg: on_progress(steps, steps, msg)
            if kind == "progress"
            else emit_active_status(msg),
        )
        step_handles = attach_transformer_step_hooks(
            active_pipe,
            steps,
            f"MiniMax-H3 ({workflow})",
            on_progress,
            is_cancelled,
            torch,
        )
        try:
            with torch.inference_mode():
                out = active_pipe(**call_kwargs)
        finally:
            for sh in step_handles + stage_handles:
                try:
                    sh.remove()
                except Exception:
                    pass

    if is_cancelled():
        raise CancelledError("cancelled after MiniMax-H3 generation")

    on_progress(steps, steps, f"MiniMax-H3 ({workflow}) decoding...")
    videos = out["videos"] if isinstance(out, dict) else getattr(out, "videos", None)
    audio = out["audio"] if isinstance(out, dict) else getattr(out, "audio", None)
    sr = int(
        (out["sampling_rate"] if isinstance(out, dict) else getattr(out, "sampling_rate", 32000))
        or 32000
    )

    raw_frames = videos[0]
    frames = [to_uint8_pil(f) for f in raw_frames]
    drop_first = bool(tuning.get("drop_first_frame", False))
    if drop_first and len(frames) > 1:
        frames = frames[1:]

    out_path = project_root / str(item["output_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if audio is not None:
        on_progress(steps, steps, f"Encoding & muxing MiniMax-H3 MP4 ({len(frames)} frames)...")
        tmp_vid = atomic_temp_path(out_path, "h3_vid").with_suffix(".mp4")
        tmp_wav = atomic_temp_path(out_path, "h3_aud").with_suffix(".wav")
        try:
            export_to_video(frames, str(tmp_vid), fps=MINIMAX_H3_FPS)
            wav_arr = _extract_audio_waveform(audio, sr)
            if drop_first:
                wav_arr = trim_audio_leading_frame(wav_arr, sr, MINIMAX_H3_FPS)
            save_wav(tmp_wav, wav_arr, sr)
            mux_video_and_audio(
                video_path=tmp_vid,
                audio_path=tmp_wav,
                out_path=out_path,
                mix_mode="replace",
                gain_db=0.0,
                video_has_audio=False,
            )
            return out_path
        finally:
            for p in (tmp_vid, tmp_wav):
                try:
                    if p.exists():
                        p.unlink()
                except OSError:
                    pass

    on_progress(steps, steps, f"Encoding MiniMax-H3 MP4 ({len(frames)} frames)...")
    export_to_video_atomic(frames, out_path, fps=MINIMAX_H3_FPS)
    return out_path


def run_audio(
    pipe: Any,
    project_root: Path,
    item: dict[str, Any],
    audio_cfg: dict[str, Any],
    video_path: Path,
    video_meta: dict[str, Any],
    audio_resolved_inputs: list[dict[str, Any]],
    system: dict[str, Any],
    is_cancelled: Callable[[], bool],
    on_progress: Callable[[int, int, str], None],
    out_wav_path: Path,
) -> Path:
    """Runs MiniMax-H3 `ref2va` conditioned on the rendered video and extracts 32 kHz stereo audio."""
    import torch
    from diffusers.modular_pipelines.minimax_h3 import (
        MiniMaxH3AudioReference,
        MiniMaxH3VideoReference,
    )

    if is_cancelled():
        raise CancelledError("cancelled before MiniMax-H3 audio generation")

    audio_tuning = dict(audio_cfg.get("tuning") or {})
    prompt = resolve_audio_prompt_text(item, audio_cfg, project_root=project_root)
    if not prompt:
        prompt = resolve_prompt_text(project_root, item)

    duration_s = min(15.0, target_audio_duration(audio_cfg, video_meta))
    num_frames = snap_minimax_frames(int(round(duration_s * MINIMAX_H3_FPS)))
    steps = opt_int(audio_tuning, "steps", 50)
    seed = opt_int(audio_tuning, "seed", 42)

    references: list[Any] = [MiniMaxH3VideoReference.from_file(str(video_path))]
    aud_refs = inputs_by_role(project_root, audio_resolved_inputs, "audio_reference")
    for ap in aud_refs[:3]:
        if ap.is_file():
            references.append(MiniMaxH3AudioReference.from_file(str(ap)))

    on_progress(0, steps, "MiniMax-H3 (ref2va audio) generating...")
    active_pipe = pipe.get_pipe("ref2va") if isinstance(pipe, _MiniMaxH3Handle) else pipe

    gen = torch.Generator("cpu").manual_seed(seed)
    is_staged = isinstance(pipe, _MiniMaxH3Handle) and pipe.staged
    if is_staged:
        out = run_modular_pipeline_staged(
            active_pipe,
            {
                "prompt": prompt,
                "references": references,
                "height": 448,
                "width": 768,
                "num_frames": num_frames,
                "num_inference_steps": steps,
                "generator": gen,
            },
            device=pipe.device,
            dtype=pipe.dtype,
            system=system,
            tuning=audio_tuning,
            output=["audio", "sampling_rate"],
            skip_blocks={"decode.video"},
            on_before_denoise=lambda p: attach_transformer_step_hooks(
                p,
                steps,
                "MiniMax-H3 (ref2va audio)",
                on_progress,
                is_cancelled,
                torch,
            ),
            is_cancelled=is_cancelled,
        )
    else:
        stage_handles = attach_stage_status_hooks(
            active_pipe,
            lambda kind, msg: on_progress(steps, steps, msg)
            if kind == "progress"
            else emit_active_status(msg),
        )
        step_handles = attach_transformer_step_hooks(
            active_pipe,
            steps,
            "MiniMax-H3 (ref2va audio)",
            on_progress,
            is_cancelled,
            torch,
        )
        try:
            with torch.inference_mode():
                out = active_pipe(
                    prompt=prompt,
                    references=references,
                    height=448,
                    width=768,
                    num_frames=num_frames,
                    num_inference_steps=steps,
                    generator=gen,
                    output=["audio", "sampling_rate"],
                )
        finally:
            for sh in step_handles + stage_handles:
                try:
                    sh.remove()
                except Exception:
                    pass

    if is_cancelled():
        raise CancelledError("cancelled after MiniMax-H3 audio generation")

    audio = out["audio"] if isinstance(out, dict) else getattr(out, "audio", None)
    sr = int(
        (out["sampling_rate"] if isinstance(out, dict) else getattr(out, "sampling_rate", 32000))
        or 32000
    )
    if audio is None:
        raise RuntimeError("MiniMax-H3 did not return an audio waveform")

    wav_arr = _extract_audio_waveform(audio, sr, trim_duration_s=duration_s)
    on_progress(steps, steps, "MiniMax-H3 audio complete")
    return save_wav(out_wav_path, wav_arr, sr)
