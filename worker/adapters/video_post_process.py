"""Standalone Video Post-Processing adapter (`video_post_process`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from ..common import inputs_by_role

_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}


def load_pipeline(model_id: str, system: dict[str, Any], tuning: dict[str, Any]) -> Any:
    return {"adapter": "video_post_process"}


def run_item(
    pipe: Any,
    project_root: Path,
    item: dict[str, Any],
    resolved_inputs: list[dict[str, Any]],
    system: dict[str, Any],
    is_cancelled: Callable[[], bool],
    on_progress: Callable[[int, int, str], None],
    job_id: int = 0,
) -> Path:
    clips = inputs_by_role(project_root, resolved_inputs, "video_clip")
    if not clips:
        # Also accept any attached video input regardless of role label
        for entry in resolved_inputs:
            cand = project_root / str(entry.get("path", ""))
            if cand.suffix.lower() in _VIDEO_EXTS:
                clips.append(cand)
    if not clips:
        raise ValueError("video_post_process requires an input video clip (`video_clip`)")

    for clip in clips:
        if not clip.is_file():
            raise FileNotFoundError(f"missing input video clip: {clip}")

    tuning = item.get("tuning") if isinstance(item.get("tuning"), dict) else {}
    pp_cfg = tuning.get("post_process") if isinstance(tuning.get("post_process"), dict) else {}
    concat_cfg = tuning.get("concat") if isinstance(tuning.get("concat"), dict) else None
    out_path = project_root / str(item["output_path"])

    from ..postprocess import run_post_process_pipeline

    return run_post_process_pipeline(
        project_root=project_root,
        input_video_path=clips[0],
        input_video_paths=clips,
        concat_cfg=concat_cfg,
        out_path=out_path,
        pp_cfg=pp_cfg,
        system=system,
        is_cancelled=is_cancelled,
        on_progress=on_progress,
        job_id=job_id,
    )
