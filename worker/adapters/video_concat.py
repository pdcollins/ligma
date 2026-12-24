"""Video concatenation adapter with lossless stream-copy, FFmpeg `xfade`/`acrossfade`
transitions, AI seam trimming, duplicate bridge-frame dedup, and RIFE optical-flow morphing."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from ..common import inputs_by_role


def load_pipeline(model_id: str, system: dict[str, Any], tuning: dict[str, Any]) -> Any:
    return {"adapter": "video_concat"}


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
        raise ValueError("video_concat requires at least one `video_clip` input")

    tuning = item.get("tuning") if isinstance(item.get("tuning"), dict) else {}
    concat_cfg = dict(tuning.get("concat")) if isinstance(tuning.get("concat"), dict) else {}
    out_path = project_root / str(item["output_path"])

    from ..postprocess.stitch import stitch_video_clips

    return stitch_video_clips(
        clips,
        out_path,
        concat_cfg,
        system=system,
        is_cancelled=is_cancelled,
        on_progress=on_progress,
        job_id=job_id,
        lossless_intermediate=False,
    )
