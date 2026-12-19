"""Lossless ffmpeg video concatenation adapter for chaining rendered video bridges."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable

from ..common import CancelledError, inputs_by_role


def _resolve_ffmpeg_bin() -> str:
    sys_bin = shutil.which("ffmpeg")
    if sys_bin:
        return sys_bin
    try:
        import imageio_ffmpeg

        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        return "ffmpeg"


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
) -> Path:
    clips = inputs_by_role(project_root, resolved_inputs, "video_clip")
    if not clips:
        raise ValueError("video_concat requires at least one `video_clip` input")
    for clip in clips:
        if not clip.is_file():
            raise FileNotFoundError(f"missing input clip: {clip}")

    if is_cancelled():
        raise CancelledError("cancelled before ffmpeg concat")

    out_path = project_root / str(item["output_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    concat_list = out_path.with_suffix(".concat.txt")
    with open(concat_list, "w", encoding="utf-8") as fh:
        for clip in clips:
            escaped = str(clip.resolve()).replace("'", "'\\''")
            fh.write(f"file '{escaped}'\n")

    ffmpeg_bin = _resolve_ffmpeg_bin()
    on_progress(1, 2, f"Concatenating {len(clips)} clips with ffmpeg...")
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c",
            "copy",
            str(out_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    on_progress(2, 2, "Concatenation complete")
    return out_path
