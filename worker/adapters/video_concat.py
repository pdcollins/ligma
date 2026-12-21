"""Lossless ffmpeg video concatenation adapter for chaining rendered video bridges."""

from __future__ import annotations

import shutil
import os
import subprocess
from pathlib import Path
from typing import Any, Callable

from ..common import (
    CancelledError,
    atomic_temp_path,
    inputs_by_role,
    probe_video_metadata,
    resolve_ffmpeg_bin,
)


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
    ffmpeg_bin = resolve_ffmpeg_bin()
    on_progress(1, 2, f"Concatenating {len(clips)} clips with ffmpeg...")

    audio_flags = [probe_video_metadata(c).get("has_audio", False) for c in clips]
    all_same_audio = len(set(audio_flags)) <= 1

    tmp_out = atomic_temp_path(out_path, "concattmp")
    try:
        if all_same_audio:
            concat_list = out_path.with_name(f".{out_path.stem}.concat.txt")
            try:
                with open(concat_list, "w", encoding="utf-8") as fh:
                    for clip in clips:
                        escaped = clip.resolve().as_posix().replace("'", "'\\''")
                        fh.write(f"file '{escaped}'\n")
                proc = subprocess.run(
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
                        "-movflags",
                        "+faststart",
                        str(tmp_out),
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"ffmpeg concat failed (exit {proc.returncode}): {proc.stderr.strip()}"
                    )
            finally:
                try:
                    if concat_list.exists():
                        concat_list.unlink()
                except OSError:
                    pass
        else:
            # Mixed silent and audio-bearing clips: synthesize silent audio for silent clips so
            # audio tracks from audio-bearing clips are preserved cleanly across the concatenation.
            cmd: list[str] = [ffmpeg_bin, "-y"]
            filter_parts: list[str] = []
            concat_inputs: list[str] = []
            for idx, (clip, has_aud) in enumerate(zip(clips, audio_flags)):
                cmd += ["-i", str(clip)]
                if has_aud:
                    filter_parts.append(
                        f"[{idx}:a]aformat=sample_rates=44100:channel_layouts=stereo[a{idx}]"
                    )
                else:
                    dur = max(0.1, float(probe_video_metadata(clip).get("duration_s") or 1.0))
                    filter_parts.append(
                        f"anullsrc=channel_layout=stereo:sample_rate=44100,atrim=0:{dur:.3f}[a{idx}]"
                    )
                concat_inputs.append(f"[{idx}:v][a{idx}]")
            filter_parts.append(
                f"{''.join(concat_inputs)}concat=n={len(clips)}:v=1:a=1[vout][aout]"
            )
            cmd += [
                "-filter_complex",
                ";".join(filter_parts),
                "-map",
                "[vout]",
                "-map",
                "[aout]",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(tmp_out),
            ]
            proc = subprocess.run(
                cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"ffmpeg mixed-audio concat failed (exit {proc.returncode}): {proc.stderr.strip()}"
                )
        os.replace(tmp_out, out_path)
    except Exception:
        try:
            if tmp_out.exists():
                tmp_out.unlink()
        except OSError:
            pass
        raise

    on_progress(2, 2, "Concatenation complete")
    return out_path
