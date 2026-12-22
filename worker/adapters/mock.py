"""Dependency-free deterministic mock adapter for offline tests and UI verification.

Writes a valid minimal RGB PNG (for image items) or synthetic MP4 header stub (for video items)
and verifies that all resolved upstream inputs exist on disk.
"""

from __future__ import annotations

import os
import struct
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Callable

from ..common import CancelledError, opt_int


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def _encode_gradient_png(width: int, height: int, seed: int) -> bytes:
    w = max(8, min(width, 128))
    h = max(8, min(height, 128))
    r0 = (seed * 37 + 48) % 200 + 30
    g0 = (seed * 73 + 80) % 180 + 40
    b0 = (seed * 19 + 140) % 180 + 60
    rows = bytearray()
    for y in range(h):
        rows.append(0)  # filter type 0
        for x in range(w):
            r = (r0 + (x * 120) // w) & 0xFF
            g = (g0 + (y * 120) // h) & 0xFF
            b = (b0 + ((x + y) * 60) // (w + h)) & 0xFF
            rows.extend((r, g, b))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(rows))
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def load_pipeline(model_id: str, system: dict[str, Any], tuning: dict[str, Any]) -> Any:
    return {"adapter": "mock", "model_id": model_id}


def run_item(
    pipe: Any,
    project_root: Path,
    item: dict[str, Any],
    resolved_inputs: list[dict[str, Any]],
    system: dict[str, Any],
    is_cancelled: Callable[[], bool],
    on_progress: Callable[[int, int, str], None],
) -> Path:
    model_id = str(item.get("model_id", ""))
    if model_id == "mock/fail":
        raise RuntimeError(f"Simulated failure for work item `{item.get('id')}`")
    if model_id == "mock/crash":
        sys.stderr.write(f"Simulated fatal worker crash on `{item.get('id')}`\n")
        sys.stderr.flush()
        os._exit(42)

    for entry in resolved_inputs:
        input_path = project_root / str(entry["path"])
        if not input_path.is_file():
            raise FileNotFoundError(f"missing chained/asset input: {entry['path']}")

    out_path = project_root / str(item["output_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() == ".wav" or str(item.get("kind", "")) == "audio_generate":
        from ..common import resolve_standalone_audio_context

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

    tuning = item.get("tuning", {})
    steps = max(1, min(opt_int(tuning, "steps", 4), 8))
    delay_ms = opt_int(tuning.get("extra", {}), "mock_step_delay_ms", 0)
    seed = opt_int(tuning, "seed", 42)

    for step in range(1, steps + 1):
        if is_cancelled():
            raise CancelledError("cancelled during mock run")
        on_progress(step, steps, f"Mock step {step}/{steps}")
        if delay_ms > 0:
            time.sleep(delay_ms / 1000.0)

    if out_path.suffix.lower() == ".png":
        w = int(tuning.get("width", 64))
        h = int(tuning.get("height", 64))
        out_path.write_bytes(_encode_gradient_png(w, h, seed))
    else:
        summary = f"ligma-mock-video:{item.get('id')}:inputs={len(resolved_inputs)}\n".encode("utf-8")
        out_path.write_bytes(summary)
    return out_path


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
    import math
    from ..common import save_wav, target_audio_duration

    model_id = str(audio_cfg.get("model_id", ""))
    if model_id == "mock/fail":
        raise RuntimeError(f"Simulated audio failure for work item `{item.get('id')}`")

    for entry in audio_resolved_inputs:
        input_path = project_root / str(entry["path"])
        if not input_path.is_file():
            raise FileNotFoundError(f"missing chained/asset audio input: {entry['path']}")

    tuning = audio_cfg.get("tuning") or {}
    steps = max(1, min(opt_int(tuning, "steps", 2), 4))
    seed = opt_int(tuning, "seed", 42)
    duration_s = min(10.0, target_audio_duration(audio_cfg, video_meta))

    for step in range(1, steps + 1):
        if is_cancelled():
            raise CancelledError("cancelled during mock audio run")
        on_progress(step, steps, f"Audio (Mock) step {step}/{steps}")

    sr = 16000
    n_samples = max(sr // 4, int(round(duration_s * sr)))
    freq = 220.0 + float((seed % 12) * 30)
    samples = [0.25 * math.sin(2.0 * math.pi * freq * i / sr) for i in range(n_samples)]
    return save_wav(out_wav_path, samples, sr)
