"""JSONL stdio IPC protocol, stage status hooks, and numeric tuning helpers."""

from __future__ import annotations

import json
import os
import sys
import threading
from typing import Any, Callable

_PROTO_LOCK = threading.Lock()
_PROTO_OUT: Any = None
_ACTIVE_STATUS_JOB_ID: int | None = None

def set_active_status_job_id(job_id: int | None) -> None:
    """Tracks the currently executing worker `job_id` for stage status notifications."""
    global _ACTIVE_STATUS_JOB_ID
    _ACTIVE_STATUS_JOB_ID = job_id


def emit_active_status(message: str) -> None:
    """Emits a `status` protocol event for the active job (no-op when invoked outside a job)."""
    if _ACTIVE_STATUS_JOB_ID is None:
        return
    try:
        sys.stderr.flush()
    except Exception:
        pass
    emit_event({"id": _ACTIVE_STATUS_JOB_ID, "event": "status", "message": message})


def attach_stage_status_hooks(
    pipe: Any,
    on_stage: Callable[[str, str], None],
) -> list[Any]:
    """Attaches lightweight temporary `forward_pre_hook`s to report major pipeline phases
    (`text_encoder`, `vae.encoder`, `transformer`/`unet`, `transformer_2`, `vae.decoder`)
    immediately BEFORE offload hooks transfer multi-GB weights or compile GPU kernels.

    Each stage fires only on transitions (never per denoising step), and all returned handles
    must be removed in a `finally:` block so no references persist on cached pipelines.
    """
    if pipe is None or type(pipe).__name__ == "MlxPipelineHandle":
        return []

    handles: list[Any] = []
    state: dict[str, Any] = {"stage": None, "denoised": False}

    def _hook_module(
        mod: Any, stage_key: str, kind: str, msg: str, require_denoised: bool = False
    ) -> None:
        if mod is None or not hasattr(mod, "register_forward_pre_hook"):
            return

        def _pre(_m: Any, _args: Any) -> None:
            if require_denoised and not state["denoised"]:
                return
            if state["stage"] == stage_key:
                return
            state["stage"] = stage_key
            if stage_key in ("transformer", "transformer_2"):
                state["denoised"] = True
            on_stage(kind, msg)

        try:
            handles.append(mod.register_forward_pre_hook(_pre))
        except Exception:
            pass

    for te_name in ("text_encoder", "text_encoder_2", "text_encoder_3", "text_encoder_4"):
        _hook_module(getattr(pipe, te_name, None), "text_encoder", "status", "Encoding prompt...")
    _hook_module(
        getattr(pipe, "language_model", None),
        "language_model",
        "status",
        "Encoding prompt (language model)...",
    )
    _hook_module(
        getattr(pipe, "image_encoder", None),
        "image_encoder",
        "status",
        "Encoding reference image...",
    )
    vae = getattr(pipe, "vae", None)
    if vae is not None:
        _hook_module(
            getattr(vae, "encoder", None),
            "vae_encode",
            "status",
            "Encoding input frames (VAE)...",
        )
    _hook_module(
        getattr(pipe, "transformer", None)
        or getattr(pipe, "transformer_ref", None)
        or getattr(pipe, "unet", None),
        "transformer",
        "status",
        "Starting denoising (staging model & compiling GPU kernels)...",
    )
    _hook_module(
        getattr(pipe, "transformer_2", None),
        "transformer_2",
        "progress",
        "Switching to Low-Noise expert...",
    )
    if vae is not None:
        _hook_module(
            getattr(vae, "decoder", None),
            "vae_decode",
            "progress",
            "Decoding output (VAE)...",
            require_denoised=True,
        )
    audio_vae = getattr(pipe, "audio_vae", None)
    if audio_vae is not None:
        _hook_module(
            getattr(audio_vae, "decoder", None),
            "audio_vae_decode",
            "progress",
            "Decoding audio (VAE)...",
            require_denoised=True,
        )
    _hook_module(
        getattr(pipe, "vocoder", None),
        "vocoder",
        "progress",
        "Synthesizing audio waveform (vocoder)...",
        require_denoised=True,
    )
    return handles


class CancelledError(RuntimeError):
    """Raised cooperatively inside step callbacks when the user cancels a run."""


def init_protocol_stdout() -> None:
    """Duplicates fd 1 for exclusive JSONL protocol output and redirects stdout -> stderr
    so third-party Python/C `print()` calls can never corrupt the Rust <-> Python JSONL stream."""
    global _PROTO_OUT
    if _PROTO_OUT is not None:
        return
    try:
        dup_fd = os.dup(1)
        _PROTO_OUT = os.fdopen(dup_fd, "w", encoding="utf-8", buffering=1)
        os.dup2(2, 1)
        sys.stdout = sys.stderr
    except OSError:
        _PROTO_OUT = sys.stdout


def emit_event(payload: dict[str, Any]) -> None:
    """Write a single JSONL event line to the protocol stream and flush immediately."""
    line = json.dumps(payload, ensure_ascii=False) + "\n"
    with _PROTO_LOCK:
        stream = _PROTO_OUT if _PROTO_OUT is not None else sys.stdout
        stream.write(line)
        stream.flush()


def opt_float(d: dict[str, Any], key: str, default: float) -> float:
    """Reads an optional float from `d`, falling back to `default` only when missing or `None`."""
    val = d.get(key)
    return float(default) if val is None else float(val)


def opt_int(d: dict[str, Any], key: str, default: int) -> int:
    """Reads an optional int from `d`, falling back to `default` only when missing or `None`."""
    val = d.get(key)
    return int(default) if val is None else int(val)

