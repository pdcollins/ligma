"""ligma persistent JSONL stdio Python worker.

Protocol:
  stdin  (Rust -> Python): one JSON object per line (`run_item`, `cancel`, `unload`, `shutdown`)
  stdout (Python -> Rust): one JSON object per line (`status`, `progress`, `done`, `cancelled`, `error`)
  stderr: diagnostic logs only
"""

from __future__ import annotations

import ctypes
import json
import os
import queue
import signal
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

# Ensure repo root is importable when invoked as `python -u worker/main.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from worker.adapters import get_adapter
from worker.common import (
    CancelledError,
    attach_stage_status_hooks,
    cleanup_gpu,
    configure_cuda_env,
    emit_active_status,
    emit_event,
    init_protocol_stdout,
    mux_video_and_audio,
    probe_video_metadata,
    read_safetensors_trigger_word,
    release_pipeline_hooks,
    set_active_status_job_id,
)


class PipelineManager:
    """Keeps at most one heavy diffusion pipeline resident; reuses it across consecutive
    work items sharing `(adapter, model_id, system_signature)` and frees VRAM on switch."""

    def __init__(self) -> None:
        self._key: tuple[str, str, str] | None = None
        self._pipe: Any = None
        self.load_count: int = 0

    @staticmethod
    def _system_signature(system: dict[str, Any], tuning: dict[str, Any]) -> str:
        raw_loras = tuning.get("loras") or []
        norm_loras = [
            {
                k: v
                for k, v in entry.items()
                if k not in ("trigger_word", "auto_apply_trigger")
            }
            if isinstance(entry, dict)
            else entry
            for entry in raw_loras
        ]
        extra = tuning.get("extra") if isinstance(tuning.get("extra"), dict) else {}
        ip_enabled = bool(extra.get("ip_adapter_enabled", False))
        ip_repo = str(extra.get("ip_adapter_repo") or "").strip()
        ip_sig = (
            {
                "ip_adapter_enabled": ip_enabled,
                "ip_adapter_repo": ip_repo or None,
                "ip_adapter_subfolder": extra.get("ip_adapter_subfolder"),
                "ip_adapter_weight_name": extra.get("ip_adapter_weight_name"),
                "ip_adapter_image_encoder": extra.get("ip_adapter_image_encoder"),
            }
            if (ip_enabled or ip_repo)
            else None
        )
        relevant = {
            "device": system.get("device"),
            "dtype": system.get("dtype"),
            "offload_mode": system.get("offload_mode"),
            "quantization": system.get("quantization"),
            "vae_tiling": system.get("vae_tiling"),
            "vae_slicing": system.get("vae_slicing"),
            "precompute_and_unload_text_encoder": system.get("precompute_and_unload_text_encoder"),
            "allow_tf32": system.get("allow_tf32"),
            "cuda_memory_fraction": system.get("cuda_memory_fraction"),
            "group_offload_non_blocking": system.get("group_offload_non_blocking"),
            "group_offload_use_stream": system.get("group_offload_use_stream"),
            "bnb_skip_modules": system.get("bnb_skip_modules"),
            "mlx_cache_limit_gb": system.get("mlx_cache_limit_gb"),
            "mlx_wired_limit_gb": system.get("mlx_wired_limit_gb"),
            "gguf_file": tuning.get("gguf_file"),
            "lora_weights": tuning.get("lora_weights"),
            "loras": norm_loras,
            "scheduler": tuning.get("scheduler"),
            "flow_shift": tuning.get("flow_shift"),
            "ip_adapter": ip_sig,
        }
        return json.dumps(relevant, sort_keys=True)

    def acquire(
        self,
        adapter_name: str,
        model_id: str,
        system: dict[str, Any],
        tuning: dict[str, Any],
        job_id: int,
    ) -> Any:
        reuse = bool(system.get("reuse_pipeline_across_items", True))
        sig = self._system_signature(system, tuning)
        key = (adapter_name, model_id, sig)

        if reuse and adapter_name != "lora_train" and self._pipe is not None and self._key == key:
            return self._pipe

        if self._pipe is not None:
            self.unload()

        emit_event(
            {
                "id": job_id,
                "event": "status",
                "message": f"Loading {model_id} ({adapter_name})...",
            }
        )
        adapter = get_adapter(adapter_name)
        self._pipe = adapter.load_pipeline(model_id, system, tuning)
        self._key = key
        self.load_count += 1
        return self._pipe

    def unload(self) -> None:
        if self._pipe is not None:
            release_pipeline_hooks(self._pipe)
            del self._pipe
            self._pipe = None
            self._key = None
            cleanup_gpu()


def _install_parent_death_watchdog() -> None:
    """Guarantees the worker terminates cleanly if the parent `ligma` process dies or is killed."""
    orig_ppid = os.getppid()
    if sys.platform == "linux":
        try:
            libc = ctypes.CDLL("libc.so.6")
            PR_SET_PDEATHSIG = 1
            libc.prctl(PR_SET_PDEATHSIG, signal.SIGTERM)
        except Exception:
            pass

    def _on_signal(*_args: object) -> None:
        os._exit(1)

    try:
        signal.signal(signal.SIGTERM, _on_signal)
    except Exception:
        pass

    def _watch_ppid() -> None:
        if sys.platform == "win32":
            try:
                kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
                SYNCHRONIZE = 0x00100000
                INFINITE = 0xFFFFFFFF
                handle = kernel32.OpenProcess(SYNCHRONIZE, False, orig_ppid)
                if handle:
                    try:
                        kernel32.WaitForSingleObject(handle, INFINITE)
                    finally:
                        kernel32.CloseHandle(handle)
                    os._exit(1)
            except Exception:
                pass
        while True:
            time.sleep(1.0)
            if os.getppid() != orig_ppid:
                os._exit(1)

    threading.Thread(target=_watch_ppid, daemon=True).start()


def execute_run_item(
    manager: PipelineManager,
    cmd: dict[str, Any],
    cancel_flag: threading.Event,
) -> None:
    job_id = int(cmd.get("id", 0))
    project_root = Path(str(cmd["project_root"])).resolve()
    system = dict(cmd.get("system", {}))
    item = dict(cmd["item"])
    resolved_inputs = list(cmd.get("resolved_inputs", []))
    audio_resolved_inputs = list(cmd.get("audio_resolved_inputs", []))

    # Use expanded prompts ONLY when both `system.local_llm.enabled` and `item.expand_prompt`
    # are active so disabling Local LLM never leaks stale expanded prompts into diffusion.
    local_llm_cfg = system.get("local_llm") if isinstance(system.get("local_llm"), dict) else {}
    local_llm_enabled = bool(local_llm_cfg.get("enabled", True))
    if local_llm_enabled and item.get("expand_prompt"):
        expanded_pos = item.get("expanded_prompt")
        if isinstance(expanded_pos, str) and expanded_pos.strip():
            item["prompt"] = expanded_pos
            item["_using_expanded_prompt"] = True
        if item.get("expand_negative_prompt", True):
            expanded_neg = item.get("expanded_negative_prompt")
            if isinstance(expanded_neg, str) and expanded_neg.strip():
                item["negative_prompt"] = expanded_neg
    elif not local_llm_enabled:
        item["expand_prompt"] = False
        if isinstance(item.get("audio"), dict):
            item["audio"] = dict(item["audio"])
            item["audio"]["expand_prompt"] = False

    if cancel_flag.is_set():
        emit_event({"id": job_id, "event": "cancelled"})
        return

    configure_cuda_env(system)

    from worker.postprocess.models import resolve_safe_project_file

    try:
        output_rel = str(item["output_path"])
        output_abs = resolve_safe_project_file(project_root, output_rel)
        if item.get("prompt_file"):
            resolve_safe_project_file(project_root, str(item["prompt_file"]))
        audio_raw = item.get("audio")
        if isinstance(audio_raw, dict) and audio_raw.get("prompt_file"):
            resolve_safe_project_file(project_root, str(audio_raw["prompt_file"]))
        for entry in resolved_inputs:
            rel_p = str(entry.get("path") or "").strip()
            if rel_p:
                resolve_safe_project_file(project_root, rel_p)
        for entry in audio_resolved_inputs:
            rel_p = str(entry.get("path") or "").strip()
            if rel_p:
                resolve_safe_project_file(project_root, rel_p)
    except ValueError as exc:
        emit_event({"id": job_id, "event": "error", "message": str(exc), "details": ""})
        return

    if system.get("skip_existing_outputs", False) and output_abs.is_file():
        emit_event(
            {
                "id": job_id,
                "event": "done",
                "output_path": output_rel,
                "elapsed_ms": 0,
                "skipped": True,
            }
        )
        return

    adapter_name = str(item["adapter"])
    model_id = str(item["model_id"])
    tuning = dict(item.get("tuning", {}))
    system["_project_root"] = str(project_root)

    # Merge any DAG-chained `role == "lora"` inputs (e.g. outputs of an upstream `+LoRA`
    # training work item) into `tuning["loras"]` so they load seamlessly via `maybe_load_lora`
    # and auto-apply their embedded trigger word when present.
    chained_loras = [
        entry for entry in resolved_inputs if str(entry.get("role", "")).lower() == "lora"
    ]
    if chained_loras:
        existing_loras = list(tuning.get("loras") or [])
        existing_repos = {
            str(e.get("repo_id", "")).strip() for e in existing_loras if isinstance(e, dict)
        }
        for entry in chained_loras:
            rel_lora = str(entry.get("path") or "").strip()
            if not rel_lora or rel_lora in existing_repos:
                continue
            trig = read_safetensors_trigger_word(project_root / rel_lora)
            existing_loras.append(
                {
                    "repo_id": rel_lora,
                    "weight_name": None,
                    "scale": 1.0,
                    "target": None,
                    "trigger_word": trig,
                    "auto_apply_trigger": True,
                }
            )
            existing_repos.add(rel_lora)
        tuning["loras"] = existing_loras
        item["tuning"] = tuning

    adapter = get_adapter(adapter_name)

    audio_cfg = item.get("audio") if isinstance(item.get("audio"), dict) else None
    run_post_audio = (
        str(item.get("kind", "")) == "video_generate"
        and audio_cfg is not None
        and bool(audio_cfg.get("enabled", False))
    )

    video_tmp_abs: Path | None = None
    audio_tmp_wav: Path | None = None
    pipe: Any = None
    audio_pipe: Any = None
    extra_output_paths: list[str] = []
    stage_handles: list[Any] = []
    t0 = time.monotonic()
    set_active_status_job_id(job_id)
    try:
        pipe = manager.acquire(adapter_name, model_id, system, tuning, job_id)
        if cancel_flag.is_set():
            raise CancelledError("cancelled during model load")
        if adapter_name not in ("mock", "video_concat", "video_post_process", "lora_train"):
            emit_active_status("Preparing inputs & starting generation...")

        last_progress = [0, 0]

        def on_stage(kind: str, msg: str) -> None:
            if (kind == "progress" and last_progress[1] > 0) or (
                last_progress[0] > 0 and last_progress[1] > 0
            ):
                emit_event(
                    {
                        "id": job_id,
                        "event": "progress",
                        "step": last_progress[0],
                        "total": last_progress[1],
                        "message": msg,
                    }
                )
            else:
                emit_active_status(msg)

        if adapter_name not in ("mock", "video_concat", "video_post_process", "lora_train"):
            stage_handles = attach_stage_status_hooks(pipe, on_stage)

        def on_progress(step: int, total: int, message: str) -> None:
            last_progress[0] = step
            last_progress[1] = total
            # On Apple Silicon MPS, PyTorch dispatches Metal kernels asynchronously. Without
            # synchronizing per step, Python races ahead to step N/N while dozens of GPU steps
            # remain queued in Metal — making the UI appear stuck at N/N and causing `SIGKILL`
            # / cancellation to stall until the queued Metal command buffer drains.
            active_pipe = audio_pipe if audio_pipe is not None else pipe
            req_device = str(system.get("device", "auto")).strip().lower()
            torch_mod = sys.modules.get("torch")
            if (
                torch_mod is not None
                and req_device not in ("cpu", "mlx")
                and type(active_pipe).__name__ != "MlxPipelineHandle"
                and hasattr(torch_mod, "backends")
                and hasattr(torch_mod.backends, "mps")
                and torch_mod.backends.mps.is_available()
                and hasattr(torch_mod, "mps")
                and hasattr(torch_mod.mps, "synchronize")
            ):
                try:
                    torch_mod.mps.synchronize()
                except Exception:
                    pass
                if cancel_flag.is_set():
                    raise CancelledError("cancelled during MPS denoising")

            display_msg = message
            if (
                total > 0
                and step >= total
                and adapter_name not in ("mock", "video_concat", "video_post_process", "lora_train")
                and "decod" not in message.lower()
                and "finish" not in message.lower()
            ):
                display_msg = f"{message} — decoding output..."

            emit_event(
                {
                    "id": job_id,
                    "event": "progress",
                    "step": step,
                    "total": total,
                    "message": display_msg,
                }
            )

        if run_post_audio and audio_cfg is not None:
            # Render video into a sibling temp file first, then run post-video audio model
            # (with video pipeline unloaded cleanly) and mux into final `output_abs`.
            video_tmp_name = f".{output_abs.stem}.video_only{output_abs.suffix or '.mp4'}"
            video_tmp_abs = output_abs.with_name(video_tmp_name)
            video_tmp_rel = str(video_tmp_abs.relative_to(project_root)).replace("\\", "/")
            video_item = dict(item)
            video_item["output_path"] = video_tmp_rel

            adapter.run_item(
                pipe=pipe,
                project_root=project_root,
                item=video_item,
                resolved_inputs=resolved_inputs,
                system=system,
                is_cancelled=cancel_flag.is_set,
                on_progress=on_progress,
            )
            # Release local strong reference & stage hooks BEFORE acquiring the audio pipeline
            # so `manager.unload()` actually frees 100% of video model VRAM!
            for sh in stage_handles:
                try:
                    sh.remove()
                except Exception:
                    pass
            stage_handles.clear()
            pipe = None
            last_progress[0] = 0
            last_progress[1] = 0

            if cancel_flag.is_set():
                raise CancelledError("cancelled before audio generation")

            video_meta = probe_video_metadata(video_tmp_abs, tuning)
            audio_adapter_name = str(audio_cfg.get("adapter") or "audioldm2")
            audio_model_id = str(audio_cfg.get("model_id") or "")
            audio_tuning = dict(audio_cfg.get("tuning") or {})
            audio_adapter = get_adapter(audio_adapter_name)

            emit_event(
                {
                    "id": job_id,
                    "event": "status",
                    "message": f"Loading audio model ({audio_model_id}, ~{video_meta['duration_s']:.1f}s)...",
                }
            )
            audio_pipe = manager.acquire(
                audio_adapter_name, audio_model_id, system, audio_tuning, job_id
            )
            if cancel_flag.is_set():
                raise CancelledError("cancelled during audio model load")
            if audio_adapter_name != "mock":
                emit_active_status(
                    f"Generating audio ({audio_model_id}, ~{video_meta['duration_s']:.1f}s)..."
                )
                stage_handles = attach_stage_status_hooks(audio_pipe, on_stage)
            from worker.common import atomic_temp_path

            audio_tmp_wav = atomic_temp_path(output_abs, "audio_only").with_suffix(".wav")
            audio_adapter.run_audio(
                pipe=audio_pipe,
                project_root=project_root,
                item=item,
                audio_cfg=audio_cfg,
                video_path=video_tmp_abs,
                video_meta=video_meta,
                audio_resolved_inputs=audio_resolved_inputs,
                system=system,
                is_cancelled=cancel_flag.is_set,
                on_progress=on_progress,
                out_wav_path=audio_tmp_wav,
            )
            for sh in stage_handles:
                try:
                    sh.remove()
                except Exception:
                    pass
            stage_handles.clear()
            audio_pipe = None

            if cancel_flag.is_set():
                raise CancelledError("cancelled before audio/video merge")

            emit_event(
                {
                    "id": job_id,
                    "event": "status",
                    "message": "Merging video and audio tracks...",
                }
            )
            if adapter_name == "mock":
                # Mock video output is a synthetic text header stub rather than an H.264 stream.
                stub = video_tmp_abs.read_bytes()
                wav_len = audio_tmp_wav.stat().st_size if audio_tmp_wav.is_file() else 0
                output_abs.parent.mkdir(parents=True, exist_ok=True)
                output_abs.write_bytes(
                    stub
                    + f"ligma-mock-audio:{audio_adapter_name}:wav_bytes={wav_len}:dur={video_meta['duration_s']:.2f}\n".encode(
                        "utf-8"
                    )
                )
            else:
                mux_video_and_audio(
                    video_path=video_tmp_abs,
                    audio_path=audio_tmp_wav,
                    out_path=output_abs,
                    mix_mode=str(audio_tuning.get("mix_mode") or "replace"),
                    gain_db=float(audio_tuning.get("gain_db") or 0.0),
                    video_has_audio=bool(video_meta.get("has_audio", False)),
                )
        else:
            import inspect

            run_kwargs: dict[str, Any] = {
                "pipe": pipe,
                "project_root": project_root,
                "item": item,
                "resolved_inputs": resolved_inputs,
                "system": system,
                "is_cancelled": cancel_flag.is_set,
                "on_progress": on_progress,
            }
            if "job_id" in inspect.signature(adapter.run_item).parameters:
                run_kwargs["job_id"] = job_id
            run_result = adapter.run_item(**run_kwargs)
            if isinstance(run_result, list) and len(run_result) > 1:
                for extra_p in run_result[1:]:
                    try:
                        rel_extra = str(Path(extra_p).relative_to(project_root)).replace("\\", "/")
                        extra_output_paths.append(rel_extra)
                    except ValueError:
                        pass

        pipe = None
        audio_pipe = None
        if not system.get("reuse_pipeline_across_items", True):
            manager.unload()
        else:
            # Always reclaim transient frame tensors, CUDA allocator blocks, and Linux glibc
            # heap pages between reused batch items so peak RAM/VRAM never creeps upward.
            cleanup_gpu()

        elapsed_ms = int((time.monotonic() - t0) * 1000)
        done_payload: dict[str, Any] = {
            "id": job_id,
            "event": "done",
            "output_path": output_rel,
            "elapsed_ms": elapsed_ms,
            "skipped": False,
        }
        if extra_output_paths:
            done_payload["extra_output_paths"] = extra_output_paths
        emit_event(done_payload)
    except CancelledError as exc:
        pipe = None
        audio_pipe = None
        try:
            traceback.clear_frames(exc.__traceback__)
        except Exception:
            pass
        if not system.get("reuse_pipeline_across_items", True):
            manager.unload()
        else:
            cleanup_gpu()
        emit_event({"id": job_id, "event": "cancelled"})
    except Exception as exc:
        tb = traceback.format_exc()
        sys.stderr.write(tb + "\n")
        sys.stderr.flush()
        # Clear strong local references & traceback frames BEFORE unloading so GPU VRAM
        # is genuinely released after OOM or mid-inference failure.
        pipe = None
        audio_pipe = None
        try:
            traceback.clear_frames(exc.__traceback__)
        except Exception:
            pass
        manager.unload()
        msg = str(exc).strip() or type(exc).__name__
        if isinstance(exc, ModuleNotFoundError):
            msg = (
                f"{msg} — Open Settings -> Runtime Dependencies and click "
                "'Install Required Dependencies' to set up .venv with PyTorch & diffusers."
            )
        emit_event({"id": job_id, "event": "error", "message": msg, "details": tb})
    finally:
        set_active_status_job_id(None)
        for sh in stage_handles:
            try:
                sh.remove()
            except Exception:
                pass
        stage_handles.clear()
        for tmp_p in (video_tmp_abs, audio_tmp_wav):
            if tmp_p is not None and tmp_p.exists():
                try:
                    tmp_p.unlink()
                except OSError:
                    pass


def main() -> int:
    init_protocol_stdout()
    _install_parent_death_watchdog()
    manager = PipelineManager()
    # Keep a single persistent execution thread across all items in the batch so Linux glibc
    # allocations stay in one thread arena instead of stranding freed model buffers across
    # per-item thread arenas. Each queued `run_item` gets its own cancel Event so the stdin
    # reader thread never blocks on `idle_event.wait()` and always processes `cancel`/`shutdown`
    # promptly even if commands are pipelined.
    work_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
    cancels_lock = threading.Lock()
    active_cancels: list[threading.Event] = []

    def _cancel_all_pending() -> None:
        with cancels_lock:
            for ev in active_cancels:
                ev.set()

    def _exec_loop() -> None:
        while True:
            kind, payload = work_queue.get()
            try:
                if kind == "shutdown":
                    manager.unload()
                    return
                elif kind == "unload":
                    manager.unload()
                    emit_event(
                        {"id": int(payload), "event": "status", "message": "Model unloaded"}
                    )
                elif kind == "run_item":
                    item_cmd, item_cancel = payload
                    try:
                        execute_run_item(manager, item_cmd, item_cancel)
                    finally:
                        with cancels_lock:
                            try:
                                active_cancels.remove(item_cancel)
                            except ValueError:
                                pass
            finally:
                work_queue.task_done()

    exec_thread = threading.Thread(target=_exec_loop, name="ligma-worker-exec", daemon=True)
    exec_thread.start()

    saw_shutdown = False
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            cmd = json.loads(line)
        except json.JSONDecodeError as exc:
            emit_event({"id": 0, "event": "error", "message": f"invalid JSON command: {exc}"})
            continue

        op = cmd.get("op")
        if op == "shutdown":
            saw_shutdown = True
            work_queue.put(("shutdown", None))
            exec_thread.join(timeout=30.0)
            break
        elif op == "cancel":
            _cancel_all_pending()
        elif op == "unload":
            work_queue.put(("unload", int(cmd.get("id", 0))))
        elif op == "run_item":
            item_cancel = threading.Event()
            with cancels_lock:
                active_cancels.append(item_cancel)
            work_queue.put(("run_item", (cmd, item_cancel)))
        else:
            emit_event(
                {
                    "id": int(cmd.get("id", 0)),
                    "event": "error",
                    "message": f"unknown op `{op}`",
                }
            )

    if exec_thread.is_alive():
        if not saw_shutdown:
            _cancel_all_pending()
            work_queue.put(("shutdown", None))
        exec_thread.join(timeout=5.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
