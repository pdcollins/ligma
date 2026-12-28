"""Shared Windows-safe subprocess helpers and bounded stderr draining."""

from __future__ import annotations

import subprocess
import threading
import time
from collections import deque
from typing import Callable

NO_WINDOW_FLAGS: int = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class StderrDrain:
    """Continuously drains a subprocess stderr pipe into a bounded ring buffer."""

    def __init__(self, pipe: object, max_bytes: int = 65536) -> None:
        self._pipe = pipe
        self._max_bytes = max_bytes
        self._chunks: deque[bytes] = deque()
        self._total = 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        if self._pipe is None:
            return
        try:
            while True:
                data = self._pipe.read(4096)  # type: ignore[attr-defined]
                if not data:
                    break
                self._chunks.append(data)
                self._total += len(data)
                while self._total > self._max_bytes and len(self._chunks) > 1:
                    self._total -= len(self._chunks.popleft())
        except Exception:
            pass
        finally:
            try:
                self._pipe.close()  # type: ignore[attr-defined]
            except Exception:
                pass

    def finish(self, timeout: float = 2.0) -> str:
        self._thread.join(timeout=timeout)
        return b"".join(self._chunks).decode("utf-8", errors="replace").strip()


def run_cancellable_subprocess(
    cmd: list[str],
    is_cancelled: Callable[[], bool],
    label: str,
    *,
    poll_interval: float = 0.2,
    on_cancel_exc: type[BaseException] | None = None,
) -> tuple[int, str]:
    """Runs a subprocess with `stdin=DEVNULL` and Windows `CREATE_NO_WINDOW` while polling
    `is_cancelled()` so JSONL stdin is never stolen and cancellation terminates promptly."""
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        creationflags=NO_WINDOW_FLAGS,
    )
    drain = StderrDrain(proc.stderr)
    while proc.poll() is None:
        if is_cancelled():
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except Exception:
                    pass
            drain.finish()
            exc_cls = on_cancel_exc or RuntimeError
            raise exc_cls(f"cancelled during {label}")
        time.sleep(poll_interval)
    return int(proc.returncode or 0), drain.finish()


def filter_kwargs(fn: Callable[..., object], kwargs: dict[str, object]) -> dict[str, object]:
    """Filters `kwargs` to those accepted by `fn`'s signature, omitting `None` values."""
    import inspect

    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return {k: v for k, v in kwargs.items() if v is not None}
    for p in sig.parameters.values():
        if p.kind == inspect.Parameter.VAR_KEYWORD:
            return {k: v for k, v in kwargs.items() if v is not None}
    allowed = set(sig.parameters.keys())
    return {k: v for k, v in kwargs.items() if k in allowed and v is not None}
