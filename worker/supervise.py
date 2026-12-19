"""Cross-platform parent-death subprocess supervisor for ligma.

Usage:
    python3 worker/supervise.py -- <command> [args...]

Guarantees that if the parent `ligma` process exits or is killed (including SIGKILL),
the supervised child process group (e.g. `llama-server`) is terminated cleanly so GPU
VRAM is never left orphaned.
"""

from __future__ import annotations

import ctypes
import os
import signal
import subprocess
import sys
import threading


def _install_linux_pdeathsig() -> None:
    if sys.platform != "linux":
        return
    try:
        libc = ctypes.CDLL("libc.so.6")
        PR_SET_PDEATHSIG = 1
        libc.prctl(PR_SET_PDEATHSIG, signal.SIGTERM)
    except Exception:
        pass


def _terminate_child(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=2.5)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def main() -> int:
    args = sys.argv[1:]
    if "--" in args:
        idx = args.index("--")
        cmd = args[idx + 1 :]
    else:
        cmd = args
    if not cmd:
        sys.stderr.write("supervise.py: missing command to run\n")
        return 2

    orig_ppid = os.getppid()
    _install_linux_pdeathsig()

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    stop_event = threading.Event()

    def _shutdown(*_a: object) -> None:
        stop_event.set()
        _terminate_child(proc)

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    def _watch_parent() -> None:
        while not stop_event.is_set():
            if os.getppid() != orig_ppid:
                _shutdown()
                return
            stop_event.wait(0.4)

    def _watch_stdin_eof() -> None:
        try:
            while not stop_event.is_set():
                chunk = sys.stdin.buffer.read(1)
                if not chunk:
                    _shutdown()
                    return
        except Exception:
            _shutdown()

    threading.Thread(target=_watch_parent, daemon=True).start()
    if sys.stdin is not None and not sys.stdin.isatty():
        threading.Thread(target=_watch_stdin_eof, daemon=True).start()

    try:
        rc = proc.wait()
    finally:
        stop_event.set()
        _terminate_child(proc)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
