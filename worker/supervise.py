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


def _terminate_child(proc: subprocess.Popen[bytes], lock: threading.Lock) -> None:
    if not lock.acquire(blocking=False):
        return
    try:
        if proc.poll() is not None:
            return
        try:
            if sys.platform != "win32" and hasattr(os, "killpg"):
                os.killpg(proc.pid, signal.SIGTERM)
            elif sys.platform == "win32":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                    timeout=10,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            else:
                proc.terminate()
        except Exception:
            try:
                proc.terminate()
            except Exception:
                pass
        try:
            proc.wait(timeout=1.2)
        except Exception:
            try:
                if sys.platform != "win32" and hasattr(os, "killpg"):
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
    finally:
        lock.release()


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

    popen_kwargs: dict[str, object] = {"stdin": subprocess.DEVNULL}
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = (
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        )
    else:
        popen_kwargs["start_new_session"] = True
    proc = subprocess.Popen(cmd, **popen_kwargs)  # type: ignore[arg-type]
    stop_event = threading.Event()
    kill_lock = threading.Lock()

    def _signal_handler(*_a: object) -> None:
        # Keep signal handlers async-signal-safe: never call proc.wait() here.
        stop_event.set()

    signal.signal(signal.SIGTERM, _signal_handler)
    signal.signal(signal.SIGINT, _signal_handler)

    def _watch_parent() -> None:
        if sys.platform == "win32":
            try:
                kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
                SYNCHRONIZE = 0x00100000
                WAIT_OBJECT_0 = 0x00000000
                handle = kernel32.OpenProcess(SYNCHRONIZE, False, orig_ppid)
                if handle:
                    try:
                        while not stop_event.is_set():
                            res = kernel32.WaitForSingleObject(handle, 400)
                            if res == WAIT_OBJECT_0:
                                stop_event.set()
                                _terminate_child(proc, kill_lock)
                                return
                    finally:
                        kernel32.CloseHandle(handle)
                    _terminate_child(proc, kill_lock)
                    return
            except Exception:
                pass
        while not stop_event.is_set():
            if os.getppid() != orig_ppid:
                stop_event.set()
                _terminate_child(proc, kill_lock)
                return
            stop_event.wait(0.4)
        _terminate_child(proc, kill_lock)

    def _watch_stdin_eof() -> None:
        # Use raw `os.read` on fd 0 instead of `sys.stdin.buffer.read(1)` so a daemon thread
        # blocked on stdin never triggers Python's `_enter_buffered_busy` SIGABRT at shutdown.
        try:
            fd = sys.stdin.fileno()
        except Exception:
            return
        try:
            while not stop_event.is_set():
                chunk = os.read(fd, 1)
                if not chunk:
                    stop_event.set()
                    _terminate_child(proc, kill_lock)
                    return
        except Exception:
            stop_event.set()
            _terminate_child(proc, kill_lock)

    threading.Thread(target=_watch_parent, daemon=True).start()
    if sys.stdin is not None and not sys.stdin.isatty():
        threading.Thread(target=_watch_stdin_eof, daemon=True).start()

    try:
        rc = proc.wait()
    finally:
        stop_event.set()
        _terminate_child(proc, kill_lock)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
