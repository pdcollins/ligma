# Python Worker Outline (PyTorch / diffusers)

Status: **planned** (no Python code exists in the repo yet).

## Environment setup (per OS)

Always use a repo-local virtualenv `.venv/` (gitignored).

### macOS (Apple Silicon)

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip torch diffusers transformers accelerate
# Verify Metal Performance Shaders (MPS):
python -c "import torch; print(torch.backends.mps.is_available())"
```

### Arch Linux

```sh
python3 -m venv .venv
source .venv/bin/activate
# Install PyTorch wheel matching GPU (CUDA for NVIDIA, ROCm for AMD):
# NVIDIA CUDA example:
pip install --upgrade pip torch diffusers transformers accelerate
# Verify GPU:
python -c "import torch; print(torch.cuda.is_available())"
```

## Device selection helper

```python
import torch

def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
```

## Planned Rust <-> Python IPC (JSONL over stdio)

Simple, zero-dependency, cross-platform on macOS and Arch Linux.

- Rust spawns `.venv/bin/python -u worker/main.py` on a background thread (`rune::task::serve`).
- One JSON object per line on `stdin` (commands) and `stdout` (events); logs go to `stderr`.
- Wake the Rune UI thread with `Waker::wake()` after pushing events into a channel/queue.

Draft commands (Rust -> Python):
```json
{"id": 1, "op": "generate", "mode": "image", "model": "flux", "prompt": "...", "expand": false, "width": 1024, "height": 1024, "steps": 4, "seed": 42}
{"id": 1, "op": "cancel"}
{"id": 2, "op": "shutdown"}
```

Draft events (Python -> Rust):
```json
{"id": 1, "event": "progress", "step": 2, "total": 4, "message": "Denoising"}
{"id": 1, "event": "done", "path": "outputs/0001.png", "elapsed_ms": 3420}
{"id": 1, "event": "error", "message": "CUDA out of memory"}
```

## Operational rules

- Never load both FLUX and WAN weights simultaneously; unload and call `torch.cuda.empty_cache()` / `torch.mps.empty_cache()` when switching modes.
- Keep `HF_HOME` / model caches outside git (never commit weights or `outputs/`).
- Treat user prompts as untrusted text (no `eval`, no shell interpolation).
