---
id: T-011
slug: python-worker-adapters
branch: feat/T-011-python-worker-adapters
assignee: local   # local | gemini
context:
  - docs/design/work-items-and-worker.md
  - docs/context/python-worker.md
  - docs/context/flux2-klein.md
  - docs/context/ideogram-4.6.md
  - docs/context/qwen-image-edit.md
  - docs/context/wan22.md
files:
  - worker/main.py
  - worker/common.py
  - worker/adapters/__init__.py
  - worker/adapters/flux2_klein.py
  - worker/adapters/ideogram46.py
  - worker/adapters/qwen_image_edit.py
  - worker/adapters/wan22.py
  - worker/adapters/video_concat.py
  - worker/adapters/mock.py
  - worker/tests/test_worker.py
---

## Goal
Implement the generalized local Python JSONL stdio worker (`worker/`) supporting `FLUX.2-klein-9b-kv`, `Ideogram-4.6-dev`, `Qwen-Image-Edit-2511-GGUF`, `Wan 2.2` (T2V/I2V/FLF2V), lossless `ffmpeg` video concat, and a deterministic `mock` adapter for offline tests.

## Constraints
- Configure `PYTORCH_CUDA_ALLOC_CONF` before importing `torch`.
- Never load two diffusion models simultaneously; reuse a single loaded pipeline across consecutive work items sharing `(adapter, model_id, system_signature)` and run `del pipe; gc.collect(); empty_cache()` on switch or `unload`.
- Every parameter (prompts, inputs, seeds, steps, resolution, offload, quantization, VAE tiling/slicing, flow shift, frames/fps) must be driven strictly by the incoming JSON command (zero hardcoded local paths).
- Emit JSONL `status`, `progress`, `done`, `cancelled`, and `error` events on `stdout`; keep all logs on `stderr`.

## Success Criteria
- `python3 -m unittest discover -s worker/tests` passes with zero GPU/torch dependencies (testing JSONL protocol, `mock` adapter output creation, pipeline cache key reuse/eviction, reference image resizing, and cancellation).
- All real adapters (`flux2_klein`, `ideogram46`, `qwen_image_edit`, `wan22`, `video_concat`) pass syntax/import checks and faithfully implement their model context specs.

## Verify
- `python3 -m py_compile worker/main.py worker/common.py worker/adapters/*.py`
- `python3 -m unittest discover -s worker/tests -v`
