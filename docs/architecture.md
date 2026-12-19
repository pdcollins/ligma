# ligma architecture (minimal outline)

Status: **stub UI shell only**. No Python worker, model loader, or prompt expander exists yet.

## Target pipeline

```text
+------------------------------+     JSONL / stdio (planned)     +----------------------------------+
|  ligma (Rust + Rune GPU UI)  | <-----------------------------> |  Python worker (.venv)           |
|  - Prompt & mode state       |   commands: generate, cancel    |  - PyTorch + diffusers           |
|  - Pipeline progress & log   |   events: status, progress,     |  - FLUX (image) / WAN (video)    |
|  - Image/video preview       |           artifact path, error  |  - Optional local prompt LLM     |
+------------------------------+                                 +----------------------------------+
```

## Platform targets

| Platform | UI backend (Rune) | ML backend (planned Python worker) |
| --- | --- | --- |
| macOS (Apple Silicon) | Native Metal + AppKit | PyTorch `mps` (`torch.bfloat16` / `float16` as supported) |
| Arch Linux | Vulkan (Wayland/X11) + CPU-first fallback | PyTorch `cuda` (NVIDIA) or `rocm` (AMD) |

## Milestones

1. **Shell (current):** Minimal Rune app from `examples/hello` pattern with mode tabs (`Image (FLUX)` / `Video (WAN)`), prompt-expansion toggle, headless `--snap`/`--tree` verification, and unit tests.
2. **Prompt input & job model:** Add `TextEdit` prompt box, explicit job state machine (`rune::machine`), seed/steps/resolution fields, and cancel action.
3. **Worker bridge:** Spawn managed Python subprocess from `App::on_ready` / `rune::task::serve`; stream JSONL status updates without blocking the UI thread.
4. **Image generation & editing:** Wire `Flux2KleinKVPipeline` (`FLUX.2-klein-9b-kv`), `Ideogram46Pipeline` (`Ideogram-4.6-dev`), and `QwenImageEditPlusPipeline` (`Qwen-Image-Edit-2511-GGUF`); save PNG to `outputs/` and render preview via Rune `ImageCache` / `Pixels`.
5. **Video generation:** Wire `WanImageToVideoPipeline` / `WanPipeline` (`Wan2.2-TI2V-5B` / `I2V-A14B`), export MP4 to `outputs/`, preview frames/clips via Rune media APIs.
6. **Prompt expansion (optional):** Local small LLM pass (`llama-server`) applying model-specific prompting rules (`prompt-engineering.md`, `ideogram-4.6-json.md`, `wan22-prompting.md`) before queuing generation.

## Key rules

- Never run Python, model loads, or blocking file I/O on the Rune UI thread.
- Keep `unsafe` forbidden in the Rust crate (`#![forbid(unsafe_code)]`).
- Keep UI state changes testable via `rune::Runtime` and headless CLI flags.
