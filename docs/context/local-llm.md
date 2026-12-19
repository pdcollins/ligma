# Local LLM Inference (Prompt Expansion)

Status: **planned** (not wired in code yet). Goal: boot a small local LLM (e.g., Qwen4 GGUF) **per task** to expand/enhance a prompt, then unload/exit so 100% of VRAM/unified memory is free for image/video models.

For model-specific system prompts and output formats, see [prompt-engineering.md](prompt-engineering.md) (FLUX.2 / Qwen-Image-Edit / Ideogram 4.6), [ideogram-4.6-json.md](ideogram-4.6-json.md) (NL→JSON converter prompt), and [wan22-prompting.md](wan22-prompting.md) (Wan 2.2 4-layer & multi-beat video prompts).

## Option comparison

| Option | Platforms | Best for | Memory release after task | Trade-off |
| --- | --- | --- | --- | --- |
| **`llama-server`** (`llama.cpp`) **(recommended)** | macOS (Metal), Arch (CUDA/ROCm/Vulkan) | Local HTTP OpenAI-compatible API, GGUF models, reusable or task-scoped | Kill process = instant 100% free | Extra binary (`llama-server`); cold start per spawn |
| **`llama-cli`** (`llama.cpp`) | macOS, Arch | Single one-shot prompt without opening a port | Process exits immediately | Harder to stream/cancel cleanly than HTTP |
| **Ollama** | macOS, Arch | Easiest user setup; auto-manages GGUF pulls | Send `"keep_alive": 0` in request | Requires user daemon running |
| **`mlx-lm`** | **macOS Apple Silicon only** | Fastest local throughput on M-series Macs | Process exits / frees unified memory | Not cross-platform (no Arch) |
| **In-worker `transformers`** | macOS, Arch | Zero extra binaries (reuses `.venv`) | `del model` + `empty_cache()` | Slower load, heavier deps |

## Recommended: `llama-server` (`llama.cpp`)

Install:
- macOS: `brew install llama.cpp` (Metal enabled by default)
- Arch Linux: build from source with `-DGGML_CUDA=ON` / `-DGGML_HIP=ON` / `-DGGML_VULKAN=ON` (or AUR `llama.cpp-*` package matching GPU)

### Launch command (loopback only)

```sh
# Pull + serve directly from Hugging Face GGUF repo:
llama-server \
  --hf-repo <org>/<qwen-gguf-repo>:<quant> \
  --host 127.0.0.1 --port 8089 \
  -c 4096 -ngl all

# Or serve an already-downloaded local GGUF file:
llama-server -m /path/to/model.gguf --host 127.0.0.1 --port 8089 -c 4096 -ngl all
```

Key flags:
- `--hf-repo <repo>:<quant>`: download & cache GGUF from HF (uses `HF_TOKEN` for gated repos).
- `-m <path>`: use local GGUF path (e.g., from `hf_hub_download`).
- `--host 127.0.0.1`: never expose local server to LAN.
- `--port <port>`: loopback port (pick free port when spawning).
- `-c <tokens>` / `--ctx-size`: keep small for prompt expansion (e.g., `2048`–`4096`) to save memory.
- `-ngl all` / `--n-gpu-layers`: offload all layers to Metal/CUDA/ROCm/Vulkan (`auto` or int if VRAM tight).

### Health check & prompt request

```sh
# 1. Poll until HTTP 200 {"status":"ok"}:
curl -s http://127.0.0.1:8089/health

# 2. Expand prompt (OpenAI-compatible endpoint):
curl -s http://127.0.0.1:8089/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "local",
    "temperature": 0.4,
    "max_tokens": 256,
    "messages": [
      {"role": "system", "content": "Expand the prompt with visual detail. Return only the expanded prompt."},
      {"role": "user", "content": "red panda astronaut in neon rain"}
    ]
  }'
```

### Task-by-task lifecycle (Rust/worker)

1. Run **off the Rune UI thread** (`rune::task::spawn` or inside the Python worker).
2. Spawn `llama-server` on `127.0.0.1:<free_port>` with `HF_TOKEN` if needed.
3. Poll `GET /health` until `{"status":"ok"}` (with timeout + cancel check).
4. `POST /v1/chat/completions` and read `choices[0].message.content`.
5. **Kill + `wait()` the child process** immediately (including on error/cancel/drop) so GPU memory is 100% free before loading FLUX/WAN.
6. Optional future mode: "keep warm" toggle when user iterates on prompts repeatedly before generating.

### One-shot alternative: `llama-cli`

```sh
llama-cli -m /path/to/model.gguf -ngl all -c 2048 -n 256 --no-conversation \
  -p "Expand this image prompt with visual detail: red panda astronaut in neon rain"
```

### Ollama alternative (`keep_alive: 0`)

```sh
curl -s http://127.0.0.1:11434/api/chat \
  -d '{"model":"qwen3:4b","keep_alive":0,"stream":false,"messages":[{"role":"user","content":"..."}]}'
```
`"keep_alive": 0` tells Ollama to unload immediately after responding.
