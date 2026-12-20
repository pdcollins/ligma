//! Embedded Wiki-style Knowledge Base for ligma.
//! Provides searchable, cross-linked documentation covering supported models, diffusion
//! concepts, local LLMs, hardware & VRAM trade-offs, every project/work-item setting,
//! and the full dependency stack.

#[derive(Clone, Copy, Debug)]
pub struct KbSection {
    pub heading: &'static str,
    pub body: &'static str,
}

#[derive(Clone, Copy, Debug)]
pub struct KbArticle {
    pub id: &'static str,
    pub category: &'static str,
    pub title: &'static str,
    pub summary: &'static str,
    pub sections: &'static [KbSection],
    pub related: &'static [&'static str],
}

pub const KB_ARTICLES: &[KbArticle] = &[
    KbArticle {
        id: "overview",
        category: "Getting Started",
        title: "Welcome & How ligma Works",
        summary: "Architecture overview: how the native Rust UI orchestrates local LLMs and PyTorch diffusion workers.",
        sections: &[
            KbSection {
                heading: "What ligma Is",
                body: "ligma (Local Image Generation and Media Application) is a native desktop orchestrator built in Rust with the Rune GPU UI engine. Every project is a portable folder containing a `project.json` manifest alongside `assets/`, `prompts/`, and `outputs/`.",
            },
            KbSection {
                heading: "Two-Phase Execution Pipeline",
                body: "When you click Run Queue, ligma resolves all work item dependencies into a topological DAG (grouping consecutive items that share the same model for fast pipeline reuse) and executes in two VRAM-safe phases:\n\
1. Phase 1 (Optional Local LLM Prompt Expansion): If any queued item enables Expand Prompt, ligma boots `llama-server` on loopback (127.0.0.1), refines each prompt using packaged model-specific prompting guides, saves the result separately so your original prompt is never overwritten, and shuts `llama-server` down completely to release 100% of VRAM.\n\
2. Phase 2 (Python Diffusion Worker): ligma launches `worker/main.py` inside your `.venv/` over JSONL stdio, streams live step progress, captures full tracebacks/stderr on error, and automatically continues independent work items even if one item fails or crashes.",
            },
            KbSection {
                heading: "Simple vs. Advanced Mode",
                body: "Every JSON configuration (Application Config, System Config, and Work Item Tuning) opens in Simple mode by default—showing only dropdowns, toggles, and fields relevant to your chosen model. Flip to Advanced anytime to inspect or edit the underlying raw JSON directly.",
            },
        ],
        related: &["hardware", "models", "work-items", "dependencies"],
    },
    KbArticle {
        id: "hardware",
        category: "Getting Started",
        title: "Hardware, GPUs & VRAM Guide",
        summary: "Understanding VRAM vs. System RAM, GPU architectures (Ampere/Ada/Blackwell/MPS/ROCm), and offload strategies.",
        sections: &[
            KbSection {
                heading: "Why VRAM Matters Most",
                body: "Modern 9B–27B diffusion checkpoints weigh 15–40 GB in bfloat16. GPU VRAM is ultra-fast (~600–1000 GB/s), while system RAM is much larger (32–128 GB) but connected over PCIe (~16–32 GB/s). Offloading lets a 12 GB GPU run 38 GB models by keeping inactive layers in system RAM and streaming active layers to VRAM on demand.",
            },
            KbSection {
                heading: "GPU Architecture Features",
                body: "• NVIDIA Turing (RTX 2060–2080 Ti, sm_75): Supports FP16 tensor cores, NO native bfloat16—use Precision = float16.\n\
• NVIDIA Ampere (RTX 3060–3090, RTX 3080 Ti 12 GB, sm_86): Native bfloat16 + TF32 (fast FP32 matmuls). No native FP8—prefer BF16 + offload or 4-bit NF4.\n\
• NVIDIA Ada Lovelace (RTX 4060–4090, sm_89) & Blackwell (RTX 5070–5090, sm_120): Native BF16, TF32, and FP8.\n\
• Apple Silicon (M1–M4 Pro/Max/Ultra): Uses Metal (MPS) unified memory (~75% of RAM usable by GPU). M2+ supports BF16; M1 works best in FP16.\n\
• AMD ROCm (RX 7800/7900 XT/XTX, 9070 XT): Supported on Linux with ROCm PyTorch wheels.",
            },
            KbSection {
                heading: "Proven Settings by VRAM Tier",
                body: "• 8–12 GB VRAM (e.g. RTX 3080 Ti 12 GB + 64 GB RAM): Use Sequential CPU Offload or Group Leaf Offload (with `use_stream: false`) + VAE Tiling + VAE Slicing + `max_reference_dim: 768–1024`. For Ideogram 4.6, 4-bit NF4 + Model CPU Offload is much faster than unquantized sequential offload.\n\
• 16–24 GB VRAM (RTX 4080 / 3090 / 4090): Model CPU Offload works great for FLUX.2-klein, Qwen-Image-Edit GGUF, and Wan 2.2 TI2V-5B.\n\
• 32–48+ GB VRAM (RTX 5090 / A6000 / 64 GB+ Mac): Set Offload Mode = None for maximum speed on most models.",
            },
        ],
        related: &["system-config", "models", "diffusion"],
    },
    KbArticle {
        id: "models",
        category: "Models",
        title: "Supported Models Deep Dive",
        summary: "How ligma's supported image and video diffusion adapters work—and what auto-selected adapters do.",
        sections: &[
            KbSection {
                heading: "What Are Models vs. Adapters?",
                body: "Each model family in Hugging Face `diffusers` has its own Python pipeline class and parameter contract (for example, Ideogram 4.6 expects nested `reference_images=[[...]]`, Qwen-Image-Edit requires `true_cfg_scale` + `negative_prompt`, LTX-2 outputs synchronized video + audio on an `8n+1` frame grid, and Wan 2.2 loads an FP32 VAE). In Simple mode, ligma hides this plumbing and automatically picks the matching internal adapter when you select any installed model.",
            },
            KbSection {
                heading: "FLUX.2-klein, FLUX.1 / Kontext & FLUX.2-dev",
                body: "• FLUX.2-klein (4B / 9B-KV): Step-distilled 4–8 step flow-matching image & multi-ref editing (`Flux2KleinKVPipeline`, 16 px grid, no negative prompt).\n\
• FLUX.1 (dev / schnell) & FLUX.1-Kontext-dev: 12B rectified-flow T2I/img2img (`FluxPipeline` / `FluxImg2ImgPipeline`, `schnell` 4 steps CFG 0, `dev` 28 steps CFG 3.5) and surgical single-ref editing (`FluxKontextPipeline`, CFG 2.5). Supports LoRA, GGUF, and 4-bit NF4.\n\
• FLUX.2-dev: 32B flagship DiT + Mistral 3 encoder (`Flux2Pipeline`, 28–50 steps, CFG 4.0). Use 4-bit NF4 (`diffusers/FLUX.2-dev-bnb-4bit`) + offload on 16–24 GB GPUs.",
            },
            KbSection {
                heading: "Stable Diffusion XL (SDXL), SD 3.5 & SD 1.5",
                body: "• SDXL (`stable-diffusion-xl-base-1.0` + community fine-tunes like `RealVisXL`, `Juggernaut-XL`, `SDXL-Turbo`): Fast ~3.5B T2I & img2img running smoothly on 6–8 GB VRAM with negative prompts, schedulers (DPM++ 2M Karras, Euler Ancestral, UniPC), and LoRAs.\n\
• SD 3.5 (`Large`, `Large-Turbo`, `Medium`): 2.5B–8.1B MMDiT-X with CLIP + T5-XXL, negative prompts, flow shift, LoRA, img2img, and 4-bit NF4.\n\
• SD 1.5 (`stable-diffusion-v1-5` + fine-tunes): Classic ultra-lightweight 512–768 px T2I/img2img running on 4–6 GB VRAM.",
            },
            KbSection {
                heading: "Z-Image / Turbo, Qwen-Image / 2.1, Ideogram 4.6 & HiDream-I1",
                body: "• Z-Image & Z-Image-Turbo (`Tongyi-MAI`): Compact 6B Apache 2.0 single-stream DiT (`ZImagePipeline` / `ZImageImg2ImgPipeline`). `Z-Image-Turbo` produces sharp photorealism & bilingual text in 8 steps (CFG 0.0); `Z-Image` base adds negative prompts + CFG.\n\
• Qwen-Image / 2.1 & Qwen-Image-Edit: `Qwen-Image-2.1` (7B `QwenImage21Pipeline`) unifies T2I and up to 10-ref editing; `Qwen-Image-2512` (`QwenImagePipeline`) and `Qwen-Image-Edit-2511` (`QwenImageEditPlusPipeline`) use `True CFG Scale` (~4.0) + `Negative Prompt` and support GGUF quants.\n\
• Ideogram 4.6-dev (Gated): Typography, structured 0–1000 bbox JSON layout prompts, multi-turn edits, 4-bit NF4 / leaf-level offload, and TurboTime LoRA.\n\
• HiDream-I1 (`Full` / `Dev` / `Fast`): 17B MIT-licensed sparse DiT (`HiDreamImagePipeline`) with Llama-3.1 + T5 + CLIP; supports 4-bit NF4 and LoRA.",
            },
            KbSection {
                heading: "Video Models: Wan 2.2, MiniMax-H3, LTX-2 / LTX-Video, HunyuanVideo & CogVideoX",
                body: "• Wan 2.2 / 2.1 (`TI2V-5B`, `I2V-A14B`): T2V, I2V, and FLF2V with FP32 `AutoencoderKLWan`, `4n+1` frames, UniPC/FlowMatch schedulers, and dual CFG on A14B.\n\
• MiniMax-H3 (`MiniMaxAI/MiniMax-H3`): Omni-modal `ModularPipeline` (`t2va`, `fl2va`, `ref2va` with image/video/audio references) generating 24 fps video (`17n+5` frames, 5–15s, 32 px grid, guidance-distilled) + synchronized 32 kHz stereo audio. Uses `ComponentsManager` CPU offload for its partitioned 61.7 GB transformers and can be selected in both Video and Audio dropdowns.\n\
• Lightricks LTX-2 / 2.3 / 2.5 & LTX-Video: Fast T2V/I2V on `8n+1` frames & 32 px grid (`LTX2Pipeline` / `LTXPipeline`). LTX-2.x synthesizes synchronized video + audio directly into MP4 and is selectable in both Video and Audio dropdowns; LTX-Video 2B runs fast on 8–12 GB GPUs.\n\
• Tencent HunyuanVideo-1.5 & HunyuanVideo: Cinematic 480p/720p T2V & I2V (`HunyuanVideo15Pipeline`, `4n+1` frames, VAE tiling, consumer-GPU friendly 8.3B v1.5).\n\
• CogVideoX / 1.5 (`2b`, `5b`, `5b-I2V`): Prompt-faithful 2B/5B T2V & I2V (`CogVideoXPipeline`, `4n+1` frames, 8/16 fps) running cleanly on 12–16 GB GPUs with offload + VAE tiling.",
            },
            KbSection {
                heading: "Audio Models & Video Soundtracks",
                body: "• Video-to-Audio Foley: `MMAudio` (`hkchengrex/MMAudio`) and `HunyuanVideo-Foley` (`tencent/HunyuanVideo-Foley`) analyze the rendered video frames to synthesize frame-locked sound effects.\n\
• Text-to-Audio, SFX & Ambience: `Stable Audio Open 1.0 / Small`, `AudioLDM 2` / `MusicLDM` (`cvssp/audioldm2-large`), and `TangoFlux`.\n\
• Music & Speech: `MusicGen` (`facebook/musicgen-small/medium/large`, `stereo-*`, `melody` with Audio Reference conditioning) and `Bark` (`suno/bark-small`, `suno/bark` with speaker presets).\n\
See the dedicated Audio Generation & Video Soundtracks article for workflow, merging, and tuning details.",
            },
        ],
        related: &["audio", "diffusion", "local-llm", "hardware", "work-items"],
    },
    KbArticle {
        id: "audio",
        category: "Models",
        title: "Audio Generation & Video Soundtracks",
        summary: "Adding synthesized soundtracks, Foley, music, or speech to Video work items with automatic duration inference and FFmpeg muxing.",
        sections: &[
            KbSection {
                heading: "Collapsible Audio Section in Video Work Items",
                body: "Every Video (`VID`) work item includes a collapsible `Audio` section directly below `References` and above `Output`. Flip its inline toggle ON to expand its full authoring tree: `Prompt`, `Negative Prompt` (shown for CFG-capable models), `Prompt Expansion`, `Expanded Prompt`, `Expanded Negative Prompt`, `Tuning` (Simple / Advanced JSON), and `References` (optional `.wav`/`.mp3`/`.flac`/`.ogg` conditioning clips for melody or style).",
            },
            KbSection {
                heading: "Automatic Video Inference & Post-Video Execution",
                body: "Dedicated audio models run automatically **after** the video finishes rendering—ligma unloads the video pipeline first to free 100% of VRAM, probes the rendered MP4 for its exact duration and framerate, and passes those values (plus the rendered video itself for V2A Foley models like `MMAudio` and `HunyuanVideo-Foley`) directly to the audio adapter.\n\
Because duration, FPS, and resolution are inferred automatically from the video, Simple Audio Tuning hides those redundant fields and shows a read-only summary instead.",
            },
            KbSection {
                heading: "Built-In Video Audio, Multi-Function Models & Replace / Mix Merging",
                body: "• Multi-function models like `MiniMaxAI/MiniMax-H3` and `LTX-2 / 2.3 / 2.5` synthesize joint video + audio natively when `Audio` is OFF (`built-in (MiniMax-H3)` / `built-in (LTX-2)` badge), AND also appear in the **Audio** dropdown on *any* Video work item (for example, using `MiniMax-H3` `ref2va` to extract a 32 kHz stereo soundtrack conditioned on a rendered `Wan 2.2` clip).\n\
• When `Audio` is ON, ligma merges the synthesized WAV into the final MP4 via FFmpeg:\n\
  - **Replace Audio**: replaces any existing audio stream with the generated track.\n\
  - **Mix with Video Audio**: blends the generated track with the video's original soundtrack (`amix`), honoring your **Audio Gain (dB)** offset (`-24 dB` to `+12 dB`).",
            },
            KbSection {
                heading: "Audio Prompt Expansion with Video Context",
                body: "Enabling `Prompt Expansion` inside the `Audio` section instructs the local `llama-server` LLM using ligma's embedded audio prompting guide AND injects the parent video's prompt as visual context—producing rich sonic descriptions (foreground Foley, ambience, acoustic space, and music cues) tailored to your selected audio model.",
            },
        ],
        related: &["models", "work-items", "local-llm", "dependencies"],
    },
    KbArticle {
        id: "diffusion",
        category: "Concepts",
        title: "How Diffusion & Generation Work",
        summary: "Latent space, denoising steps, CFG vs. True CFG, Flow Matching, schedulers, seeds, and VAE tiling.",
        sections: &[
            KbSection {
                heading: "Latent Space & VAE",
                body: "Diffusion models do not operate directly on raw RGB pixels. A Variational Autoencoder (VAE) compresses images/videos into a compact latent tensor (8x–16x smaller per side). After denoising completes, the VAE decodes latents back into pixels. Because VAE decode allocates huge temporary feature maps, enabling VAE Tiling and VAE Slicing prevents out-of-memory crashes at the final step.",
            },
            KbSection {
                heading: "Steps & Distilled vs. Base Models",
                body: "Generation starts from pure Gaussian noise (determined by your Seed) and iteratively predicts velocity/noise to reach the image described by your prompt.\n\
• Distilled models (FLUX.2-klein, Ideogram TurboTime LoRA) bake the trajectory into 4–12 steps—raising steps too high wastes time and can over-sharpen or distort.\n\
• Base/video models (Qwen-Image-Edit, Wan 2.2) typically need 25–50 steps for crisp motion and detail.",
            },
            KbSection {
                heading: "CFG, True CFG & Negative Prompts",
                body: "Classifier-Free Guidance (CFG) runs two passes per step—one with your prompt and one with the Negative Prompt—and amplifies the difference by `guidance_scale`.\n\
• Higher CFG adheres more strictly to the prompt, but too high causes oversaturated/burnt textures.\n\
• Distilled models like FLUX.2-klein do NOT use CFG or negative prompts.\n\
• Qwen-Image-Edit uses `true_cfg_scale` (set ~4.0 + a negative prompt).",
            },
            KbSection {
                heading: "Flow Shift & Schedulers (Wan 2.2)",
                body: "Rectified flow models use a `flow_shift` parameter to allocate more denoising budget to global motion/composition early on (higher shift like 5.0 for 720p/14B; lower 3.0–3.5 for 480p/5B). `UniPC Multistep` converges smoothly in 25–40 steps, while `FlowMatch Euler` is simpler and deterministic.",
            },
        ],
        related: &["models", "system-config", "work-items"],
    },
    KbArticle {
        id: "local-llm",
        category: "Concepts",
        title: "Local LLMs & Prompt Expansion",
        summary: "How llama-server runs GGUF text models (like Qwen4), expands queued prompts with packaged guides, and frees VRAM.",
        sections: &[
            KbSection {
                heading: "How Local LLM Inference Works",
                body: "`llama.cpp` (`llama-server`) runs quantized GGUF large language models locally over a loopback-only HTTP OpenAI-compatible API (`127.0.0.1:<free_port>`). Models are compressed to 4–8 bits per weight (GGUF) so a 35B MoE model like `unsloth/Qwen4-35B-A3B-GGUF` runs efficiently across GPU VRAM + system RAM.",
            },
            KbSection {
                heading: "GGUF Quants & GPU Layers (-ngl)",
                body: "• `Q4_K_M` / `UD-Q4_K_M`: Best balance of quality and memory footprint.\n\
• `Q6_K` / `Q8_0`: Near-lossless quality when memory allows.\n\
• `GPU Layers (-ngl)`: Use `all` if the GGUF fits entirely in VRAM. On a 12 GB GPU running a 35B GGUF (~22 GB), set `-ngl` to a partial number (e.g., `24` or `auto`) so excess layers stay in your 64 GB system RAM cleanly without OOM.",
            },
            KbSection {
                heading: "Packaged Prompt Guides, Vision I2T & GPU Mutual Exclusion",
                body: "ligma compiles its model-specific prompting guides directly into the application binary and supports two Local LLM scopes in System Config:\n\
• Prompt Expansion LLM: Enable per-work-item `Prompt Expansion` beneath `Prompt` / `Negative Prompt`, or click **Expand Now** in the editor to review the result before queuing. Unchanged prompts auto-skip re-expansion on subsequent runs, and editing the base prompt automatically clears stale expanded text.\n\
• Vision LLM (Image-to-Text References): Configure a vision-capable GGUF model (companion `*mmproj*.gguf` is auto-detected from your HF cache) to click **Generate** in any Reference Description editor—or enable `Auto-Generate on Queue` so missing reference descriptions are generated in Phase 0 before Phase 1 expansion and Phase 2 diffusion.\n\
• Strict GPU Mutual Exclusion: Only one GPU-intensive task (Queue Run, Vision I2T Generate, or Expand Now) runs at a time, shutting down `llama-server` between phases so 100% of VRAM is freed for diffusion.",
            },
        ],
        related: &["system-config", "models", "dependencies"],
    },
    KbArticle {
        id: "system-config",
        category: "Reference",
        title: "Project System Config Reference",
        summary: "Complete guide to every project-level hardware, precision, offload, and Local LLM setting.",
        sections: &[
            KbSection {
                heading: "Device & Precision (dtype)",
                body: concat!(
                    "• Device (`Auto`, `CUDA`, `MPS`, `CPU`): Auto picks CUDA on Linux NVIDIA or MPS on Apple Silicon.\n",
                    "• Precision (`bfloat16`, `float16`, `float32`):\n",
                    "  - `bfloat16` (Recommended on RTX 30xx/40xx/50xx & M2+): Same wide dynamic range as FP32 (prevents NaN black frames) at half the memory.\n",
                    "  - `float16`: Best for older GPUs without native BF16 (RTX 20xx Turing, Apple M1).\n",
                    "  - `float32`: Double the VRAM, much slower—rarely needed except internally for Wan's VAE (handled automatically).",
                ),
            },
            KbSection {
                heading: "VRAM Offload & Quantization",
                body: "• Sequential CPU Offload: Streams individual layers on demand. Fits almost any model into 12 GB VRAM, slowest speed.\n\
• Group Leaf Offload: Asynchronously streams leaf groups from pinned RAM. Much faster than sequential offload on 12 GB GPUs with 48–64 GB host RAM (keep `group_offload_use_stream: false` on 12 GB).\n\
• Model CPU Offload: Swaps whole components (Text Encoder ↔ Transformer ↔ VAE). Ideal for 16–24 GB GPUs or 4-bit NF4 on 12 GB.\n\
• None (Full GPU): Entire pipeline stays in VRAM (needs 24–48+ GB).\n\
• Quantization (`None`, `4-bit NF4`, `GGUF`): Shrinks weights so large transformers fit in less VRAM.",
            },
            KbSection {
                heading: "Memory & Workflow Toggles",
                body: "• VAE Tiling / VAE Slicing: Splits final image/video decode into chunks to eliminate end-of-generation OOM spikes.\n\
• Reuse Pipeline: Keeps the loaded model resident across consecutive queued items using the same checkpoint.\n\
• Skip Existing Outputs: Lets you resume a multi-item batch without regenerating finished clips/frames (automatically re-queues if prompts, tuning, or Local LLM expansion state change).\n\
• Per-Item Max Ref Dim: Configured per work item in Tuning (Small 512px / Medium 768px / Large 1024px) for reference-capable image models.",
            },
        ],
        related: &["hardware", "work-items", "local-llm"],
    },
    KbArticle {
        id: "work-items",
        category: "Reference",
        title: "Work Items, Tuning & Chaining",
        summary: "Organizing multi-stage image/video workflows, chaining outputs into downstream inputs, and reading failure reports.",
        sections: &[
            KbSection {
                heading: "Work Item Types & Chaining (DAG)",
                body: "Projects hold any number of Image (`IMG`), Video (`VID`), and Concat (`CAT`) work items. You can attach project files from `assets/` OR chain an upstream work item's output directly into a downstream item:\n\
• Reference: Character/wardrobe/style reference for FLUX.2, Ideogram 4.6, or Qwen-Image-Edit.\n\
• First Frame / Last Frame: Start and optional end keyframes for Wan 2.2 I2V / FLF2V bridges.\n\
• Video Clip: Ordered video segments fed into a lossless FFmpeg Concat step.\n\
When you run the queue, ligma automatically sorts dependencies in topological order and checks for cycles.",
            },
            KbSection {
                heading: "Editing, Renaming, Assets & Restore",
                body: "• All prompt, reference description, Simple Tuning, and Simple System Config edits autosave automatically; press `Ctrl+S` / `Cmd+S` anytime to save immediately.\n\
• Click any Reference input in a work item to preview it and edit its optional reference description (composited ahead of the prompt during generation & LLM expansion), or click `x` to remove it.\n\
• Newly created work items use consistent UUID output filenames (`outputs/<uuid>.png` / `.mp4`) and show `Output: n/a` until generated; double-click any work item or output to rename inline (`Enter` applies, `Esc` cancels, duplicates blocked).\n\
• Drag previews, Outputs, or Assets onto any work item to attach them; delete project Assets or Outputs with `x` (confirmation dialog with optional `Don't Ask Again` in Settings).\n\
• Restoring an Output lets you choose **Restore Entire Chain** vs **Restore Single Work Item** (with optional default preference in Settings).",
            },
            KbSection {
                heading: "Preview Zoom/Pan, Native MP4 Video/Audio Player, Resource Monitor & Welcome Tour",
                body: "• Preview Zoom & Pan: Scroll the mouse wheel or use the `-` / slider / `+` / `Reset` controls on the Preview bar (`100%`–`600%`). When zoomed in, left-click drag pans around the image or video; at `100%` fit view, dragging links the preview into work items.\n\
• Native MP4 Video & Audio Previews: Generated `.mp4` / `.mov` videos play directly inside the Preview pane via Rune's hardware-accelerated media player (AVFoundation on macOS, Media Foundation on Windows, GStreamer on Linux) with Play/Pause, click-and-drag timeline scrubbing, `-1f`/`+1f` frame stepping, Loop On/Off toggle, Mute button, and a 0%–100% volume slider (persisted in Settings). Standalone audio files (`.wav`, `.mp3`, `.flac`, `.ogg`, `.m4a`) also play natively in-app, with an `Open in System Player` fallback whenever a codec or GStreamer plugin is missing.\n\
• Working Queue & Live Resource Monitor: The bottom-right Working Queue hosts Run Queue, live progress, failed Error Reports (selectable/exportable), and a live GPU / VRAM / RAM / CPU utilization bar anchored to the bottom.\n\
• Welcome Tour, Suggested Models & Hugging Face Manager: First-time users are guided through dependencies, browser-assisted Hugging Face Sign In / Account Creation, downloading a lightweight starter model (`FLUX.2-klein-4B`), and scaffolding an \"Orange Cat by the Fireplace\" test project. In the Hugging Face drawer, **Search & Download** defaults to **Supported only** (showing models matching ligma's image/video/audio adapters or `llama-server` GGUF, with a one-click toggle to browse all Hub models including custom-named fine-tunes), **Suggested Models** (`None` by default; switch to `Auto` or any VRAM tier) lists curated ungated picks, and **Downloaded Models** inspects `model_index.json` / `config.json` on disk so custom-named fine-tunes auto-route to the right adapter while unsupported cached checkpoints appear greyed out with an `Unsupported` badge (and remain deletable). Relaunch the tour anytime from Settings → Welcome Tour.",
            },
        ],
        related: &["models", "audio", "diffusion", "system-config"],
    },
    KbArticle {
        id: "dependencies",
        category: "Architecture",
        title: "Dependencies & Libraries Explained",
        summary: "Every tool and Python library ligma uses, how they fit together, and fixing 'No module named torch'.",
        sections: &[
            KbSection {
                heading: "Fixing 'No module named torch'",
                body: "This error means ligma's repo-local Python virtual environment (`.venv/`) hasn't been created or populated with PyTorch yet, so ligma fell back to your bare system `python3`.\n\
Fix: Open the Settings menu (top-left gear icon) → scroll to Dependencies → click 'Install Required Dependencies'. ligma will create `.venv/`, install PyTorch for your GPU, and install Diffusers, Transformers, Accelerate, Pillow, GGUF, OpenCV, and ImageIO-FFmpeg automatically.",
            },
            KbSection {
                heading: "How the Stack Fits Together",
                body: "• Rust + Rune: Renders the 60 FPS GPU interface, manages config/projects, runs hardware preflight checks, and supervises subprocesses so nothing is orphaned if ligma closes.\n\
• PyTorch (`torch`): Executes GPU matrix math over CUDA (NVIDIA), ROCm (AMD), or MPS (Apple Silicon).\n\
• Diffusers (`diffusers`): High-level image/video pipelines (FLUX.2, Ideogram 4.6, Qwen-Image-Edit, Wan 2.2).\n\
• Transformers (`transformers`): Runs the language/vision encoders (Qwen3, Qwen3-VL, Qwen2.5-VL, UMT5-XXL).\n\
• Accelerate (`accelerate`): Coordinates CPU/GPU memory offloading.\n\
• BitsAndBytes & GGUF: Enable 4-bit NF4 and K-quant weight loading for 12–16 GB VRAM.\n\
• Pillow, OpenCV & FFmpeg (`imageio-ffmpeg`): Handle image resizing, video frame encoding, lossless clip concatenation, and video+audio MP4 muxing.\n\
• Audio Stack (`torchaudio`, `soundfile`, `scipy`, `torchsde`): Installed automatically in `.venv/` for `Stable Audio`, `AudioLDM 2`, `MusicGen`, and `Bark`. Optional V2A/flow packages (`mmaudio`, `HunyuanVideo-Foley`, `TangoFlux`) can be installed into `.venv/` when using those checkpoints.\n\
• Native Video Preview (Linux GStreamer): macOS (AVFoundation) and Windows (Media Foundation) work out of the box; on Linux, install GStreamer runtime plugins (`gstreamer`, `gst-plugins-base`, `gst-plugins-good`, `gst-plugins-bad`, `gst-libav`) for native MP4 playback.\n\
• `llama.cpp` (`llama-server`): Optional fast C++ server for local GGUF LLM prompt expansion.",
            },
        ],
        related: &["overview", "audio", "hardware", "local-llm", "networking"],
    },
    KbArticle {
        id: "networking",
        category: "Networking",
        title: "Client / Server LAN Mode & Bundling",
        summary: "Run ligma on a GPU desktop and offload work seamlessly from a laptop on your local network.",
        sections: &[
            KbSection {
                heading: "How Client / Server Mode Works",
                body: "ligma lets you turn a GPU desktop into a local network execution server while working on projects from a laptop (even one with no GPU):\n\
• On your GPU Desktop: Open Settings → Client / Server Networking → toggle 'Enable LAN Server' ON (default TCP port 47820, UDP discovery port 47821). This setting persists across restarts so the server starts automatically next time.\n\
• Click 'Initialize LAN' on the desktop to verify your LAN IP, test port binding, and open OS firewall ports (`ufw` or `firewalld` on Linux; allow prompt on macOS).\n\
• On your Laptop Client: Open Settings → Client / Server Networking → click 'Scan Local Network' (or enter `<desktop-ip>:47820` manually) and click 'Save'.\n\
• In your Project's System Config: set 'Run On' to your saved server.",
            },
            KbSection {
                heading: "Server-Driven Status, Warnings & Models",
                body: "When a project targets a connected LAN server, ligma evaluates title-bar hardware warnings, dependency warnings, preflight checks, and installed model dropdowns against the SERVER's GPU, packages, and Hugging Face cache — not your laptop's. A laptop with no GPU clears its local 'No GPU' warning as soon as the project targets a healthy GPU server.",
            },
            KbSection {
                heading: "Streaming Bundles & Shared Visual Queue",
                body: "• Job Bundling: When you click 'Run Queue' on a client, ligma packs only the planned work items, System Config, and required reference assets into a checksummed `.ligma-bundle` stream, uploads it to the server, streams live progress/expanded-prompt/error reports back, and downloads generated outputs into your laptop's retained `outputs/` history.\n\
• Unified Server Queue: A desktop running in Server Mode can still queue local projects normally. Both local and incoming remote LAN jobs share one serialized GPU queue visible in the Workspace's Working Queue bar (`[LOCAL]` vs `[REMOTE: <client>]`) with per-job Cancel controls.\n\
• Manual Export/Import Bundles: You can also export an entire project (including `project.json`, `assets/`, `prompts/`, and `outputs/`) to a portable `.ligma-bundle` file from the Projects drawer and import it on another machine.",
            },
        ],
        related: &["overview", "hardware", "system-config", "dependencies"],
    },
];

pub fn find_article(id: &str) -> &'static KbArticle {
    KB_ARTICLES
        .iter()
        .find(|a| a.id == id)
        .unwrap_or(&KB_ARTICLES[0])
}

/// Filters Knowledge Base articles matching `query` across title, category, summary,
/// section headings, and section body text (case-insensitive substring match).
pub fn search_articles(query: &str) -> Vec<&'static KbArticle> {
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() {
        return KB_ARTICLES.iter().collect();
    }
    KB_ARTICLES
        .iter()
        .filter(|a| {
            a.title.to_ascii_lowercase().contains(&q)
                || a.category.to_ascii_lowercase().contains(&q)
                || a.summary.to_ascii_lowercase().contains(&q)
                || a.sections.iter().any(|s| {
                    s.heading.to_ascii_lowercase().contains(&q)
                        || s.body.to_ascii_lowercase().contains(&q)
                })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kb_articles_are_valid_searchable_and_cross_linked() {
        assert!(KB_ARTICLES.len() >= 8);
        for article in KB_ARTICLES {
            assert!(!article.sections.is_empty());
            for rel_id in article.related {
                assert_eq!(
                    find_article(rel_id).id,
                    *rel_id,
                    "broken KB cross-link `{rel_id}` in `{}`",
                    article.id
                );
            }
        }
        let torch_hits = search_articles("No module named torch");
        assert!(torch_hits.iter().any(|a| a.id == "dependencies"));
        let bf16_hits = search_articles("bfloat16");
        assert!(bf16_hits.iter().any(|a| a.id == "system-config"));
        assert!(bf16_hits.iter().any(|a| a.id == "hardware"));
        let audio_hits = search_articles("HunyuanVideo-Foley");
        assert!(audio_hits.iter().any(|a| a.id == "audio"));
    }
}
